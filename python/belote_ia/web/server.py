"""Serveur web : sert la page et relie les navigateurs à la table de jeu.

- La page (dossier static/) est un simple fichier HTML + CSS + JavaScript.
- Les navigateurs communiquent avec le serveur par WebSocket : une connexion qui reste
  ouverte, dans laquelle le serveur peut envoyer l'état du jeu dès qu'il change.
- Chaque navigateur ne reçoit que ce que voit sa place (pas de triche possible).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path

import random

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import arena, stats
from ..agents import BOTS
from ..evaluation import Cancelled, duel
from ..heuristic import PROFILES
from ..records import GameRecorder
from .session import HUMAN, SeatConfig, TableSession
from .training import TrainingRunner

STATIC = Path(__file__).parent / "static"

#: Délai entre deux coups de bots, en secondes, selon la vitesse choisie.
SPEEDS = {"lent": 1.2, "normal": 0.7, "rapide": 0.25, "instantane": 0.0}
#: Pause après une prise ou une annonce, pour que tout le monde la voie.
EVENT_PAUSE = {"lent": 3.0, "normal": 2.5, "rapide": 1.8, "instantane": 0.0}


BOT_EXTRA_DESCRIPTIONS = {
    "aleatoire": "Joue au hasard (pour tester).",
    "pimc": "Imagine les mains cachées et calcule plusieurs plis à l'avance. Le plus fort, plus lent.",
    "pimc_croyance": "Le PIMC, avec le réseau de croyance pour imaginer des mains plus réalistes.",
    "hybride": "Le meilleur réseau (qui décide aussi la prise), qui vérifie chaque carte en faisant jouer la suite de la donne dans des mondes imaginés (les 5 dernières cartes sont calculées exactement).",
    "hybride_regles": "Comme Hybride, mais la prise et les annonces sont faites par le bot à règles (comme le PIMC).",
    "hybride_recherche": "Comme Hybride, mais chaque enchère est essayée dans des donnes imaginées avant de prendre ou passer.",
    "hybride_croyance": "Hybride, avec le réseau de croyance pour imaginer des mains plus réalistes.",
    "hybride_regles_croyance": "Hybride (prise Règles) avec le réseau de croyance pour imaginer des mondes plus probables.",
    "hybride_apprise": "Comme Hybride, mais la prise est décidée par le réseau de prise, entraîné sur les vrais résultats des donnes.",
    "hybride_apprise_croyance": "Hybride (prise apprise), avec le réseau de croyance pour imaginer des mondes plus probables.",
    "hybride_apprise_fin6": "Hybride (prise apprise), avec la fin de donne calculée exactement dès 6 cartes (plus juste, plus lent).",
    "hybride_apprise_hyb": "Hybride, avec un réseau de prise appris sur des donnes jouées par le bot hybride lui-même.",
}

#: Avancement du projet, affiché dans le Laboratoire.
ROADMAP = [
    ("0", "Moteur de règles (Rust) + tests", "termine"),
    ("0b", "Pont Python ↔ Rust", "termine"),
    ("2a", "Interface web pour jouer", "termine"),
    ("1", "Bot à règles, faux humains, enregistrement des parties", "termine"),
    ("2b", "Laboratoire : statistiques, duels, relecture des donnes", "termine"),
    ("3", "Arène : classement Elo des bots", "termine"),
    ("4", "Bot PIMC (recherche par échantillonnage)", "termine"),
    ("5", "Réseau de neurones : imitation du PIMC puis renforcement (self-play)", "termine"),
    ("6", "IA hybride (niveau 5)", "en_cours"),
]


class DuelRunner:
    """Lance un duel à la fois, en arrière-plan, et retient son avancement."""

    def __init__(self, recorder: GameRecorder) -> None:
        self.recorder = recorder
        self.running: dict | None = None

    async def start(self, bot_a: str, bot_b: str, n: int) -> None:
        if self.running is not None:
            raise ValueError("un duel est déjà en cours")
        if bot_a not in BOTS or bot_b not in BOTS:
            raise ValueError("bot inconnu")
        if not 10 <= n <= 20_000:
            raise ValueError("nombre de donnes entre 10 et 20 000")
        self.running = {"bot_a": bot_a, "bot_b": bot_b, "done": 0, "total": n, "cancelling": False,
                        "started": time.time(), "last": time.time()}
        state = self.running

        def progress(done: int, total: int) -> None:
            # « started » et « last » servent à l'estimation du temps restant (affichée par la page).
            state.update(done=done, last=time.time())

        def work() -> None:
            try:
                result = duel(bot_a, bot_b, n, seed=random.getrandbits(32), progress=progress,
                              should_stop=lambda: state["cancelling"])
                self.recorder.record_duel(result)
            except Cancelled:
                pass  # annulé : rien n'est enregistré
            finally:
                self.running = None

        asyncio.get_running_loop().run_in_executor(None, work)

    def cancel(self) -> None:
        """Arrête le duel à la fin de la donne en cours ; il n'est pas enregistré."""
        if self.running is not None:
            self.running["cancelling"] = True


class ArenaRunner:
    """Lance un tournoi de l'arène à la fois, en arrière-plan."""

    def __init__(self, recorder: GameRecorder) -> None:
        self.recorder = recorder
        self.running: dict | None = None

    async def start(self, deals: int, bots: list[str]) -> None:
        """Joue, pour chaque paire des bots choisis, les donnes qui manquent pour atteindre
        `deals` (résultats encore valables) ; chaque duel est enregistré dès qu'il est fini."""
        if self.running is not None:
            raise ValueError("un tournoi est déjà en cours")
        if not 10 <= deals <= 20000:
            raise ValueError("objectif de donnes par paire entre 10 et 20 000")
        bots = [b for b in dict.fromkeys(bots) if b in BOTS]
        if len(bots) < 2:
            raise ValueError("choisir au moins deux bots")
        existing = arena.current_pairs(self.recorder.arena_pairs())
        jobs = arena.missing_jobs(bots, deals, existing)
        if not jobs:
            raise ValueError("rien à jouer : toutes les paires choisies ont déjà assez de donnes "
                             "(augmenter l'objectif pour plus de précision)")
        self.running = {"done": 0, "total": len(jobs), "deals": deals, "cancelling": False,
                        "with_slow": any(b in arena.SLOW_BOTS for b in bots), "bots": len(bots)}
        state = self.running

        def progress(done: int, total: int) -> None:
            state.update(done=done, total=total)

        def work() -> None:
            try:
                run_id = self.recorder.start_arena_run(deals)
                arena.run_tournament(bots, deals_per_pair=deals, progress=progress, jobs=jobs,
                                     should_stop=lambda: state["cancelling"], status=state.update,
                                     on_result=lambda r: self.recorder.record_arena_pair(run_id, r))
            except Cancelled:
                pass  # annulé : les duels déjà finis restent enregistrés
            finally:
                self.running = None

        asyncio.get_running_loop().run_in_executor(None, work)

    def cancel(self) -> None:
        """Arrête le tournoi : les duels en cours sont interrompus, ceux déjà finis restent enregistrés."""
        if self.running is not None:
            self.running["cancelling"] = True


class Room:
    """La salle : une table (au plus) et les navigateurs connectés."""

    def __init__(self, recorder: GameRecorder | None = None) -> None:
        self.recorder = recorder
        self.session: TableSession | None = None
        self.clients: dict[WebSocket, int | None] = {}
        self.speed = "normal"
        self.lock = asyncio.Lock()
        self.runner: asyncio.Task | None = None
        self.seen_event = 0

    # ------------------------------------------------------------ envoi

    def lobby_state(self, ws: WebSocket) -> dict:
        taken = [s for s in self.clients.values() if s is not None]
        return {
            "type": "lobby",
            "bots": {k: v[0] for k, v in BOTS.items()},
            "bot_descriptions": {
                k: PROFILES[k].description if k in PROFILES else BOT_EXTRA_DESCRIPTIONS.get(k, "") for k in BOTS
            },
            "speeds": list(SPEEDS),
            "speed": self.speed,
            "table": None
            if self.session is None
            else {
                "seats": [
                    {"name": s.name, "kind": s.kind, "taken": i in taken}
                    for i, s in enumerate(self.session.seats)
                ],
                "target_score": self.session.target_score,
            },
            "you": self.clients.get(ws),
        }

    async def send(self, ws: WebSocket) -> None:
        with contextlib.suppress(Exception):
            await ws.send_json(self.lobby_state(ws))
            if self.session is not None:
                state = self.session.state_for(self.clients.get(ws))
                state["speed"] = self.speed
                await ws.send_json(state)

    async def broadcast(self) -> None:
        for ws in list(self.clients):
            await self.send(ws)

    # ------------------------------------------------------------ rythme

    def kick(self) -> None:
        """Relance la boucle des bots si elle ne tourne pas."""
        if self.runner is None or self.runner.done():
            self.runner = asyncio.create_task(self.run_bots())

    async def run_bots(self) -> None:
        while True:
            s = self.session
            if s is None:
                return
            if s.bot_to_play():
                delay = SPEEDS[self.speed]
                # Petite pause supplémentaire après un pli, pour avoir le temps de le voir.
                if s.last_trick is not None and not s.deal.observation(0)["current_trick"]["cards"]:
                    delay += 1.0 if self.speed != "instantane" else 0.0
                # Pause plus longue après une prise ou une annonce (affichées à tous).
                if s.last_event_id > self.seen_event:
                    delay = max(delay, EVENT_PAUSE[self.speed])
                self.seen_event = s.last_event_id
                await asyncio.sleep(delay)
                async with self.lock:
                    if self.session is s and s.bot_to_play():
                        # Calcul dans un fil séparé : un bot qui réfléchit (PIMC) ne bloque pas le serveur.
                        await asyncio.to_thread(s.play_bot_move)
                await self.broadcast()
            elif s.waiting_next and not s.has_humans and not s.match.is_over():
                # Partie entre bots : on enchaîne les donnes automatiquement.
                await asyncio.sleep(3.0 if self.speed != "instantane" else 0.3)
                async with self.lock:
                    if self.session is s:
                        s.next_deal()
                await self.broadcast()
            else:
                return

    # ------------------------------------------------------------ messages

    async def handle(self, ws: WebSocket, msg: dict) -> str | None:
        """Traite un message d'un navigateur. Renvoie un message d'erreur éventuel."""
        kind = msg.get("type")
        async with self.lock:
            if kind == "new_table":
                seats = [
                    SeatConfig(kind=str(x.get("kind", "bot")), bot=str(x.get("bot", "aleatoire")),
                               name=str(x.get("name", ""))[:20])
                    for x in msg.get("seats", [])
                ]
                self.session = TableSession(seats, int(msg.get("target_score", 501)), recorder=self.recorder)
                self.seen_event = 0
                if msg.get("speed") in SPEEDS:
                    self.speed = msg["speed"]
                for c in self.clients:
                    self.clients[c] = None
                # Le créateur s'assoit à la première place humaine.
                humans = [i for i, s in enumerate(seats) if s.kind == HUMAN]
                self.clients[ws] = humans[0] if humans else None
            elif kind == "join":
                seat = msg.get("seat")
                if self.session is None:
                    return "aucune table"
                if seat is None:
                    self.clients[ws] = None
                else:
                    seat = int(seat)
                    if not (0 <= seat < 4 and self.session.is_human(seat)):
                        return "cette place n'est pas une place humaine"
                    if any(s == seat for c, s in self.clients.items() if c is not ws):
                        return "cette place est déjà prise"
                    self.clients[ws] = seat
            elif kind == "action":
                seat = self.clients.get(ws)
                if self.session is None or seat is None:
                    return "vous n'êtes pas assis à la table"
                self.session.human_action(seat, int(msg["action"]))
            elif kind == "next_deal":
                if self.session is None:
                    return "aucune table"
                self.session.next_deal()
            elif kind == "replay":
                if self.session is None:
                    return "aucune table"
                old = self.session
                self.session = TableSession(old.seats, old.target_score, recorder=self.recorder)
                self.seen_event = 0
            elif kind == "stop":
                # Arrêter la partie en cours (la table disparaît ; les donnes finies restent enregistrées).
                self.session = None
                self.seen_event = 0
                for c in self.clients:
                    self.clients[c] = None
            elif kind == "speed":
                if msg.get("speed") in SPEEDS:
                    self.speed = msg["speed"]
            else:
                return f"message inconnu : {kind}"
        return None


def create_app(db_path: str | Path | None = None) -> FastAPI:
    """Crée l'application. db_path : fichier où enregistrer les parties (None = pas d'enregistrement)."""
    app = FastAPI(title="Belota")
    room = Room(GameRecorder(db_path) if db_path is not None else None)
    app.state.room = room
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    # ---------------------------------------------------------------- Laboratoire

    def db_path() -> Path:
        if room.recorder is None:
            raise HTTPException(404, "Les parties ne sont pas enregistrées (serveur lancé avec --no-record).")
        return room.recorder.path

    runner = DuelRunner(room.recorder) if room.recorder is not None else None

    @app.get("/api/labo/summary")
    async def labo_summary(humains: int = 0) -> dict:
        return stats.summary(db_path(), bool(humains))

    @app.get("/api/labo/players")
    async def labo_players(humains: int = 0) -> list:
        return stats.players(db_path(), bool(humains))

    @app.get("/api/labo/deals")
    async def labo_deals(humains: int = 0, limit: int = 50) -> list:
        return stats.recent_deals(db_path(), min(limit, 500), bool(humains))

    @app.get("/api/labo/deal/{deal_id}")
    async def labo_deal(deal_id: int) -> dict:
        try:
            return stats.deal_review(db_path(), deal_id)
        except ValueError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/api/labo/duels")
    async def labo_duels() -> dict:
        db_path()
        return {"running": runner.running, "history": room.recorder.duels(), "bots": {k: v[0] for k, v in BOTS.items()}}

    @app.post("/api/labo/duels")
    async def labo_duel_start(body: dict) -> dict:
        db_path()
        try:
            await runner.start(str(body.get("a")), str(body.get("b")), int(body.get("n", 500)))
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    arena_runner = ArenaRunner(room.recorder) if room.recorder is not None else None

    @app.get("/api/labo/arena")
    async def labo_arena() -> dict:
        db_path()
        all_pairs = room.recorder.arena_pairs()
        pairs = arena.current_pairs(all_pairs)
        played: dict[str, int] = {}
        for p in pairs:
            if p.mode == arena.MODE_ELO:
                for b in (p.bot_a, p.bot_b):
                    played[b] = played.get(b, 0) + p.deals

        def group(key: str) -> str:
            if key in arena.SLOW_BOTS:
                return "PIMC (lent)"
            if key.startswith("hybride"):
                return "Hybrides"
            if key.startswith("v_"):
                return "Anciennes versions"
            if key.startswith(("reseau", "net_")):
                return "Réseaux"
            return "Bots à règles"

        return {
            "bots": [{"key": k, "label": v[0], "group": group(k), "default": k in arena.DEFAULT_SELECTION,
                      "cost": arena.bot_cost(k), "deals": played.get(k, 0)} for k, v in BOTS.items()],
            "stale": len(all_pairs) - len(pairs),
            "running": arena_runner.running,
            "elo": arena.elo_ratings(pairs),
            "partner": arena.partner_ratings(pairs),
            "info": room.recorder.arena_info(),
            "anchor": BOTS[arena.ANCHOR_BOT][0],
            "reference": BOTS[arena.REFERENCE_PARTNER][0],
        }

    @app.post("/api/labo/arena")
    async def labo_arena_start(body: dict) -> dict:
        db_path()
        try:
            await arena_runner.start(int(body.get("deals", 200)), [str(b) for b in body.get("bots") or []])
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    @app.post("/api/labo/duels/cancel")
    async def labo_duel_cancel() -> dict:
        runner.cancel()
        return {"ok": True}

    @app.post("/api/labo/arena/cancel")
    async def labo_arena_cancel() -> dict:
        db_path()
        arena_runner.cancel()
        return {"ok": True}

    @app.post("/api/labo/arena/clear")
    async def labo_arena_clear() -> dict:
        db_path()
        if arena_runner.running is not None:
            raise HTTPException(400, "un tournoi est en cours")
        room.recorder.clear_arena()
        return {"ok": True}

    @app.get("/api/labo/training")
    async def labo_training() -> dict:
        from ..neural import models_dir, torch_available

        log = models_dir() / "train_log.jsonl"
        rows = []
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue

        def last_run(kind: str) -> list:
            mine = [r for r in rows if r.get("kind") == kind]
            if not mine:
                return []
            run = mine[-1].get("run")
            return [r for r in mine if r.get("run") == run]

        models = []
        for key, file, label in [("reseau", "reseau.pt", "Réseau (imitation)"), ("reseau_rl", "reseau_rl.pt", "Réseau (renforcement)")]:
            p = models_dir() / file
            models.append({"key": key, "label": label, "exists": p.exists(),
                           "updated": time.strftime("%d/%m/%Y %H:%M", time.localtime(p.stat().st_mtime)) if p.exists() else None})
        return {"torch": torch_available(), "models": models,
                "imitation": last_run("imitation"), "selfplay": last_run("selfplay")}

    trainer = TrainingRunner()
    app.state.trainer = trainer

    @app.get("/api/labo/neural")
    async def labo_neural() -> dict:
        return await asyncio.to_thread(trainer.overview)

    @app.post("/api/labo/neural/estimate")
    async def labo_neural_estimate(body: dict) -> dict:
        try:
            return {"seconds": trainer.estimate_for(str(body.get("kind")), body.get("params") or {})}
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/labo/neural/start")
    async def labo_neural_start(body: dict) -> dict:
        try:
            trainer.start(str(body.get("kind")), body.get("params") or {})
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    @app.post("/api/labo/neural/delete")
    async def labo_neural_delete(body: dict) -> dict:
        try:
            return {"deleted": trainer.delete(str(body.get("kind")), str(body.get("name")))}
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/labo/neural/stop")
    async def labo_neural_stop(body: dict) -> dict:
        trainer.stop(bool(body.get("force", False)))
        return {"ok": True}

    @app.get("/api/labo/roadmap")
    async def labo_roadmap() -> list:
        return [{"phase": p, "title": t, "status": s} for p, t, s in ROADMAP]

    @app.websocket("/ws")
    async def websocket(ws: WebSocket) -> None:
        await ws.accept()
        room.clients[ws] = None
        await room.send(ws)
        try:
            while True:
                msg = await ws.receive_json()
                try:
                    error = await room.handle(ws, msg)
                except (ValueError, KeyError, TypeError) as e:
                    error = str(e)
                if error:
                    await ws.send_json({"type": "error", "message": error})
                await room.broadcast()
                room.kick()
        except WebSocketDisconnect:
            pass
        finally:
            room.clients.pop(ws, None)
            await room.broadcast()

    return app
