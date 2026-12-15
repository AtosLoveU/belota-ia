"""Serveur web : sert la page et relie les navigateurs à la table de jeu.

- La page (dossier static/) est un simple fichier HTML + CSS + JavaScript.
- Les navigateurs communiquent avec le serveur par WebSocket : une connexion qui reste
  ouverte, dans laquelle le serveur peut envoyer l'état du jeu dès qu'il change.
- Chaque navigateur ne reçoit que ce que voit sa place (pas de triche possible).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import time
from pathlib import Path

import random

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import arena, stats
from ..agents import BOTS
from ..evaluation import Cancelled, TeamDuelStats, duel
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
    "hybride_apprise": "Comme Hybride, mais la prise est décidée par le réseau de prise, entraîné sur les vrais résultats des donnes. "
                       "Le meilleur bot : dans une partie avec des humains, il imagine 64 donnes par décision.",
    "hybride_apprise_croyance": "Hybride (prise apprise), avec le réseau de croyance pour imaginer des mondes plus probables.",
    "hybride_apprise_fin6": "Hybride (prise apprise), avec la fin de donne calculée exactement dès 6 cartes (plus juste, plus lent).",
    "hybride_apprise_hyb": "Hybride, avec un réseau de prise appris sur des donnes jouées par le bot hybride lui-même.",
    "hybride_apprise_humain": "Hybride, avec le réseau de prise appris avec des faux humains pour partenaires. À une table, il remplace automatiquement « Hybride (prise apprise) » quand son partenaire est un humain.",
    "hybride_apprise_humains": "Hybride, avec le réseau de prise appris seul avec trois faux humains (essai : il prend encore plus souvent, car les faux humains défendent moins bien que de vrais joueurs).",
    "hybride_apprise_m64": "Hybride (prise apprise) qui imagine 64 donnes par décision au lieu de 32 : plus juste, deux fois plus lent.",
    "hybride_apprise_m128": "Hybride (prise apprise) qui imagine 128 donnes par décision : plus juste, quatre fois plus lent.",
    "hybride_apprise_m64_fin6": "Hybride (prise apprise), 64 donnes imaginées et fin de donne calculée dès 6 cartes.",
    "externe_medium": "L'IA « moyenne » du jeu belote-cli (un autre programme, à règles), pour se mesurer à l'extérieur.",
    "externe_hard": "L'IA « difficile » du jeu belote-cli (un autre programme, à règles). Elle prend beaucoup trop : plus faible que « moyen ».",
    "hybride_apprise_m64_precis": "Hybride (prise apprise), 64 donnes imaginées, et 192 de plus quand deux cartes sont presque à égalité (choix serrés moins au hasard). Plus lent.",
    "hybride_apprise_modele": "Hybride (prise apprise), qui imagine son partenaire jouant comme un humain (le bot à règles) plutôt que comme lui-même. À mesurer avec un partenaire humain.",
}

#: Avancement du projet, affiché dans le Laboratoire.
#: Avancement du projet : phases, étapes (avec leur état) et résultat principal.
ROADMAP = [
    {"phase": "0", "title": "Moteur de règles en Rust", "status": "termine",
     "items": [("Règles de la belote classique avec annonces, règles maison (monter à l'atout, pisser…)", "termine"),
               ("Comptage : contrat, dedans, capot, litige reporté, belote, partie en 501", "termine"),
               ("Tests automatiques du moteur", "termine")]},
    {"phase": "0b", "title": "Pont Python ↔ Rust", "status": "termine",
     "items": [("Module compilé _moteur (PyO3, maturin)", "termine"),
               ("Observation d'un joueur (ce qu'il voit) et numéros d'actions communs", "termine")]},
    {"phase": "1", "title": "Bot à règles et faux humains", "status": "termine",
     "items": [("Bot « Règles » (prise, annonces, jeu de la carte)", "termine"),
               ("Profils de faux humains : bon joueur, moyen, débutant, prudent, audacieux, distrait", "termine"),
               ("Enregistrement des parties dans data/belota.db", "termine"),
               ("Bot à règles porté en Rust (notes identiques, beaucoup plus rapide)", "termine")]},
    {"phase": "2a", "title": "Interface web pour jouer", "status": "termine",
     "items": [("Table, prise, annonces, plis, feuille de score, vitesses des bots", "termine"),
               ("Parties entre bots à regarder", "termine"),
               ("Cartes proposées en jaune pendant la prise, annonces remportées, arrêt de la partie", "termine")]},
    {"phase": "2b", "title": "Laboratoire", "status": "termine",
     "items": [("Statistiques par joueur, résumé des bots et des entraînements", "termine"),
               ("Duels entre bots, avec estimation du temps", "termine"),
               ("Revoir les parties donne par donne, avec l'avis du bot à règles", "termine"),
               ("Entraînement depuis l'interface : reprise, courbes en direct, estimation des durées", "termine")]},
    {"phase": "3", "title": "Arène : classement Elo des bots", "status": "termine",
     "items": [("Donnes dupliquées, modèle de Bradley-Terry, repère Règles = 1500", "termine"),
               ("Classement avec un partenaire humain moyen", "termine"),
               ("Tournois qui ne jouent que ce qui manque, versions des bots", "termine")]},
    {"phase": "4", "title": "Bot PIMC (recherche par échantillonnage)", "status": "termine",
     "result": "Elo 1672 (Règles 1500)",
     "items": [("Mondes imaginés compatibles avec ce qu'on sait", "termine"),
               ("Solveur à cartes visibles (alpha-bêta, MTD(f)), 2,7 fois plus rapide après optimisation", "termine")]},
    {"phase": "5", "title": "Réseau de neurones", "status": "termine",
     "result": "Réseau (renforcement) : Elo 1621",
     "items": [("Imitation du PIMC", "termine"),
               ("Renforcement en jouant contre lui-même (PPO), en parallèle sur tous les cœurs", "termine")]},
    {"phase": "6", "title": "IA hybride (niveau 5)", "status": "en_cours",
     "result": "Hybride (prise apprise) : Elo 1703, +6,5 ± 3,4 par donne contre le PIMC",
     "items": [("6.1 Réseau calculé par le moteur Rust (42 µs par décision)", "termine"),
               ("6.2 Réseau de croyance : qui a quelles cartes (54 % de bonnes réponses contre 33 % au hasard) ; "
                "peu d'effet sur la force", "termine"),
               ("6.3 Recherche hybride : le réseau joue la suite des mondes imaginés ; fin de donne calculée "
                "par le solveur (5 dernières cartes) ; jeu de la carte égal au PIMC, 10 fois plus rapide", "termine"),
               ("6.4 Itération experte : le bot hybride devient le professeur du réseau (+10 points pour le "
                "réseau seul)", "termine"),
               ("6.5 Réseau de prise appris sur les vrais résultats des donnes : premier bot devant le PIMC", "termine"),
               ("Prise apprise sur des donnes jouées par l'hybride (plus de données en cours) ; fin calculée dès "
                "6 cartes (pas de gain net)", "en_cours"),
               ("6.6 Modélisation du partenaire (prise apprise avec des humains, modèle du partenaire au jeu "
                "de la carte) : pas de gain net mesuré", "termine")]},
    {"phase": "7", "title": "Jeu en ligne", "status": "a_venir",
     "items": [("Plusieurs tables, comptes des joueurs", "a_venir"),
               ("Bots « faux humains » réalistes pour compléter les tables", "a_venir")]},
    {"phase": "8", "title": "Application", "status": "a_venir",
     "items": [("Seulement si on la décide, à la fin", "a_venir")]},
]


class DuelRunner:
    """Lance un duel à la fois, en arrière-plan, et retient son avancement.

    Un duel peut être mis en pause : les donnes déjà jouées sont gardées dans un fichier
    (data/duel_pause.json), et « Reprendre » joue celles qui manquent puis enregistre le tout."""

    def __init__(self, recorder: GameRecorder) -> None:
        self.recorder = recorder
        self.running: dict | None = None

    @property
    def pause_file(self) -> Path:
        return Path(self.recorder.path).parent / "duel_pause.json"

    def paused(self) -> dict | None:
        try:
            p = json.loads(self.pause_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return {"bot_a": p["bot_a"], "bot_b": p["bot_b"], "done": p["stats"]["deals"], "total": p["total"]}

    def discard(self) -> None:
        self.pause_file.unlink(missing_ok=True)

    async def resume(self) -> None:
        try:
            p = json.loads(self.pause_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ValueError("aucun duel en pause") from e
        before = TeamDuelStats(**{**p["stats"], "takes": tuple(p["stats"]["takes"]), "made": tuple(p["stats"]["made"])})
        await self.start(p["bot_a"], p["bot_b"], p["total"], before=before)

    async def start(self, bot_a: str, bot_b: str, n: int, before: TeamDuelStats | None = None) -> None:
        if self.running is not None:
            raise ValueError("un duel est déjà en cours")
        if bot_a not in BOTS or bot_b not in BOTS:
            raise ValueError("bot inconnu")
        if not 10 <= n <= 20_000:
            raise ValueError("nombre de donnes entre 10 et 20 000")
        if before is None and self.paused():
            raise ValueError("un duel est en pause : le reprendre ou l'abandonner d'abord")
        done0 = before.deals if before else 0
        self.running = {"bot_a": bot_a, "bot_b": bot_b, "done": done0, "total": n, "cancelling": False,
                        "pausing": False, "started": time.time(), "last": time.time(), "done_at_start": done0}
        state = self.running

        def progress(done: int, total: int) -> None:
            # « started », « last » et « done_at_start » servent à l'estimation du temps restant.
            state.update(done=done0 + done, last=time.time())

        def work() -> None:
            try:
                result = duel(bot_a, bot_b, n - done0, seed=random.getrandbits(32), progress=progress,
                              should_stop=lambda: state["cancelling"] or state["pausing"], before=before)
                self.recorder.record_duel(result)
                self.discard()
            except Cancelled as c:
                if state["pausing"] and c.partial is not None:
                    # Pause : on garde les donnes jouées pour reprendre plus tard.
                    self.pause_file.write_text(json.dumps({"bot_a": bot_a, "bot_b": bot_b, "total": n,
                                                           "stats": dataclasses.asdict(c.partial)}), encoding="utf-8")
                else:
                    self.discard()  # annulé : rien n'est gardé
            finally:
                self.running = None

        asyncio.get_running_loop().run_in_executor(None, work)

    def cancel(self, pause: bool = False) -> None:
        """Arrête le duel à la fin de la donne en cours : en pause (reprise possible) ou annulé."""
        if self.running is not None:
            self.running["pausing" if pause else "cancelling"] = True


class ArenaRunner:
    """Lance un tournoi de l'arène à la fois, en arrière-plan."""

    def __init__(self, recorder: GameRecorder) -> None:
        self.recorder = recorder
        self.running: dict | None = None

    @property
    def pause_file(self) -> Path:
        return Path(self.recorder.path).parent / "tournoi_pause.json"

    def paused(self) -> dict | None:
        """Tournoi en pause : objectif et bots choisis (la reprise joue ce qui manque encore)."""
        try:
            return json.loads(self.pause_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    async def resume(self) -> None:
        p = self.paused()
        if p is None:
            raise ValueError("aucun tournoi en pause")
        self.pause_file.unlink(missing_ok=True)
        await self.start(int(p["deals"]), list(p["bots"]))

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
        self.pause_file.unlink(missing_ok=True)
        self.running = {"done": 0, "total": len(jobs), "deals": deals, "cancelling": False, "pausing": False,
                        "with_slow": any(b in arena.SLOW_BOTS for b in bots), "bots": len(bots)}
        state = self.running

        def progress(done: int, total: int) -> None:
            state.update(done=done, total=total)

        def work() -> None:
            try:
                run_id = self.recorder.start_arena_run(deals)
                arena.run_tournament(bots, deals_per_pair=deals, progress=progress, jobs=jobs,
                                     should_stop=lambda: state["cancelling"] or state["pausing"], status=state.update,
                                     on_result=lambda r: self.recorder.record_arena_pair(run_id, r))
            except Cancelled:
                # Les morceaux de duels déjà finis restent enregistrés dans tous les cas ; en pause, on
                # retient aussi l'objectif et les bots pour pouvoir reprendre.
                if state["pausing"]:
                    self.pause_file.write_text(json.dumps({"deals": deals, "bots": bots}), encoding="utf-8")
            finally:
                self.running = None

        asyncio.get_running_loop().run_in_executor(None, work)

    def cancel(self, pause: bool = False) -> None:
        """Arrête le tournoi : les morceaux en cours sont interrompus, ceux déjà finis restent enregistrés."""
        if self.running is not None:
            self.running["pausing" if pause else "cancelling"] = True
        elif not pause:
            self.pause_file.unlink(missing_ok=True)  # abandonner un tournoi en pause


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

    @app.post("/api/labo/deal/{deal_id}/verifier")
    async def labo_verify(deal_id: int, body: dict) -> dict:
        """Vérifie un de mes choix avec les vraies cartes : body {step, options} (voir verification.py)."""
        from ..verification import verify_choice

        try:
            return await asyncio.to_thread(verify_choice, db_path(), deal_id, int(body["step"]),
                                           [int(a) for a in body["options"]], int(body.get("runs") or 24))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/conseil")
    async def conseil(body: dict) -> dict:
        """Le conseiller : état de la donne vu par le bot, et son choix quand c'est à lui (voir advisor.py)."""
        from ..advisor import AdvisorError, advise

        try:
            return await asyncio.to_thread(advise, body)
        except AdvisorError as e:
            raise HTTPException(400, str(e)) from e

    # ------------------------------------------------ Lire une partie de belote.com (vidéo)
    scan_job: dict = {"state": "libre"}

    @app.post("/api/scan/video")
    async def scan_video(request: Request, name: str = "video.mp4") -> dict:
        """Reçoit une vidéo d'écran (corps brut de la requête) et la lit en arrière-plan."""
        if scan_job.get("state") == "lecture":
            raise HTTPException(409, "une vidéo est déjà en cours de lecture")
        folder = Path("data") / "videos"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (time.strftime("%Y%m%d-%H%M%S-") + Path(name).name)
        with path.open("wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        scan_job.clear()
        scan_job.update({"state": "lecture", "video": path.name, "seconds": 0})

        def work() -> None:
            from ..scan.video import read_frames, to_text, video_frames

            try:
                deals = read_frames(video_frames(str(path)),
                                    progress=lambda k: scan_job.__setitem__("seconds", k // 3))
                text, notes = to_text(deals, title=f"Partie lue dans {path.name}")
                scan_job.update({"state": "fini", "text": text, "notes": notes, "deals": len(deals)})
            except Exception as e:  # noqa: BLE001
                scan_job.update({"state": "erreur", "error": str(e)})

        asyncio.get_running_loop().run_in_executor(None, work)
        return {"ok": True}

    @app.get("/api/scan/etat")
    async def scan_state() -> dict:
        return scan_job

    @app.post("/api/scan/importer")
    async def scan_import(body: dict) -> dict:
        """Importe le texte (relu et corrigé si besoin) comme une partie « enregistrée »."""
        from ..import_partie import ImportError_, import_file

        if room.recorder is None:
            raise HTTPException(400, "pas de base de données")
        folder = Path("parties")
        folder.mkdir(exist_ok=True)
        path = folder / f"lue-{time.strftime('%Y%m%d-%H%M%S')}.txt"
        path.write_text(str(body.get("text") or ""), encoding="utf-8")
        try:
            r = await asyncio.to_thread(import_file, path, room.recorder.path, lambda m: None)
        except ImportError_ as e:
            raise HTTPException(400, str(e)) from e
        scan_job.clear()
        scan_job["state"] = "libre"
        return {"match_id": r["match_id"], "deals": len(r["deal_ids"]), "file": str(path)}

    @app.post("/api/conseil/enregistrer")
    async def conseil_save(body: dict) -> dict:
        """Enregistre une donne du Conseiller (avec les conseils du bot), pour la revoir dans
        « Revoir les parties ». body : state, advices {n: {action, values}}, match_id, deal_id (à
        remplacer), number, scores, winner. Une donne inachevée est enregistrée aussi (elle est
        remplacée au fil de la saisie, puis par la donne terminée)."""
        from ..advisor import AdvisorError, bot_label, deal_to_save

        if room.recorder is None:
            raise HTTPException(400, "pas de base de données")
        try:
            state, deal, known = await asyncio.to_thread(deal_to_save, body.get("state") or {})
        except AdvisorError as e:
            raise HTTPException(400, str(e)) from e
        rec = room.recorder
        match_id = body.get("match_id")
        if not match_id:
            seats = [{"kind": "conseil", "bot": state.bot, "name": "Bot conseillé"},
                     {"kind": "humain", "name": "Adversaire après"},
                     {"kind": "humain", "name": "Partenaire"},
                     {"kind": "humain", "name": "Adversaire avant"}]
            match_id = rec.start_match("conseiller", seats, deal.rules)
        if body.get("deal_id"):
            rec.delete_deal(int(body["deal_id"]))
        advices = {str(k): v for k, v in (body.get("advices") or {}).items()}
        notes = {"source": "conseiller", "bot": state.bot, "bot_label": bot_label(state.bot), "advices": advices}
        if known is not None:
            notes["known"] = known  # donne inachevée : les cartes vraiment vues de chaque place
        deal_id = rec.record_deal(int(match_id), int(body.get("number") or 1), deal, notes=notes,
                                  unfinished=known is not None)
        if known is None and body.get("winner") is not None:
            scores = body.get("scores") or [0, 0]
            rec.finish_match(int(match_id), int(body["winner"]), [int(scores[0]), int(scores[1])])
        return {"match_id": match_id, "deal_id": deal_id}

    @app.get("/api/conseil/bots")
    async def conseil_bots() -> list:
        return [{"key": k, "label": v[0]} for k, v in BOTS.items()]

    @app.get("/api/labo/duels")
    async def labo_duels() -> dict:
        db_path()
        return {"running": runner.running, "paused": runner.paused(), "history": room.recorder.duels(),
                "bots": {k: v[0] for k, v in BOTS.items()}}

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
            "paused": arena_runner.paused(),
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
    async def labo_duel_cancel(body: dict | None = None) -> dict:
        """Arrêter le duel en cours : {"pause": true} le met en pause (reprise possible), sinon il est annulé."""
        runner.cancel(bool((body or {}).get("pause", False)))
        return {"ok": True}

    @app.post("/api/labo/duels/resume")
    async def labo_duel_resume() -> dict:
        db_path()
        try:
            await runner.resume()
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    @app.post("/api/labo/duels/discard")
    async def labo_duel_discard() -> dict:
        db_path()
        runner.discard()
        return {"ok": True}

    @app.post("/api/labo/arena/cancel")
    async def labo_arena_cancel(body: dict | None = None) -> dict:
        db_path()
        arena_runner.cancel(bool((body or {}).get("pause", False)))
        return {"ok": True}

    @app.post("/api/labo/arena/resume")
    async def labo_arena_resume() -> dict:
        db_path()
        try:
            await arena_runner.resume()
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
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
        return [{**r, "items": [{"text": t, "status": st} for t, st in r["items"]]} for r in ROADMAP]

    @app.get("/api/labo/overview")
    async def labo_overview() -> dict:
        from .overview import overview

        recorder = room.recorder
        return await asyncio.to_thread(overview, recorder, recorder.path if recorder else None)

    @app.get("/api/labo/matches")
    async def labo_matches(humains: int = 0, limit: int = 30) -> list:
        return stats.recent_matches(db_path(), min(limit, 200), bool(humains))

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
