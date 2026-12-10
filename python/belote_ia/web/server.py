"""Serveur web : sert la page et relie les navigateurs à la table de jeu.

- La page (dossier static/) est un simple fichier HTML + CSS + JavaScript.
- Les navigateurs communiquent avec le serveur par WebSocket : une connexion qui reste
  ouverte, dans laquelle le serveur peut envoyer l'état du jeu dès qu'il change.
- Chaque navigateur ne reçoit que ce que voit sa place (pas de triche possible).
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..agents import BOTS
from ..heuristic import PROFILES
from ..records import GameRecorder
from .session import HUMAN, SeatConfig, TableSession

STATIC = Path(__file__).parent / "static"

#: Délai entre deux coups de bots, en secondes, selon la vitesse choisie.
SPEEDS = {"lent": 1.2, "normal": 0.7, "rapide": 0.25, "instantane": 0.0}


class Room:
    """La salle : une table (au plus) et les navigateurs connectés."""

    def __init__(self, recorder: GameRecorder | None = None) -> None:
        self.recorder = recorder
        self.session: TableSession | None = None
        self.clients: dict[WebSocket, int | None] = {}
        self.speed = "normal"
        self.lock = asyncio.Lock()
        self.runner: asyncio.Task | None = None

    # ------------------------------------------------------------ envoi

    def lobby_state(self, ws: WebSocket) -> dict:
        taken = [s for s in self.clients.values() if s is not None]
        return {
            "type": "lobby",
            "bots": {k: v[0] for k, v in BOTS.items()},
            "bot_descriptions": {
                k: PROFILES[k].description if k in PROFILES else "Joue au hasard (pour tester)." for k in BOTS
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
                await asyncio.sleep(delay)
                async with self.lock:
                    if self.session is s and s.bot_to_play():
                        s.play_bot_move()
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
