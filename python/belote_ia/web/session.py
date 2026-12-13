"""Une table de jeu : la partie en cours, les places (humains ou bots) et ce que voit chacun.

Cette classe ne connaît rien du web : elle fait avancer la partie et prépare, pour chaque
place, l'état à afficher. Le serveur (server.py) s'occupe des connexions et du rythme.
On peut donc la tester sans navigateur.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from .._moteur import (
    DECLARE_YES,
    Deal,
    Match,
    Rules,
    action_name,
    card_name,
)
from ..agents import BOTS, Agent, table_bot
from ..records import GameRecorder

HUMAN = "humain"
BOT = "bot"


@dataclass
class SeatConfig:
    """Configuration d'une place : humain ou bot (avec son type), et un nom affiché."""

    kind: str = BOT
    bot: str = "aleatoire"
    name: str = ""


class TableSession:
    def __init__(
        self,
        seats: list[SeatConfig],
        target_score: int = 501,
        seed: int | None = None,
        recorder: GameRecorder | None = None,
    ):
        if len(seats) != 4:
            raise ValueError("il faut 4 places")
        for i, s in enumerate(seats):
            if s.kind not in (HUMAN, BOT):
                raise ValueError(f"type de place inconnu : {s.kind}")
            if s.kind == BOT and s.bot not in BOTS:
                raise ValueError(f"bot inconnu : {s.bot}")
            if not s.name:
                s.name = f"Joueur {i + 1}" if s.kind == HUMAN else f"Bot {i + 1}"
        if not 1 <= target_score <= 100_000:
            raise ValueError("score visé invalide")
        self.seats = seats
        self.target_score = target_score
        self.rules = Rules(target_score=target_score)
        self.rng = random.Random(seed)
        self.agents: dict[int, Agent] = {
            i: table_bot(s.bot, self.rng.getrandbits(32), seats[(i + 2) % 4].kind == HUMAN)
            for i, s in enumerate(seats) if s.kind == BOT
        }
        self.match = Match(self.rules)
        self.recorder = recorder
        self.match_id = recorder.start_match("web", [asdict(s) for s in seats], self.rules) if recorder else None
        self.deal: Deal | None = None
        self.last_trick: dict | None = None
        self.results: list[dict] = []
        self.log: list[str] = []
        self.waiting_next = False
        self.version = 0  # augmente à chaque changement (utile pour le serveur)
        self._belote_logged = 0
        #: Événements à mettre en avant à l'écran (prise, annonce, annonces dévoilées).
        self.events: list[dict] = []
        self._event_id = 0
        self.start_deal()

    # ------------------------------------------------------------------ état

    @property
    def has_humans(self) -> bool:
        return any(s.kind == HUMAN for s in self.seats)

    def is_human(self, seat: int) -> bool:
        return self.seats[seat].kind == HUMAN

    def bot_to_play(self) -> bool:
        """Vrai si c'est à un bot de jouer."""
        if self.deal is None or self.waiting_next:
            return False
        seat = self.deal.current_player()
        return seat is not None and not self.is_human(seat)

    def human_to_play(self) -> int | None:
        if self.deal is None or self.waiting_next:
            return None
        seat = self.deal.current_player()
        return seat if seat is not None and self.is_human(seat) else None

    # ------------------------------------------------------------ évolution

    def start_deal(self) -> None:
        self.deal = Deal.from_seed(self.rng.getrandbits(64), self.match.dealer, self.rules)
        self.last_trick = None
        self.waiting_next = False
        n = self.match.deals_played + 1
        self._log(f"— Donne {n} : {self.seats[self.deal.dealer].name} distribue, "
                  f"carte retournée {card_name(self.deal.turned_card)}")

    def next_deal(self) -> bool:
        """Passe à la donne suivante (si la donne est finie et la partie pas terminée)."""
        if not self.waiting_next or self.match.is_over():
            return False
        self.start_deal()
        return True

    def play_bot_move(self) -> None:
        assert self.bot_to_play()
        seat = self.deal.current_player()
        agent = self.agents[seat]
        if hasattr(agent, "match"):  # bots qui tiennent compte du score de la partie
            agent.match = {"scores": list(self.match.scores), "pot": self.match.litige_pot,
                           "target": self.target_score}
        action = agent.choose(self.deal.observation(seat))
        self._apply(seat, action)

    def human_action(self, seat: int, action: int) -> None:
        """Action d'un humain. Lève ValueError si ce n'est pas son tour ou si l'action est interdite."""
        if self.human_to_play() != seat:
            raise ValueError("ce n'est pas votre tour")
        if action not in self.deal.legal_actions():
            raise ValueError("action non autorisée")
        self._apply(seat, action)

    def _apply(self, seat: int, action: int) -> None:
        deal = self.deal
        tricks_before = len(deal.observation(seat)["tricks"])
        name = self.seats[seat].name
        deal.apply(action)

        if 32 <= action < DECLARE_YES:  # décisions de prise
            self._log(f"{name} {action_name(action)}")
            if action != 32:
                self._event({"kind": "take", "seat": seat, "trump": deal.trump})
        elif action == DECLARE_YES:
            kinds = deal.observation(seat)["announced"][seat]
            self._log(f"{name} annonce : {', '.join(kinds)}")
            self._event({"kind": "announce", "seat": seat, "kinds": kinds})

        obs = deal.observation(seat)
        if len(obs["tricks"]) > tricks_before:
            self.last_trick = obs["tricks"][-1]
            w = self.last_trick["winner"]
            self._log(f"{self.seats[w].name} remporte le pli")
            if len(obs["tricks"]) == 1:
                for s, kind, cards in obs["revealed"]:
                    self._log(f"Annonce valide : {self.seats[s].name}, {kind} ({' '.join(map(card_name, cards))})")
                if any(obs["announced"]):
                    if obs["revealed"]:
                        team = "A" if obs["revealed"][0][0] % 2 == 0 else "B"
                        self._log(f"L'équipe {team} remporte les annonces")
                    else:
                        self._log("Aucune annonce ne compte")
                    self._event({"kind": "reveal", "items": obs["revealed"], "announced": obs["announced"]})
        if obs["belote"] and obs["belote"][0] == seat and action < 32:
            count = obs["belote"][1]
            if count > self._belote_logged:
                self._log(f"{name} : {'belote' if count == 1 else 'rebelote'} !")
                self._belote_logged = count

        if deal.is_finished():
            self._belote_logged = 0
            self._finish_deal()
        self.version += 1

    def _finish_deal(self) -> None:
        outcome = self.deal.outcome()
        self.match.record(self.deal)
        if self.recorder is not None:
            self.recorder.record_deal(self.match_id, self.match.deals_played, self.deal)
            if self.match.is_over():
                self.recorder.finish_match(self.match_id, self.match.winner, self.match.scores)
        taker = self.deal.taker
        self.results.append(
            {
                "number": self.match.deals_played,
                "kind": outcome["kind"],
                "taker": taker,
                "trump": self.deal.trump,
                "points": outcome["points"],
                "scores": self.match.scores,
            }
        )
        labels = {
            "reussi": "contrat réussi",
            "dedans": "dedans !",
            "litige": "litige",
            "capot": "capot !",
            "redistribution": "tout le monde passe, on redistribue",
        }
        self._log(f"Fin de la donne : {labels[outcome['kind']]} · {outcome['points'][0]} – {outcome['points'][1]}")
        if self.match.is_over():
            w = self.match.winner
            self._log(f"Partie terminée : l'équipe {'A' if w == 0 else 'B'} gagne "
                      f"{self.match.scores[0]} – {self.match.scores[1]}")
        self.waiting_next = True

    def _event(self, ev: dict) -> None:
        self._event_id += 1
        ev["id"] = self._event_id
        self.events.append(ev)
        self.events = self.events[-20:]

    @property
    def last_event_id(self) -> int:
        return self._event_id

    def _log(self, msg: str) -> None:
        self.log.append(msg)
        if len(self.log) > 200:
            self.log = self.log[-200:]

    # ------------------------------------------------------------ affichage

    def state_for(self, seat: int | None) -> dict:
        """L'état à envoyer à un navigateur. seat=None : spectateur."""
        deal = self.deal
        viewer = seat if seat is not None else 0
        obs = deal.observation(viewer)
        if seat is None:
            obs["hand"] = []
            obs["legal_actions"] = []
            obs["my_declarations"] = []
        all_hands = None
        if seat is None and not self.has_humans:
            all_hands = [deal.hand(s) for s in range(4)]  # partie entre bots : on peut tout montrer
        return {
            "type": "state",
            "config": {
                "seats": [asdict(s) for s in self.seats],
                "target_score": self.target_score,
            },
            "you": seat,
            "match": {
                "scores": self.match.scores,
                "litige_pot": self.match.litige_pot,
                "dealer": self.match.dealer,
                "deals_played": self.match.deals_played,
                "winner": self.match.winner,
                "results": self.results,
            },
            "deal": obs,
            "hand_counts": [len(deal.hand(s)) for s in range(4)],
            "all_hands": all_hands,
            "last_trick": self.last_trick,
            "outcome": deal.outcome(),
            "waiting_next": self.waiting_next,
            "log": self.log[-40:],
            "events": self.events[-6:],
        }
