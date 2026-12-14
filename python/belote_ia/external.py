"""Bots venus d'ailleurs, pour mesurer nos bots face à d'autres programmes de belote.

« belote-cli » (https://github.com/ElysiumDisc/belote, licence MIT, `pip install belote-cli`) : un
jeu de belote en mode texte avec trois niveaux d'IA à règles (facile, moyen, difficile). On lui
traduit notre observation dans sa propre représentation de la partie (`GameState`) et on lui
demande sa décision.

Pour que la comparaison soit juste :
- il ne voit que ce que voit un joueur (sa main, les cartes jouées, la carte retournée, les
  enchères). Son jeu d'origine lui montre la main de son partenaire : ici, les mains des autres
  sont vides ;
- les variantes « tout atout » et « sans atout » n'existent pas chez nous : au 2e tour, seules
  ses prises dans une couleur sont gardées ;
- les annonces (tierce, belote…) sont décidées par notre bot à règles ;
- si sa carte n'est pas permise par nos règles (elles diffèrent peut-être sur un détail), notre
  bot à règles joue à sa place (compté dans `fallbacks`).
"""

from __future__ import annotations

import random

from ._moteur import DECLARE_YES, PASS, TAKE, TAKE_SUIT_BASE
from .agents import Agent


def available() -> bool:
    try:
        import belote.ai.player  # noqa: F401
    except ImportError:
        return False
    return True


class BeloteCliAgent(Agent):
    """L'IA de belote-cli (niveau `level` : easy, medium, hard) à une place de notre table."""

    def __init__(self, seat_seed: int | None = None, level: str = "hard") -> None:
        from belote.ai.base import Difficulty

        from .heuristic import HeuristicAgent

        self.level = Difficulty[level.upper()]
        self.rng = random.Random(seat_seed)
        self.ai = None  # créé à la première décision (il faut connaître la place)
        self.helper = HeuristicAgent("regles", seat_seed)
        self.fallbacks = 0
        self.decisions = 0

    # -- traduction de nos cartes et de notre observation -----------------------------------
    @staticmethod
    def _card(c: int):
        from belote.deck import Card, Rank, Suit

        suits = [Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS]
        ranks = [Rank.SEVEN, Rank.EIGHT, Rank.NINE, Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING, Rank.ACE]
        return Card(suits[c // 8], ranks[c % 8])

    def _state(self, obs: dict):
        from belote.deck import Suit
        from belote.game.state import GameState, Phase, Seat, TrickCard
        from belote.variants import RuleVariants

        suits = [Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS]
        seat = obs["seat"]
        hands = tuple(tuple(self._card(c) for c in obs["hand"]) if s == seat else () for s in range(4))
        trump = suits[obs["trump"]] if obs["trump"] is not None else None
        bids = []
        for _p, a in obs["bids"]:
            if a == PASS:
                bids.append(None)
            elif a == TAKE:
                bids.append(suits[obs["turned"] // 8] if obs["turned"] is not None else None)
            elif TAKE_SUIT_BASE <= a < TAKE_SUIT_BASE + 4:
                bids.append(suits[a - TAKE_SUIT_BASE])
        playing = obs["phase"] == "jeu"
        nbids = len(obs["bids"])
        tricks = tuple(tuple(TrickCard(Seat(p), self._card(c)) for p, c in t["cards"]) for t in obs["tricks"])
        cur = obs["current_trick"]
        return GameState(
            hands=hands,
            trump=trump,
            contract="normal" if playing else None,
            dealer=Seat(obs["dealer"]),
            leader=Seat(cur["leader"]) if playing and cur["leader"] is not None else Seat(seat),
            turn=Seat(seat),
            phase=Phase.PLAYING if playing else Phase.BIDDING,
            bids=tuple(bids),
            taker=Seat(obs["taker"]) if obs["taker"] is not None else None,
            current_trick=tuple(TrickCard(Seat(p), self._card(c)) for p, c in cur["cards"]),
            completed_tricks=tricks,
            trick_trumps=tuple(trump for _ in tricks),
            up_card=self._card(obs["turned"]) if obs["turned"] is not None else None,
            bidder_index=nbids % 4,
            bidding_round=1 if obs["phase"] == "prise1" else 2,
            first_trick_done=len(tricks) > 0,
            variants=RuleVariants(hide_partner_hand=True),
            _rng=self.rng,
        )

    def choose(self, obs: dict) -> int:
        from belote.ai.player import AIPlayer
        from belote.game.state import Seat

        legal = obs["legal_actions"]
        if len(legal) == 1:
            return legal[0]
        if DECLARE_YES in legal:  # annonces : notre bot à règles
            return self.helper.choose(obs)
        if self.ai is None:
            self.ai = AIPlayer(Seat(obs["seat"]), self.level, rng=self.rng)
        state = self._state(obs)
        self.decisions += 1
        try:
            if obs["phase"] == "jeu":
                self.ai.update_memory(state)
                card = self.ai.decide_card(state)
                c = [s.value for s in type(card.suit)].index(card.suit.value) * 8 + list(type(card.rank)).index(card.rank)
                if c in legal:
                    return c
            else:
                hand = state.hand_of(Seat(obs["seat"]))
                if obs["phase"] == "prise1":
                    bid = self.ai.decide_bid(state)
                    return TAKE if bid is not None and TAKE in legal else PASS
                forbidden = state.up_card.suit if state.up_card else None
                bid = self.ai._suit_bid(hand, state, exclude=forbidden)  # sans « tout atout / sans atout »
                if bid is None:
                    return PASS
                from belote.deck import Suit

                a = TAKE_SUIT_BASE + [Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS].index(bid)
                if a in legal:
                    return a
        except Exception:  # noqa: BLE001, S110 - une IA externe ne doit jamais bloquer une partie
            pass
        self.fallbacks += 1
        return self.helper.choose(obs)
