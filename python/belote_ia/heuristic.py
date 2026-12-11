"""Le bot à règles, et ses variantes « faux humains ».

Principe : pour chaque action autorisée, le bot calcule une **note** (en points espérés),
puis choisit.

- Un bot « parfaitement rationnel » choisit toujours l'action la mieux notée.
- Un faux humain choisit au hasard, en favorisant les bonnes notes : c'est la
  **rationalité imparfaite**. La **température** règle l'écart : à 0, toujours la meilleure
  action ; à 4, une action moins bonne de 4 points a environ 2,7 fois moins de chances d'être
  choisie que la meilleure (rapport e = 2,718).
- La **distraction** est la probabilité, à chaque décision, de ne pas compter les cartes (le
  bot ne se souvient alors que du pli en cours).
- Le **seuil de prise** rend un profil plus prudent ou plus audacieux.

Les notes du jeu de la carte viennent d'une estimation simple :
    note = (2 × probabilité de gagner le pli − 1) × points en jeu − coût de la carte
où le « coût » représente ce qu'on perd en se séparant d'une carte utile pour plus tard
(un atout, une carte maîtresse).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from ._moteur import DECLARE_NO, DECLARE_YES, PASS, TAKE, TAKE_SUIT_BASE, heuristic_card_scores
from .agents import Agent
from .knowledge import (
    Knowledge,
    points,
    rank,
    strength,
    suit,
    team,
    trick_winner,
)

# Valeur de chaque carte pour décider de prendre, par hauteur : 7 8 9 10 V D R A
BID_TRUMP_VALUE = (4, 4, 16, 9, 22, 5, 6, 11)
ACE, TEN = 7, 3


@dataclass(frozen=True)
class Profile:
    """Les réglages d'un style de joueur."""

    key: str
    name: str
    description: str
    temperature: float = 0.0
    distraction: float = 0.0
    take_offset: float = 0.0  # ajouté au seuil de prise (positif = plus prudent)
    hide_declarations: float = 0.0  # probabilité de ne pas annoncer


#: Seuil de prise de base (réglé par des duels en donnes dupliquées, voir docs/GUIDE.md).
TAKE_THRESHOLD = 44.0
#: Au 2e tour, on prend un peu moins facilement.
ROUND2_EXTRA = 3.0
#: Importance du « coût » des cartes (garder ses atouts et ses cartes maîtresses), réglée par duels.
COST_WEIGHT = 3.0

PROFILES: dict[str, Profile] = {
    p.key: p
    for p in [
        Profile("regles", "Règles", "Joue toujours le coup le mieux noté, compte toutes les cartes."),
        Profile("bon", "Bon joueur", "Presque toujours le meilleur coup, rarement distrait.",
                temperature=1.5, distraction=0.05),
        Profile("moyen", "Joueur moyen", "Joueur correct, fait des erreurs de temps en temps.",
                temperature=4.0, distraction=0.25),
        Profile("debutant", "Débutant", "Connaît les règles, mais joue souvent approximativement.",
                temperature=10.0, distraction=0.7, take_offset=-4.0, hide_declarations=0.1),
        Profile("prudent", "Prudent", "Ne prend qu'avec un très bon jeu.",
                temperature=2.5, distraction=0.1, take_offset=10.0),
        Profile("audacieux", "Audacieux", "Prend souvent, même avec un jeu moyen.",
                temperature=2.5, distraction=0.1, take_offset=-10.0),
        Profile("distrait", "Distrait", "Joue bien mais oublie souvent les cartes tombées.",
                temperature=2.0, distraction=0.6),
    ]
}


class HeuristicAgent(Agent):
    def __init__(self, profile: Profile | str = "regles", seed: int | None = None) -> None:
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        self.name = self.profile.name
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ choix

    def choose(self, obs: dict) -> int:
        legal = obs["legal_actions"]
        if len(legal) == 1:
            return legal[0]
        scores = self.score_actions(obs)
        return self._pick(scores)

    def score_actions(self, obs: dict) -> dict[int, float]:
        """La note de chaque action autorisée (plus c'est haut, mieux c'est)."""
        legal = obs["legal_actions"]
        phase = obs["phase"]
        if phase in ("prise1", "prise2"):
            return self._score_bids(obs, legal)
        if DECLARE_YES in legal:
            pts = sum(p for _, p, _ in obs["my_declarations"])
            hide = self.rng.random() < self.profile.hide_declarations
            return {DECLARE_YES: 0.0 if hide else float(pts), DECLARE_NO: 0.0 if not hide else 1.0}
        remember = self.rng.random() >= self.profile.distraction
        # Calcul des notes en Rust (engine/src/heuristic.rs) : mêmes nombres que
        # _score_cards ci-dessous, environ 15 fois plus vite.
        return dict(zip(legal, heuristic_card_scores(obs, remember)))

    def _pick(self, scores: dict[int, float]) -> int:
        actions = list(scores)
        t = self.profile.temperature
        if t <= 0:
            return max(actions, key=lambda a: scores[a])
        best = max(scores.values())
        weights = [math.exp((scores[a] - best) / t) for a in actions]
        return self.rng.choices(actions, weights=weights)[0]

    # ------------------------------------------------------------------ prise

    def _score_bids(self, obs: dict, legal: list[int]) -> dict[int, float]:
        hand = set(obs["hand"]) | {obs["turned"]}  # le preneur reçoit la carte retournée
        threshold = TAKE_THRESHOLD + self.profile.take_offset
        if obs["phase"] == "prise2":
            threshold += ROUND2_EXTRA
        scores = {}
        for a in legal:
            if a == PASS:
                scores[a] = 0.0
            elif a == TAKE:
                scores[a] = bid_value(hand, suit(obs["turned"])) - threshold
            else:
                scores[a] = bid_value(hand, a - TAKE_SUIT_BASE) - threshold
        return scores

    # ------------------------------------------------------------------ jeu de la carte

    def _score_cards(self, obs: dict, kn: Knowledge, legal: list[int]) -> dict[int, float]:
        """Version Python de référence (la version utilisée est en Rust, voir score_actions).
        Un test vérifie que les deux donnent exactement les mêmes notes."""
        trump = kn.trump
        me = kn.me
        cur = kn.current
        after = kn.others_in_trick_after_me()
        table_pts = sum(points(c, trump) for _, c in cur)
        expected_rest = kn.avg_unknown_points() * len(after)
        last_trick = kn.tricks_done == 7
        bonus = 10 if last_trick else 0
        my_team_took = kn.taker is not None and team(kn.taker) == team(me)
        partner = (me + 2) % 4

        scores = {}
        for c in legal:
            new = cur + [(me, c)]
            w_seat, w_card = trick_winner(new, trump)
            if team(w_seat) == team(me):
                p = hold_probability(kn, w_card, new, after)
            elif partner in after:
                p = 0.8 * beat_probability(kn, partner, w_card, new) * \
                    hold_probability(kn, w_card, new, [s for s in after if after.index(s) > after.index(partner)])
            else:
                p = 0.0
            stake = table_pts + points(c, trump) + expected_rest + bonus
            score = (2 * p - 1) * stake - (0 if last_trick else card_cost(kn, c))

            if not cur:  # j'entame
                score += lead_bonus(kn, c, my_team_took)
            scores[c] = score
        return scores


# ---------------------------------------------------------------------- fonctions d'évaluation


def bid_value(hand: set[int], trump: int) -> float:
    """Force d'une main pour jouer à cet atout (carte retournée comprise)."""
    v = 0.0
    trumps = [c for c in hand if suit(c) == trump]
    v += sum(BID_TRUMP_VALUE[rank(c)] for c in trumps)
    ranks = {rank(c) for c in trumps}
    if 6 in ranks and 5 in ranks:  # roi + dame d'atout : belote
        v += 10
    v += 6 * max(0, len(trumps) - 3)
    for s in range(4):
        if s == trump:
            continue
        side = [rank(c) for c in hand if suit(c) == s]
        if ACE in side:
            v += 10
            if TEN in side:
                v += 6
        elif TEN in side and len(side) >= 3:
            v += 3
        if not side and len(trumps) >= 3:
            v += 4  # couleur coupée : on pourra couper
    return v


def beat_probability(kn: Knowledge, seat: int, best: int, cards: list[tuple[int, int]]) -> float:
    """Probabilité que `seat` puisse battre la carte maîtresse `best` du pli."""
    trump = kn.trump
    led = suit(cards[0][1])
    higher = kn.higher_outside(best)
    if suit(best) == trump:
        if led == trump:
            return kn.prob_has_any(seat, higher)
        p_void = void_probability(kn, seat, led)
        return p_void * kn.prob_has_any(seat, higher)
    # meilleure carte = couleur demandée (pas d'atout dans le pli)
    p_higher = kn.prob_has_any(seat, higher)
    p_void = void_probability(kn, seat, led)
    p_trump = kn.prob_has_any(seat, kn.trumps_outside())
    return min(1.0, p_higher + p_void * p_trump)


def void_probability(kn: Knowledge, seat: int, s: int) -> float:
    if kn.voids[seat][s]:
        return 1.0
    outside = {c for c in range(s * 8, s * 8 + 8) if c not in kn.played and c not in kn.hand}
    return 1.0 - kn.prob_has_any(seat, outside)


def hold_probability(kn: Knowledge, best: int, cards: list[tuple[int, int]], after: list[int]) -> float:
    """Probabilité que `best` reste maîtresse face aux adversaires qui jouent encore."""
    p = 1.0
    for s in after:
        if team(s) == team(kn.me):
            continue
        p *= 1.0 - beat_probability(kn, s, best, cards)
    return p


def card_cost(kn: Knowledge, c: int) -> float:
    """Ce qu'on perd pour la suite en jouant cette carte maintenant."""
    trump = kn.trump
    if suit(c) == trump:
        base = 2.0 + 1.2 * strength(c, trump)
    elif kn.is_master(c):
        base = 0.6 * points(c, trump) + 3.0
    else:
        base = 0.1 * points(c, trump)
    return COST_WEIGHT * base


def lead_bonus(kn: Knowledge, c: int, my_team_took: bool) -> float:
    """Habitudes d'entame."""
    trump = kn.trump
    bonus = 0.0
    if suit(c) == trump:
        if my_team_took and kn.opponents_may_have_trump():
            bonus += 8.0 + (4.0 if kn.is_master(c) else 0.0)  # faire tomber les atouts
        elif not my_team_took:
            bonus -= 6.0  # en défense, on n'entame pas atout
    else:
        partner = (kn.me + 2) % 4
        if kn.voids[partner][suit(c)] and not kn.voids[partner][trump]:
            bonus += 4.0  # le partenaire peut couper
    return bonus
