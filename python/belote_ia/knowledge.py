"""Ce qu'un joueur peut déduire de la partie : cartes jouées, couleurs coupées, cartes maîtresses.

Un bon joueur de belote « compte les cartes » : il se souvient de ce qui est tombé et en déduit
des informations sur les mains adverses. Par exemple, un joueur qui ne fournit pas à pique
n'a plus de pique ; un joueur qui ne coupe pas alors que son adversaire est maître n'a plus
d'atout.

Tout est calculé uniquement à partir de l'observation du joueur (pas de triche possible).
Le paramètre `remember=False` simule un joueur qui ne compte pas : il ne retient que le pli
en cours (utilisé par les profils « distraits »).
"""

from __future__ import annotations

from math import comb

ALL_CARDS = frozenset(range(32))
TRUMP_STRENGTH = (0, 1, 6, 4, 7, 2, 3, 5)  # par hauteur : 7 8 9 10 V D R A
PLAIN_STRENGTH = (0, 1, 2, 6, 3, 4, 5, 7)
TRUMP_POINTS = (0, 0, 14, 10, 20, 3, 4, 11)
PLAIN_POINTS = (0, 0, 0, 10, 2, 3, 4, 11)
KING, QUEEN = 6, 5


def suit(card: int) -> int:
    return card // 8


def rank(card: int) -> int:
    return card % 8


def points(card: int, trump: int | None) -> int:
    return (TRUMP_POINTS if suit(card) == trump else PLAIN_POINTS)[rank(card)]


def strength(card: int, trump: int | None) -> int:
    """Force d'une carte dans sa couleur (atout ou non)."""
    return (TRUMP_STRENGTH if suit(card) == trump else PLAIN_STRENGTH)[rank(card)]


def beats(challenger: int, current: int, led: int, trump: int) -> bool:
    """Est-ce que `challenger` bat la carte maîtresse `current` ?"""
    ct, bt = suit(challenger) == trump, suit(current) == trump
    if ct != bt:
        return ct
    if ct:
        return strength(challenger, trump) > strength(current, trump)
    if suit(challenger) != led:
        return False
    return suit(current) != led or strength(challenger, trump) > strength(current, trump)


def trick_winner(cards: list[tuple[int, int]], trump: int) -> tuple[int, int] | None:
    """(place, carte) maîtresse d'un pli (complet ou non)."""
    if not cards:
        return None
    led = suit(cards[0][1])
    best = cards[0]
    for s, c in cards[1:]:
        if beats(c, best[1], led, trump):
            best = (s, c)
    return best


def team(seat: int) -> int:
    return seat % 2


class Knowledge:
    def __init__(self, obs: dict, remember: bool = True) -> None:
        self.me: int = obs["seat"]
        self.trump: int | None = obs["trump"]
        self.taker: int | None = obs["taker"]
        self.hand: set[int] = set(obs["hand"])
        self.current: list[tuple[int, int]] = [tuple(x) for x in obs["current_trick"]["cards"]]
        self.tricks_done: int = len(obs["tricks"])
        self.played: set[int] = set()
        #: voids[place][couleur] : ce joueur n'a plus de cartes de cette couleur.
        self.voids = [[False] * 4 for _ in range(4)]
        #: trump_cap[place] : force maximale des atouts qu'il peut encore avoir (7 = aucune limite).
        self.trump_cap = [7] * 4
        #: Cartes dont on sait qui les a (annonces dévoilées, carte retournée, belote).
        self.known: list[set[int]] = [set() for _ in range(4)]
        #: Nombre de cartes encore en main pour chaque joueur.
        self.hand_size = [8] * 4

        all_played_by = [0] * 4
        for t in obs["tricks"]:
            for s, c in t["cards"]:
                all_played_by[s] += 1
        for s, _ in self.current:
            all_played_by[s] += 1
        self.hand_size = [8 - n for n in all_played_by]

        memory = list(obs["tricks"]) if remember else []
        if self.trump is not None:
            for t in memory:
                self._learn_from_trick([tuple(x) for x in t["cards"]])
            self._learn_from_trick(self.current)
        if not remember:
            # Sans mémoire, on connaît quand même les cartes visibles du pli en cours.
            self.played |= {c for _, c in self.current}

        # Cartes connues chez les autres
        for s, _kind, cards in obs.get("revealed", []):
            if s != self.me:
                self.known[s] |= {c for c in cards if c not in self.played}
        turned = obs.get("turned")
        if turned is not None and self.taker is not None and self.taker != self.me and turned not in self.played:
            self.known[self.taker].add(turned)
        belote = obs.get("belote")
        if belote and self.trump is not None and belote[0] != self.me and belote[1] == 1:
            for r in (KING, QUEEN):
                c = self.trump * 8 + r
                if c not in self.played:
                    self.known[belote[0]].add(c)

        known_all = set().union(*self.known)
        self.unknown: set[int] = set(ALL_CARDS) - self.played - self.hand - known_all

    # ------------------------------------------------------------------ déductions

    def _learn_from_trick(self, cards: list[tuple[int, int]]) -> None:
        trump = self.trump
        if not cards:
            return
        led = suit(cards[0][1])
        for i, (s, c) in enumerate(cards):
            self.played.add(c)
            if i == 0:
                continue
            before = cards[:i]
            if suit(c) != led:
                self.voids[s][led] = True
                if suit(c) != trump:
                    w_seat, _ = trick_winner(before, trump)
                    if team(w_seat) != team(s):
                        # Adversaire maître et pas de coupe : il n'a plus d'atout.
                        self.voids[s][trump] = True
            if suit(c) == trump:
                best = max((strength(x, trump) for _, x in before if suit(x) == trump), default=-1)
                if best >= 0 and strength(c, trump) < best:
                    w_seat, _ = trick_winner(before, trump)
                    if led == trump or team(w_seat) != team(s):
                        # Obligé de monter mais a joué plus petit : aucun atout plus fort.
                        self.trump_cap[s] = min(self.trump_cap[s], best)

    # ------------------------------------------------------------------ questions

    def others_in_trick_after_me(self) -> list[int]:
        """Les places qui joueront après moi dans le pli en cours."""
        n_played = len(self.current)
        return [(self.me + k) % 4 for k in range(1, 4 - n_played)]

    def can_hold(self, seat: int, card: int) -> bool:
        """Ce joueur peut-il avoir cette carte ?"""
        if seat == self.me:
            return card in self.hand
        if card in self.known[seat]:
            return True
        if card not in self.unknown:
            return False
        if self.voids[seat][suit(card)]:
            return False
        if suit(card) == self.trump and strength(card, self.trump) > self.trump_cap[seat]:
            return False
        return True

    def prob_has_any(self, seat: int, cards: set[int]) -> float:
        """Probabilité (approchée) que ce joueur ait au moins une de ces cartes."""
        if not cards:
            return 0.0
        if seat == self.me:
            return 1.0 if cards & self.hand else 0.0
        if cards & self.known[seat]:
            return 1.0
        candidates = [c for c in cards if self.can_hold(seat, c)]
        k = len(candidates)
        if k == 0:
            return 0.0
        n = self.hand_size[seat] - len(self.known[seat])  # cartes inconnues de sa main
        if n <= 0:
            return 0.0
        pool = sum(1 for c in self.unknown if self.can_hold(seat, c))
        pool = max(pool, n, k)
        if pool - k < n:
            return 1.0
        return 1.0 - comb(pool - k, n) / comb(pool, n)

    def higher_outside(self, card: int) -> set[int]:
        """Les cartes plus fortes de la même couleur qui ne sont pas dans ma main ni jouées."""
        st = strength(card, self.trump)
        s = suit(card)
        return {
            c
            for c in range(s * 8, s * 8 + 8)
            if strength(c, self.trump) > st and c not in self.played and c not in self.hand
        }

    def is_master(self, card: int) -> bool:
        """La carte est-elle la plus forte restante de sa couleur ?"""
        return not self.higher_outside(card)

    def trumps_outside(self) -> set[int]:
        """Atouts qui ne sont ni joués ni dans ma main."""
        if self.trump is None:
            return set()
        return {c for c in range(self.trump * 8, self.trump * 8 + 8) if c not in self.played and c not in self.hand}

    def opponents_may_have_trump(self) -> bool:
        trumps = self.trumps_outside()
        return any(
            any(self.can_hold(s, c) for c in trumps) for s in range(4) if team(s) != team(self.me)
        )

    def avg_unknown_points(self) -> float:
        """Valeur moyenne d'une carte inconnue (pour estimer ce que les autres vont poser)."""
        pool = self.unknown | set().union(*self.known)
        if not pool:
            return 0.0
        return sum(points(c, self.trump) for c in pool) / len(pool)
