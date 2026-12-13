"""Comparer deux bots en **donnes dupliquées**.

Chaque donne est jouée deux fois avec le même paquet : une fois le bot A tient les places
0 et 2, une fois les places 1 et 3. Les bonnes et mauvaises cartes s'annulent : la
différence de points mesure le talent, pas la chance.

Exemple :
    from belote_ia.evaluation import duel
    print(duel("regles", "aleatoire", n_deals=500))
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from ._moteur import Deal, Rules
from .agents import make_bot
from .table import play_deal


@dataclass
class DuelResult:
    bot_a: str
    bot_b: str
    deals: int
    #: Points moyens marqués par A moins points moyens marqués par B, par donne.
    mean_diff: float
    #: Marge d'erreur (intervalle de confiance à 95 %).
    margin: float
    take_rate: tuple[float, float]
    made_rate: tuple[float, float]

    def __str__(self) -> str:
        return (
            f"{self.bot_a} contre {self.bot_b} sur {self.deals} donnes dupliquées : "
            f"{self.mean_diff:+.1f} ± {self.margin:.1f} points par donne · "
            f"prises {self.take_rate[0]:.0%} / {self.take_rate[1]:.0%} · "
            f"contrats réussis {self.made_rate[0]:.0%} / {self.made_rate[1]:.0%}"
        )


@dataclass
class TeamDuelStats:
    """Résultat brut d'un duel entre deux équipes (chaque équipe = 2 bots, éventuellement différents)."""

    deals: int
    diffs: list[float]          # écart de points (A − B) par donne dupliquée
    wins_a: int                 # donnes dupliquées gagnées par A (écart > 0)
    ties: int
    wins_b: int
    takes: tuple[int, int]      # nombre de prises de A et de B (sur 2 × deals donnes)
    made: tuple[int, int]       # contrats réussis de A et de B


class Cancelled(Exception):
    """Duel ou tournoi arrêté avant la fin (pause ou annulation).

    partial : pour un duel, les donnes déjà jouées (TeamDuelStats), pour pouvoir le reprendre."""

    def __init__(self, partial: "TeamDuelStats | None" = None) -> None:
        super().__init__("arrêté")
        self.partial = partial


def team_duel(
    team_a: tuple[str, str],
    team_b: tuple[str, str],
    n_deals: int = 500,
    seed: int = 0,
    rules: Rules | None = None,
    progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> TeamDuelStats:
    """Duel en donnes dupliquées entre deux équipes.

    team_a = (bot de la 1re place de l'équipe, bot de son partenaire). Chaque donne est jouée
    deux fois : A aux places 0 et 2, puis A aux places 1 et 3, avec le même paquet.
    """
    rules = rules or Rules()
    rng = random.Random(seed)
    agents_a = [make_bot(team_a[k], rng.getrandbits(32)) for k in range(2)]
    agents_b = [make_bot(team_b[k], rng.getrandbits(32)) for k in range(2)]
    diffs: list[float] = []
    takes = [0, 0]
    made = [0, 0]
    def stats() -> TeamDuelStats:
        return TeamDuelStats(len(diffs), list(diffs), sum(1 for x in diffs if x > 0), sum(1 for x in diffs if x == 0),
                             sum(1 for x in diffs if x < 0), (takes[0], takes[1]), (made[0], made[1]))

    for i in range(n_deals):
        if should_stop is not None and should_stop():
            raise Cancelled(stats())
        deal_seed = rng.getrandbits(64)
        dealer = i % 4
        diff = 0.0
        for a_team in (0, 1):
            seats = [None] * 4
            for k in range(2):
                seats[a_team + 2 * k] = agents_a[k]
                seats[1 - a_team + 2 * k] = agents_b[k]
            d = Deal.from_seed(deal_seed, dealer, rules)
            o = play_deal(d, seats)
            diff += o["points"][a_team] - o["points"][1 - a_team]
            if o["taker_team"] is not None:
                side = 0 if o["taker_team"] == a_team else 1
                takes[side] += 1
                made[side] += o["contract_made"]
        diffs.append(diff / 2)
        if progress is not None:
            progress(i + 1, n_deals)
    return TeamDuelStats(
        n_deals,
        diffs,
        sum(1 for x in diffs if x > 0),
        sum(1 for x in diffs if x == 0),
        sum(1 for x in diffs if x < 0),
        (takes[0], takes[1]),
        (made[0], made[1]),
    )


def mean_and_margin(diffs: list[float]) -> tuple[float, float]:
    """Moyenne et marge d'erreur à 95 %."""
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / max(1, n - 1)
    return mean, 1.96 * math.sqrt(var / n)


def merge_stats(a: TeamDuelStats, b: TeamDuelStats) -> TeamDuelStats:
    """Réunit deux morceaux d'un même duel (avant et après une pause)."""
    return TeamDuelStats(a.deals + b.deals, a.diffs + b.diffs, a.wins_a + b.wins_a, a.ties + b.ties, a.wins_b + b.wins_b,
                         (a.takes[0] + b.takes[0], a.takes[1] + b.takes[1]), (a.made[0] + b.made[0], a.made[1] + b.made[1]))


def result_from_stats(bot_a: str, bot_b: str, st: TeamDuelStats) -> DuelResult:
    mean, margin = mean_and_margin(st.diffs)
    n = max(1, st.deals)
    return DuelResult(bot_a, bot_b, st.deals, mean, margin, (st.takes[0] / (2 * n), st.takes[1] / (2 * n)),
                      (st.made[0] / max(1, st.takes[0]), st.made[1] / max(1, st.takes[1])))


def duel(
    bot_a: str,
    bot_b: str,
    n_deals: int = 500,
    seed: int = 0,
    rules: Rules | None = None,
    progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    before: TeamDuelStats | None = None,
) -> DuelResult:
    """Duel entre deux bots : chaque équipe est formée de deux exemplaires du même bot.

    progress(fait, total) est appelé après chaque donne (pour afficher l'avancement) ;
    should_stop() est consulté avant chaque donne : s'il répond oui, le duel s'arrête (Cancelled, avec
    les donnes déjà jouées). before : donnes jouées avant une pause, ajoutées au résultat."""
    try:
        st = team_duel((bot_a, bot_a), (bot_b, bot_b), n_deals, seed, rules, progress, should_stop)
    except Cancelled as c:
        if before is not None and c.partial is not None:
            c.partial = merge_stats(before, c.partial)
        raise
    if before is not None:
        st = merge_stats(before, st)
    return result_from_stats(bot_a, bot_b, st)


if __name__ == "__main__":
    import sys

    a = sys.argv[1] if len(sys.argv) > 1 else "regles"
    b = sys.argv[2] if len(sys.argv) > 2 else "aleatoire"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    print(duel(a, b, n))
