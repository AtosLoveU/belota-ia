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


def duel(
    bot_a: str,
    bot_b: str,
    n_deals: int = 500,
    seed: int = 0,
    rules: Rules | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> DuelResult:
    """progress(fait, total) est appelé régulièrement (pour afficher l'avancement)."""
    rules = rules or Rules()
    rng = random.Random(seed)
    agents_a = [make_bot(bot_a, rng.getrandbits(32)) for _ in range(2)]
    agents_b = [make_bot(bot_b, rng.getrandbits(32)) for _ in range(2)]
    diffs = []
    takes = [0, 0]
    made = [0, 0]
    for i in range(n_deals):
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
        if progress is not None and (i + 1) % 10 == 0:
            progress(i + 1, n_deals)
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / max(1, n - 1)
    return DuelResult(
        bot_a,
        bot_b,
        n,
        mean,
        1.96 * math.sqrt(var / n),
        (takes[0] / (2 * n), takes[1] / (2 * n)),
        (made[0] / max(1, takes[0]), made[1] / max(1, takes[1])),
    )


if __name__ == "__main__":
    import sys

    a = sys.argv[1] if len(sys.argv) > 1 else "regles"
    b = sys.argv[2] if len(sys.argv) > 2 else "aleatoire"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    print(duel(a, b, n))
