"""Le bot PIMC côté Python.

La prise et les annonces sont décidées par le bot « Règles ». Le jeu de la carte est calculé
par le moteur Rust (`engine/src/pimc.rs`) : le bot imagine de nombreuses répartitions des
cartes cachées, calcule le meilleur résultat de chaque coup dans chacune avec le solveur à
cartes visibles, et joue le coup dont le résultat moyen est le meilleur.
"""

from __future__ import annotations

import os
import random

from ._moteur import DECLARE_YES, Rules, pimc_scores
from .agents import Agent
from .heuristic import HeuristicAgent


def default_threads() -> int:
    """Nombre de fils de calcul : tous les cœurs sauf un (ou la variable BELOTA_PIMC_THREADS)."""
    env = os.environ.get("BELOTA_PIMC_THREADS")
    if env and env.isdigit():
        return max(1, int(env))
    return max(1, (os.cpu_count() or 2) - 1)


class PimcAgent(Agent):
    def __init__(
        self,
        seed: int | None = None,
        worlds: int = 64,
        threads: int | None = None,
        rules: Rules | None = None,
        name: str = "PIMC",
        belief: str | None = None,
    ) -> None:
        """belief : fichier .bin d'un réseau de croyance (phase 6.2) pour tirer des mondes plus
        réalistes ; sans lui, les mondes sont tirés au hasard parmi les répartitions possibles."""
        self.rng = random.Random(seed)
        self.helper = HeuristicAgent("regles", self.rng.getrandbits(32))
        self.worlds = worlds
        self.threads = threads if threads is not None else default_threads()
        self.rules = rules
        self.name = name
        self.belief = belief

    def choose(self, obs: dict) -> int:
        legal = obs["legal_actions"]
        if len(legal) == 1:
            return legal[0]
        if obs["phase"] != "jeu" or DECLARE_YES in legal:
            return self.helper.choose(obs)
        scores = dict(self.score_cards(obs))
        best = max(scores.values())
        tied = [c for c, v in scores.items() if v >= best - 1e-9]
        if len(tied) == 1:
            return tied[0]
        # À égalité, on départage avec l'avis du bot « Règles ».
        h = self.helper.score_actions(obs)
        return max(tied, key=lambda c: h.get(c, 0.0))

    def score_cards(self, obs: dict) -> list[tuple[int, float]]:
        """Note PIMC de chaque carte jouable (écart moyen de points de donne)."""
        return pimc_scores(obs, self.worlds, self.rng.getrandbits(63), self.threads, self.rules, self.belief)
