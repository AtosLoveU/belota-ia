"""Le bot hybride (phase 6.3) : le réseau de neurones + une recherche dans des mondes imaginés.

- Prise et annonces : le réseau décide seul (comme le bot « Réseau »).
- Jeu de la carte : pour chaque carte jouable, le moteur Rust imagine des répartitions des
  cartes cachées (avec le réseau de croyance s'il existe), y joue la carte, puis laisse le
  réseau finir la donne pour les quatre joueurs, chacun ne voyant que sa main. La carte dont
  le résultat moyen est le meilleur est jouée (voir engine/src/hybrid.rs).

Aucun de ces bots n'a besoin de PyTorch : le réseau est calculé par le moteur (fichier .bin).
"""

from __future__ import annotations

import random
from pathlib import Path

from ._moteur import DECLARE_YES, RustNet, Rules, canonical_action, hybrid_scores
from .agents import Agent
from .pimc import default_threads


class RustNetAgent(Agent):
    """Le réseau de neurones calculé par le moteur Rust : joue l'action la plus probable."""

    def __init__(self, net: str | Path, name: str = "Réseau") -> None:
        self.net = RustNet(str(net))
        self.name = name

    def logits(self, obs: dict) -> list[float]:
        return self.net.forward(obs["features"])[0]

    def choose(self, obs: dict) -> int:
        legal = obs["legal_actions"]
        if len(legal) == 1:
            return legal[0]
        z = self.logits(obs)
        perm = obs["suit_perm"]
        return max(legal, key=lambda a: z[canonical_action(a, perm)])


class HybridAgent(Agent):
    def __init__(
        self,
        net: str | Path,
        seed: int | None = None,
        worlds: int = 32,
        threads: int | None = None,
        belief: str | Path | None = None,
        rules: Rules | None = None,
        name: str = "Hybride",
        bidding: str = "reseau",
    ) -> None:
        """bidding : qui décide la prise et les annonces, « reseau » ou « regles » (le bot à
        règles, comme le PIMC : utile pour comparer seulement le jeu de la carte)."""
        self.rng = random.Random(seed)
        self.net_path = str(net)
        self.policy = RustNetAgent(net)
        if bidding == "regles":
            from .heuristic import HeuristicAgent

            self.bidder: Agent = HeuristicAgent("regles", self.rng.getrandbits(32))
        else:
            self.bidder = self.policy
        self.worlds = worlds
        self.threads = threads if threads is not None else default_threads()
        self.belief = str(belief) if belief else None
        self.rules = rules
        self.name = name

    def choose(self, obs: dict) -> int:
        legal = obs["legal_actions"]
        if len(legal) == 1:
            return legal[0]
        if obs["phase"] != "jeu" or DECLARE_YES in legal:
            return self.bidder.choose(obs)
        scores = dict(self.score_cards(obs))
        best = max(scores.values())
        tied = [c for c, v in scores.items() if v >= best - 1e-9]
        if len(tied) == 1:
            return tied[0]
        # À égalité, l'avis du réseau départage.
        z = self.policy.logits(obs)
        perm = obs["suit_perm"]
        return max(tied, key=lambda c: z[canonical_action(c, perm)])

    def score_cards(self, obs: dict) -> list[tuple[int, float]]:
        return hybrid_scores(obs, self.net_path, self.worlds, self.rng.getrandbits(63), self.threads,
                             self.rules, self.belief)
