"""L'interface commune à tous les joueurs (humains, bots, IA).

Un agent reçoit une observation (un dictionnaire : ce que voit son joueur) et renvoie
le numéro d'une action autorisée, prise dans obs["legal_actions"].

Tous les bots du projet hériteront de la classe Agent. Comme ils ne reçoivent que
l'observation, ils ne peuvent pas voir les cartes des autres joueurs.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod


class Agent(ABC):
    """Un joueur de belote."""

    #: Nom affiché (interface, statistiques).
    name: str = "agent"

    @abstractmethod
    def choose(self, obs: dict) -> int:
        """Choisit une action parmi obs["legal_actions"]."""

    def on_deal_end(self, deal_outcome: dict) -> None:
        """Appelé à la fin de chaque donne (utile plus tard pour apprendre). Ne fait rien par défaut."""


class RandomAgent(Agent):
    """Joue une action autorisée au hasard. Sert de point de comparaison."""

    name = "aléatoire"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def choose(self, obs: dict) -> int:
        return self.rng.choice(obs["legal_actions"])
