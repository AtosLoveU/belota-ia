"""L'interface commune à tous les joueurs (humains, bots, IA).

Un agent reçoit une observation (un dictionnaire : ce que voit son joueur) et renvoie
le numéro d'une action autorisée, prise dans obs["legal_actions"].

Tous les bots du projet hériteront de la classe Agent. Comme ils ne reçoivent que
l'observation, ils ne peuvent pas voir les cartes des autres joueurs.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Callable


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


# ---------------------------------------------------------------------------
# Catalogue des bots disponibles (utilisé par l'interface web et les évaluations).
# Clé = identifiant technique ; valeur = (nom affiché, fonction qui crée le bot à partir d'une graine).


def _catalog() -> dict[str, tuple[str, Callable[[int | None], Agent]]]:
    from .heuristic import PROFILES, HeuristicAgent

    bots: dict[str, tuple[str, Callable[[int | None], Agent]]] = {
        "aleatoire": ("Aléatoire", lambda seed: RandomAgent(seed)),
    }
    for key, profile in PROFILES.items():
        bots[key] = (profile.name, lambda seed, p=profile: HeuristicAgent(p, seed))

    from .pimc import PimcAgent

    bots["pimc"] = ("PIMC", lambda seed: PimcAgent(seed))
    return bots


BOTS = _catalog()


def make_bot(kind: str, seed: int | None = None) -> Agent:
    """Crée un bot du catalogue à partir de son identifiant."""
    if kind not in BOTS:
        raise ValueError(f"bot inconnu : {kind}")
    return BOTS[kind][1](seed)
