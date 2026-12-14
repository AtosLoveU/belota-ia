"""Le bot qui joue avec un réseau de neurones."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

from .._moteur import NUM_ACTIONS, canonical_action
from ..agents import Agent
from .model import load_model, masked_logits


class NeuralAgent(Agent):
    """Joue l'action que le réseau juge la meilleure (ou tire au hasard selon ses probabilités)."""

    def __init__(
        self,
        path: str | Path,
        seed: int | None = None,
        greedy: bool = True,
        temperature: float = 1.0,
        device: str = "cpu",
        name: str = "Réseau",
    ) -> None:
        if os.environ.get("BELOTA_PIMC_THREADS") == "1":
            torch.set_num_threads(1)  # dans l'arène, chaque processus n'utilise qu'un cœur
        self.model, self.meta = load_model(path, device)
        self.device = device
        self.greedy = greedy
        self.temperature = temperature
        self.rng = random.Random(seed)
        self.name = name

    def inputs_of(self, obs: dict) -> torch.Tensor:
        """Entrée du réseau (484 nombres, ou 530 s'il a les entrées dérivées)."""
        from ..hybrid import net_input

        x = net_input(obs, self.model.inputs)
        if isinstance(x, bytes):
            x = np.frombuffer(x, dtype=np.float32)
        return torch.tensor(np.asarray(x, dtype=np.float32), device=self.device).unsqueeze(0)

    @torch.no_grad()
    def action_probabilities(self, obs: dict) -> dict[int, float]:
        """Probabilité donnée par le réseau à chaque action autorisée."""
        perm = obs["suit_perm"]
        x = self.inputs_of(obs)
        mask = torch.zeros(1, NUM_ACTIONS, dtype=torch.bool, device=self.device)
        canon = {a: canonical_action(a, perm) for a in obs["legal_actions"]}
        for c in canon.values():
            mask[0, c] = True
        logits, _ = self.model(x)
        probs = torch.softmax(masked_logits(logits, mask) / max(self.temperature, 1e-6), dim=-1)[0]
        return {a: float(probs[c]) for a, c in canon.items()}

    @torch.no_grad()
    def value(self, obs: dict) -> float:
        """Estimation du réseau : écart de points de la donne attendu (mon équipe − l'autre)."""
        x = self.inputs_of(obs)
        _, v = self.model(x)
        return float(v[0]) * 100

    def choose(self, obs: dict) -> int:
        legal = obs["legal_actions"]
        if len(legal) == 1:
            return legal[0]
        probs = self.action_probabilities(obs)
        if self.greedy:
            return max(probs, key=probs.get)
        actions = list(probs)
        return self.rng.choices(actions, weights=[probs[a] for a in actions])[0]
