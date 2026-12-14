"""Le réseau de neurones.

Architecture : un « tronc » commun de trois couches (perceptron multicouche), puis deux têtes :
- la **politique** : une note (logit) pour chacune des 40 actions possibles ; on ne garde que les
  actions autorisées et on les transforme en probabilités ;
- la **valeur** : une estimation de l'écart de points de la donne (mon équipe − l'autre), divisé
  par 100.

Les entrées sont les 484 nombres calculés par le moteur (engine/src/features.rs), avec les
couleurs « canoniques » (atout = couleur 0), suivis pour les réseaux « à entrées dérivées » des 46
entrées dérivées (530 en tout, GUIDE 6.15).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .._moteur import DERIVED_SIZE, FEATURE_SIZE, NUM_ACTIONS

MODEL_VERSION = 1


#: Taille d'entrée d'un réseau à entrées dérivées.
WITH_DERIVED = FEATURE_SIZE + DERIVED_SIZE


class BeloteNet(nn.Module):
    def __init__(self, hidden: int = 512, inputs: int = FEATURE_SIZE) -> None:
        super().__init__()
        self.hidden = hidden
        self.inputs = inputs
        self.trunk = nn.Sequential(
            nn.Linear(inputs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 256),
            nn.ReLU(),
        )
        self.policy = nn.Linear(256, NUM_ACTIONS)
        self.value = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.policy(h), self.value(h).squeeze(-1)


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Met une note très basse aux actions interdites (elles auront une probabilité nulle)."""
    return logits.masked_fill(~mask, -1e9)


def save_model(model: nn.Module, path: str | Path, meta: dict | None = None) -> None:
    """Enregistre un réseau (.pt pour PyTorch) et sa copie lisible par le moteur Rust (.bin)."""
    from .export import bin_path, export_bin

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kind = "croyance" if isinstance(model, BeliefNet) else "jeu"
    torch.save(
        {"version": MODEL_VERSION, "kind": kind, "hidden": model.hidden, "state": model.state_dict(), "meta": meta or {},
         "inputs": getattr(model, "inputs", FEATURE_SIZE)},
        path,
    )
    export_bin(model, bin_path(path))


class BeliefNet(nn.Module):
    """Réseau de croyance : pour chaque carte, qui l'a probablement ?

    Entrée : la même que BeloteNet (ce que voit le joueur, 484 nombres). Sortie : pour chacune
    des 32 cartes (couleurs canoniques : l'atout est la couleur 0), 3 notes, une par autre
    joueur (à ma gauche, mon partenaire, à ma droite… dans l'ordre du jeu). Un softmax sur ces
    3 notes donne les probabilités. Les cartes déjà connues (ma main, cartes jouées) sont
    ignorées à l'entraînement et à l'utilisation."""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.hidden = hidden
        self.trunk = nn.Sequential(
            nn.Linear(FEATURE_SIZE, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.out = nn.Linear(hidden, 32 * 3)

    def heads(self) -> list[nn.Linear]:
        return [self.out]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Notes (n, 32, 3)."""
        return self.out(self.trunk(x)).view(-1, 32, 3)


def load_any(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    """Charge un réseau de jeu (BeloteNet) ou de croyance (BeliefNet)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("version") != MODEL_VERSION:
        raise ValueError(f"version de modèle incompatible : {ckpt.get('version')}")
    if ckpt.get("kind") == "croyance":
        model = BeliefNet(ckpt["hidden"]).to(device)
    else:
        model = BeloteNet(ckpt["hidden"], ckpt.get("inputs", FEATURE_SIZE)).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt.get("meta", {})


def load_model(path: str | Path, device: str = "cpu") -> tuple[BeloteNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("version") != MODEL_VERSION:
        raise ValueError(f"version de modèle incompatible : {ckpt.get('version')}")
    model = BeloteNet(ckpt["hidden"], ckpt.get("inputs", FEATURE_SIZE)).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt.get("meta", {})


def widen(model: BeloteNet, inputs: int = WITH_DERIVED) -> BeloteNet:
    """Copie d'un réseau avec plus d'entrées (les 46 dérivées ajoutées à la fin).

    Les poids des nouvelles entrées partent de 0 : le réseau élargi joue exactement comme
    l'ancien, puis apprend pendant l'imitation à se servir des nouvelles entrées. On garde ainsi
    tout ce que l'ancien réseau savait, au lieu de repartir de zéro."""
    if model.inputs == inputs:
        return model
    if model.inputs > inputs:
        raise ValueError("un réseau ne peut pas perdre d'entrées")
    new = BeloteNet(model.hidden, inputs).to(next(model.parameters()).device)
    new.load_state_dict({k: v for k, v in model.state_dict().items() if k != "trunk.0.weight"}, strict=False)
    with torch.no_grad():
        w = new.trunk[0].weight
        w.zero_()
        w[:, : model.inputs] = model.trunk[0].weight
    return new


def net_inputs(X, D, inputs: int):
    """Entrées d'apprentissage d'un réseau de `inputs` nombres : X (484), suivi de D (46) si
    le réseau a les entrées dérivées. D est None pour des données d'avant les entrées dérivées."""
    import numpy as np

    if inputs == FEATURE_SIZE:
        return X
    if D is None:
        raise ValueError("ces données n'ont pas les entrées dérivées : relancer la génération")
    return np.concatenate([X, D], axis=1)
