"""Le réseau de neurones.

Architecture : un « tronc » commun de trois couches (perceptron multicouche), puis deux têtes :
- la **politique** : une note (logit) pour chacune des 40 actions possibles ; on ne garde que les
  actions autorisées et on les transforme en probabilités ;
- la **valeur** : une estimation de l'écart de points de la donne (mon équipe − l'autre), divisé
  par 100.

Les entrées sont les 484 nombres calculés par le moteur (engine/src/features.rs), avec les
couleurs « canoniques » (atout = couleur 0).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .._moteur import FEATURE_SIZE, NUM_ACTIONS

MODEL_VERSION = 1


class BeloteNet(nn.Module):
    def __init__(self, hidden: int = 512, inputs: int = FEATURE_SIZE) -> None:
        """inputs : taille de l'entrée (la donne vue par le joueur ; le réseau de prise selon le
        score y ajoute quelques nombres sur le score de la partie)."""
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
        {"version": MODEL_VERSION, "kind": kind, "hidden": model.hidden, "inputs": getattr(model, "inputs", FEATURE_SIZE),
         "state": model.state_dict(), "meta": meta or {}},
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
    cls = BeliefNet if ckpt.get("kind") == "croyance" else BeloteNet
    model = (BeliefNet(ckpt["hidden"]) if cls is BeliefNet
             else BeloteNet(ckpt["hidden"], ckpt.get("inputs", FEATURE_SIZE))).to(device)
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
