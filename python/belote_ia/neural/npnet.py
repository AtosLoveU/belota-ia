"""Le réseau de neurones calculé avec numpy seulement (sans PyTorch).

Sert dans les processus qui jouent les donnes du renforcement en parallèle : charger PyTorch
dans chacun d'eux prendrait environ 500 Mo de mémoire et plusieurs secondes de démarrage
(15 processus = 7 à 8 Go !). Pour seulement *utiliser* le réseau (pas l'entraîner), quelques
multiplications de matrices suffisent : numpy le fait très bien, avec ~30 Mo par processus.

Le calcul est exactement celui de BeloteNet (model.py) : trois couches avec ReLU, puis la tête
« politique » (40 notes) et la tête « valeur ».
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: Noms des poids dans BeloteNet (state_dict de PyTorch).
LAYERS = ("trunk.0", "trunk.2", "trunk.4", "policy", "value")


class NumpyNet:
    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        # Matrices transposées une fois pour toutes : x @ W au lieu de x @ W.T.
        self.w = [np.ascontiguousarray(weights[f"{n}.weight"].T, dtype=np.float32) for n in LAYERS]
        self.b = [np.asarray(weights[f"{n}.bias"], dtype=np.float32) for n in LAYERS]
        self.inputs = self.w[0].shape[0]  # 484, ou 530 avec les entrées dérivées

    @classmethod
    def from_torch(cls, model) -> NumpyNet:
        return cls({k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})

    @classmethod
    def load(cls, path: str | Path) -> NumpyNet:
        with np.load(path) as z:
            return cls({k: z[k] for k in z.files})

    @staticmethod
    def save_torch(model, path: str | Path) -> None:
        """Enregistre les poids d'un BeloteNet dans un fichier .npz lisible sans PyTorch."""
        np.savez(path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x : (n, 484 ou 530) → (notes des 40 actions (n, 40), valeurs (n,))."""
        h = np.asarray(x, dtype=np.float32)
        for i in range(3):
            h = np.maximum(h @ self.w[i] + self.b[i], 0.0)
        logits = h @ self.w[3] + self.b[3]
        value = (h @ self.w[4] + self.b[4])[:, 0]
        return logits, value


def masked_log_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Log-probabilités des actions, les actions interdites ayant une probabilité nulle."""
    z = np.where(mask, logits, -1e9).astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))
