"""Export des poids d'un réseau vers le format lu par le moteur Rust (engine/src/nn.rs).

PyTorch enregistre ses réseaux dans des fichiers .pt que seul Python sait lire. Pour que le
moteur Rust puisse utiliser un réseau (recherche de la phase 6, PIMC guidé par le réseau de
croyance), on écrit à côté un fichier .bin très simple : la liste des couches avec leurs
nombres. Il est créé automatiquement à chaque enregistrement d'un réseau.

Format : "BLNN", version 1, nombre de couches du tronc, nombre de têtes, puis pour chaque
couche : sorties, entrées, poids (ligne par sortie), biais. Tout en petit-boutiste, nombres
à virgule sur 4 octets (float32).
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch.nn as nn


def layout(model: nn.Module) -> tuple[list[nn.Linear], list[nn.Linear]]:
    """Couches du tronc (suivies d'un ReLU) et têtes finales, dans l'ordre."""
    trunk = [m for m in model.trunk if isinstance(m, nn.Linear)]
    if hasattr(model, "heads"):
        heads = list(model.heads())
    else:  # BeloteNet : politique puis valeur
        heads = [model.policy, model.value]
    return trunk, heads


def export_bin(model: nn.Module, path: str | Path) -> Path:
    path = Path(path)
    trunk, heads = layout(model)
    parts = [b"BLNN", struct.pack("<III", 1, len(trunk), len(heads))]
    for layer in trunk + heads:
        w = layer.weight.detach().cpu().numpy().astype("<f4")
        b = layer.bias.detach().cpu().numpy().astype("<f4")
        parts.append(struct.pack("<II", w.shape[0], w.shape[1]))
        parts.append(np.ascontiguousarray(w).tobytes())
        parts.append(b.tobytes())
    tmp = path.with_suffix(".bin.tmp")
    tmp.write_bytes(b"".join(parts))
    tmp.replace(path)
    return path


def bin_path(pt_path: str | Path) -> Path:
    return Path(pt_path).with_suffix(".bin")


def ensure_bin(pt_path: str | Path) -> Path:
    """Fichier .bin d'un réseau, créé (ou recréé) s'il manque ou s'il est plus ancien que le .pt."""
    pt_path = Path(pt_path)
    out = bin_path(pt_path)
    if not out.exists() or out.stat().st_mtime < pt_path.stat().st_mtime:
        from .model import load_any

        model, _ = load_any(pt_path)
        export_bin(model, out)
    return out


def main() -> None:
    """Crée (ou met à jour) le fichier .bin de tous les réseaux du dossier models/."""
    from . import models_dir

    for pt in sorted(models_dir().rglob("*.pt")):
        if "versions" in pt.parts:
            continue
        print(f"{pt} → {ensure_bin(pt)}")


if __name__ == "__main__":
    main()
