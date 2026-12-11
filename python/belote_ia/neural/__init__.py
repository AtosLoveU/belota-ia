"""Réseau de neurones : modèle, bot, génération de données et entraînement.

Nécessite PyTorch (voir docs/GUIDE.md, phase 5). Sans PyTorch, le reste du projet fonctionne.
"""

from __future__ import annotations

import os
from pathlib import Path


def models_dir() -> Path:
    """Dossier des réseaux entraînés (variable BELOTA_MODELS, par défaut « models »)."""
    return Path(os.environ.get("BELOTA_MODELS", "models"))


def versions_dir() -> Path:
    """Dossier des anciennes versions des réseaux (une copie datée à chaque entraînement)."""
    return models_dir() / "versions"


def save_version(path: str | Path, kind: str) -> Path:
    """Copie un réseau dans models/versions/<kind>_<date>.pt et renvoie le chemin de la copie."""
    import shutil
    import time

    dest = versions_dir() / f"{kind}_{time.strftime('%Y%m%d-%H%M%S')}.pt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)
    return dest


def model_label(stem: str) -> str:
    """Nom affiché d'un réseau du dossier models/."""
    if stem == "reseau":
        return "Réseau (imitation)"
    if stem == "reseau_rl":
        return "Réseau (renforcement)"
    return f"Réseau « {stem} »"


def version_label(stem: str) -> str:
    """« reseau_rl_20261210-234012 » → « Réseau RL du 10/12 23:40 »."""
    kind, _, stamp = stem.rpartition("_")
    name = "Réseau RL" if kind == "reseau_rl" else "Réseau imitation" if kind == "reseau" else kind
    if len(stamp) >= 13 and stamp[8] == "-":
        return f"{name} du {stamp[6:8]}/{stamp[4:6]} {stamp[9:11]}:{stamp[11:13]}"
    return f"{name} {stamp}"


def torch_available() -> bool:
    """PyTorch est-il installé ? (vérifié sans le charger : le charger prend du temps)"""
    import importlib.util

    return importlib.util.find_spec("torch") is not None
