"""Reprise d'une génération de données interrompue au milieu d'un tour (cartes 5 et 6).

Une génération écrit ses paquets (fichiers .npz) dans un dossier, puis, quand elle est finie, un
fichier « termine.json ». Un dossier sans ce fichier est donc une génération interrompue (pause) :
à la reprise, on continue dans ce même dossier en jouant seulement les donnes qui manquent.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DONE_MARK = "termine.json"


def shard_deals(path: Path, legacy: int) -> int:
    """Donnes jouées dans un paquet (les anciens paquets ne le disent pas : `legacy`)."""
    with np.load(path) as z:
        return int(z["deals"]) if "deals" in z.files else legacy


def partial(dirs: list[Path], legacy: int) -> tuple[Path, int] | None:
    """Le dernier dossier de la liste s'il est inachevé : (dossier, donnes déjà jouées)."""
    if not dirs:
        return None
    last = dirs[-1]
    if (last / DONE_MARK).exists():
        return None
    files = sorted(last.glob("*.npz"))
    if not files:
        return None
    return last, sum(shard_deals(f, legacy) for f in files)


def samples_in(folder: Path) -> int:
    n = 0
    for f in folder.glob("*.npz"):
        with np.load(f) as z:
            n += len(z["action"])
    return n


def mark_done(folder: Path, deals: int) -> None:
    (folder / DONE_MARK).write_text(json.dumps({"donnes": deals}), encoding="utf-8")
