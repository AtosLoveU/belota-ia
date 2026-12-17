"""Le modèle de lecture : les formes connues des rangs et des couleurs (vecteurs), et l'image du
badge « 1er ». Il a été construit à partir d'une partie filmée sur belote.com (14/12/2026),
lue à la main puis vérifiée (fichier `belote_com.npz` à côté de ce fichier). Pour le cadre
« Dernier pli », chaque exemple y est aussi en copies réduites et compressées (comme une image de
« Lien avec Windows »), pour bien lire une image moins nette.

« chip » : des images de la pastille d'atout, affichée sous le nom du preneur pendant toute la
donne (une par couleur et par place où elle a été vue ; parties des 15 et 16/12/2026).

« align » : la table vue au quart de sa taille (médiane de nombreuses images : seules les parties
fixes restent) et son masque (les parties qui servent à recaler : cadre central, bande noire de
gauche, boutons sur les côtés ; rien d'autre n'est gardé dans l'image).

« msg » : le texte (en noir et blanc) des messages d'annonce affichés au centre après le 1er pli :
« Égalité: aucune… », « Ils marquent », « Vous marquez », et les chiffres 0, 2, 5 vus dans
« 20 pts » et « 50 pts »."""

from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).with_name("belote_com.npz")


def save(model: dict, path: str | Path = MODEL_PATH) -> None:
    arrays = {"badge": model["badge"]}
    if model.get("chip"):
        arrays["chip_names"] = np.array([n for n, _ in model["chip"]])
        arrays["chip_imgs"] = np.stack([im for _, im in model["chip"]]).astype(np.uint8)
    if model.get("align") is not None:
        arrays["align_ref"], arrays["align_mask"] = model["align"]
    for name, img in (model.get("msg") or {}).items():
        arrays["msg_" + name] = img
    for part in ("box", "corner"):
        for kind in ("rank", "suit"):
            items = model[part][kind]
            arrays[f"{part}_{kind}_names"] = np.array([n for n, _ in items])
            arrays[f"{part}_{kind}_vecs"] = np.stack([v for _, v in items]).astype(np.float16)
    np.savez_compressed(path, **arrays)


def load(path: str | Path = MODEL_PATH) -> dict:
    z = np.load(path)
    model = {"badge": z["badge"]}
    for part in ("box", "corner"):
        model[part] = {}
        for kind in ("rank", "suit"):
            names = [str(n) for n in z[f"{part}_{kind}_names"]]
            vecs = z[f"{part}_{kind}_vecs"].astype(np.float32)
            model[part][kind] = list(zip(names, vecs, strict=True))
    if "chip_names" in z:
        model["chip"] = list(zip([str(n) for n in z["chip_names"]], z["chip_imgs"], strict=True))
    if "align_ref" in z:
        model["align"] = (z["align_ref"], z["align_mask"])
    msg = {k[4:]: z[k] for k in z.files if k.startswith("msg_")}
    if msg:
        model["msg"] = msg
    return model
