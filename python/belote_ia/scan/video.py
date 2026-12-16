"""Lire une vidéo d'écran de belote.com, ou des captures en direct de la fenêtre « Lien avec
Windows », et en tirer le fichier texte d'import de la partie."""

from __future__ import annotations

import time
from collections.abc import Iterator

import cv2
import numpy as np

from .lecteur import Reader
from .modele import load
from .texte import deal_to_text

W, H = 2340, 1080
#: Dans l'image de référence (2340x1080), le tapis turquoise va de x=116 à x=2331 et commence
#: en haut (y=0) : on s'en sert pour retrouver l'écran du téléphone dans une capture.
TABLE_X0, TABLE_X1 = 116, 2331


def video_frames(path: str, fps: float = 3.0) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(path)
    rate = cap.get(cv2.CAP_PROP_FPS) or 30
    n, nxt = 0, 0.0
    while cap.grab():
        if n >= nxt:
            ok, fr = cap.retrieve()
            if ok:
                yield fr if fr.shape[:2] == (H, W) else cv2.resize(fr, (W, H))
            nxt += rate / fps
        n += 1


def find_game(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """Zone (x, y, largeur, hauteur) de l'écran du jeu dans une capture plus grande (fenêtre
    « Lien avec Windows »), d'après le tapis turquoise. None si on ne le trouve pas."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    teal = ((h >= 80) & (h <= 100) & (s > 60) & (v > 80)).astype(np.uint8)
    cols, rows = teal.mean(axis=0), teal.mean(axis=1)
    if cols.max() < 0.1:
        return None
    # seuils relatifs : dans une grande capture, le jeu n'occupe qu'une partie de la hauteur
    xs, ys = np.nonzero(cols > 0.4 * cols.max())[0], np.nonzero(rows > 0.4 * rows.max())[0]
    if len(xs) < 50 or len(ys) < 50:
        return None
    scale = (xs.max() - xs.min()) / (TABLE_X1 - TABLE_X0)
    # Trop petit pour être la table (par exemple, sur l'écran de fin de donne, la table est
    # assombrie et seuls les anneaux turquoise des avatars restent) : pas de jeu trouvé.
    if W * scale < 600:
        return None
    x = round(float(xs.min() - TABLE_X0 * scale))
    y = round(float(ys.min()))
    return x, y, round(float(W * scale)), round(float(H * scale))


def crop_game(img: np.ndarray, zone: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = zone
    pad = cv2.copyMakeBorder(img, max(0, -y), max(0, y + h - img.shape[0]), max(0, -x),
                             max(0, x + w - img.shape[1]), cv2.BORDER_CONSTANT)
    x, y = max(0, x), max(0, y)
    return cv2.resize(pad[y:y + h, x:x + w], (W, H))


def read_frames(frames, model: dict | None = None, progress=None, log=None) -> list[dict]:
    reader = Reader(model or load(), log)
    for k, fr in enumerate(frames):
        reader.feed(fr)
        if progress and k % 30 == 0:
            progress(k)
    return reader.deals


def to_text(deals: list[dict], bot: str = "hybride_apprise", title: str = "") -> tuple[str, list[str]]:
    """Le fichier texte d'import, et les remarques (ce qui n'a pas pu être lu sûrement)."""
    out = [f"# {title}" if title else "# Partie lue automatiquement", f"bot: {bot}",
           "regles: belote.com  # les annonces ne comptent pas pour le contrat", ""]
    notes = []
    for k, d in enumerate(deals, 1):
        try:
            txt, n = deal_to_text(d, k)
        except Exception as e:  # noqa: BLE001 - une donne illisible ne doit pas tout bloquer
            notes.append(f"donne {k} : ignorée ({e})")
            continue
        out += [txt, ""]
        notes += [f"donne {k} : {x}" for x in n]
    return "\n".join(out), notes


def live_frames(zone: tuple[int, int, int, int] | None = None, fps: float = 3.0, stop=None,
                screen: int = 1, log=None, window: list[str] | None = None) -> Iterator[np.ndarray]:
    """Captures en direct, ramenées au jeu seul. Sans zone, l'écran du jeu est cherché dans toute
    la capture (le tapis turquoise).

    window : capturer seulement la fenêtre dont le titre contient un de ces morceaux (Windows,
    voir fenetre.py ; liste vide : la fenêtre de « Lien avec Windows »), même cachée derrière
    d'autres fenêtres. Sinon, capture de l'écran (module
    `mss`) : screen 1 = écran principal, 2 = le deuxième écran…"""
    if window is not None:
        from .fenetre import window_grabber

        yield from stabilized(window_grabber(window, stop, log), zone, fps, stop, log=log)
        return
    import mss

    with mss.mss() as sct:
        mon = sct.monitors[min(screen, len(sct.monitors) - 1)]

        def grab():
            return cv2.cvtColor(np.asarray(sct.grab(mon)), cv2.COLOR_BGRA2BGR)

        yield from stabilized(grab, zone, fps, stop, log=log)


def _close(a, b, tol: float) -> bool:
    """Deux zones presque pareilles (écart relatif à la largeur inférieur à tol)."""
    return max(abs(a[i] - b[i]) for i in range(4)) <= tol * max(a[2], b[2])


def stabilized(grab, zone=None, fps: float = 3.0, stop=None, sleep=True, log=None) -> Iterator[np.ndarray]:
    """Images du jeu seul à partir de captures (`grab()` renvoie une capture).

    Sans zone donnée, elle est cherchée sur les premières captures (médiane de 9 essais, plus sûr
    qu'un seul), puis **recherchée en continu** : si, pendant 5 secondes, toutes les recherches
    trouvent une autre zone (fenêtre déplacée ou agrandie, ou zone d'abord trouvée sur un autre
    écran de l'application que la table de jeu), on recadre."""
    fixed = zone is not None
    found: list = []
    recent: list = []
    while not (stop and stop()):
        t = time.time()
        img = grab()
        if img is None:
            return
        if not fixed:
            z = find_game(img)
            if zone is None:
                if z is not None:
                    found.append(z)
                if len(found) >= 9:
                    zone = tuple(int(np.median([f[i] for f in found])) for i in range(4))
                    if log:
                        log(f"jeu cadré : x={zone[0]} y={zone[1]}, {zone[2]}x{zone[3]} pixels")
            else:
                recent = [*recent, z][-int(5 * fps):]
                if (len(recent) == int(5 * fps) and all(r is not None for r in recent)
                        and all(_close(r, recent[0], 0.02) for r in recent)
                        and not _close(recent[0], zone, 0.03)):
                    zone = tuple(int(np.median([r[i] for r in recent])) for i in range(4))
                    recent = []
                    if log:
                        log(f"jeu recadré : x={zone[0]} y={zone[1]}, {zone[2]}x{zone[3]} pixels")
        if zone is not None:
            yield crop_game(img, zone)
        if sleep:
            time.sleep(max(0.0, 1 / fps - (time.time() - t)))


def recorded(frames: Iterator[np.ndarray], path, fps: float) -> Iterator[np.ndarray]:
    """Laisse passer les images en les enregistrant aussi dans une vidéo (aux 3/4 de la taille :
    assez pour être relue par `python -m belote_ia.scan video.mp4`). Sert à comprendre après coup
    une lecture ratée, et à la refaire avec une version améliorée du lecteur."""
    size = (W * 3 // 4, H * 3 // 4)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    try:
        for fr in frames:
            out.write(cv2.resize(fr, size, interpolation=cv2.INTER_AREA))
            yield fr
    finally:
        out.release()

