"""Capturer une seule fenêtre de Windows (« Lien avec Windows »), même cachée derrière d'autres.

Une capture d'écran prend ce qui est affiché : si une autre fenêtre passe par-dessus le jeu (VS
Code, le navigateur…), c'est elle qui est lue et filmée. Ici, on demande à Windows de dessiner la
fenêtre elle-même dans une image à part (fonction `PrintWindow` de Windows, avec l'option
« contenu complet », qui marche aussi pour les fenêtres dessinées par la carte graphique) : la
fenêtre peut être derrière d'autres, mais pas réduite dans la barre des tâches (Windows ne la
dessine plus du tout).

Uniquement sous Windows ; aucun module à installer (ctypes fait partie de Python).
"""

from __future__ import annotations

import functools
import sys
import time

import numpy as np

#: Morceaux de titre essayés par défaut (français, anglais, et la fenêtre d'une appli du téléphone
#: ouverte à part, qui porte le nom de l'appli).
TITLES = ["Lien avec Windows", "Phone Link", "Belote"]

PW_CLIENTONLY, PW_RENDERFULLCONTENT = 1, 2


@functools.cache
def _api():
    import ctypes
    from ctypes import wintypes

    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    try:  # tailles en vrais pixels, même avec un zoom d'affichage Windows (125 %, 150 %…)
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001 - anciennes versions de Windows
        user32.SetProcessDPIAware()
    H = wintypes.HANDLE
    for f, res, args in [
        (user32.GetDC, H, [wintypes.HWND]), (user32.ReleaseDC, ctypes.c_int, [wintypes.HWND, H]),
        (gdi32.CreateCompatibleDC, H, [H]), (gdi32.CreateCompatibleBitmap, H, [H, ctypes.c_int, ctypes.c_int]),
        (gdi32.SelectObject, H, [H, H]), (gdi32.DeleteObject, wintypes.BOOL, [H]), (gdi32.DeleteDC, wintypes.BOOL, [H]),
        (user32.PrintWindow, wintypes.BOOL, [wintypes.HWND, H, wintypes.UINT]),
        (gdi32.GetDIBits, ctypes.c_int, [H, H, wintypes.UINT, wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p,
                                         wintypes.UINT]),
    ]:
        f.restype, f.argtypes = res, args
    return ctypes, wintypes, user32, gdi32


def windows(names: list[str]) -> list[tuple[int, str]]:
    """Fenêtres visibles dont le titre contient un des morceaux donnés : [(identifiant, titre)]."""
    ctypes, wintypes, user32, _ = _api()
    found: list[tuple[int, str]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if any(x.lower() in buf.value.lower() for x in names):
                    found.append((hwnd, buf.value))
        return True

    user32.EnumWindows(each, 0)
    return found


def capture(hwnd: int) -> np.ndarray | None:
    """Image (BGR) de l'intérieur de la fenêtre, même cachée ; None si elle est réduite ou fermée."""
    ctypes, wintypes, user32, gdi32 = _api()
    if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return None
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w < 50 or h < 50:
        return None
    wdc = user32.GetDC(hwnd)
    mdc = gdi32.CreateCompatibleDC(wdc)
    bmp = gdi32.CreateCompatibleBitmap(wdc, w, h)
    old = gdi32.SelectObject(mdc, bmp)
    try:
        user32.PrintWindow(hwnd, mdc, PW_CLIENTONLY | PW_RENDERFULLCONTENT)

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [  # noqa: RUF012
                        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
                        ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
                        ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
                        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]

        bmi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)  # -h : de haut en bas
        buf = np.empty((h, w, 4), np.uint8)
        gdi32.GetDIBits(mdc, bmp, 0, h, buf.ctypes.data, ctypes.byref(bmi), 0)
    finally:
        gdi32.SelectObject(mdc, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mdc)
        user32.ReleaseDC(hwnd, wdc)
    return np.ascontiguousarray(buf[..., :3])


def window_grabber(names: list[str] | None = None, stop=None, log=None):
    """Renvoie grab() pour `video.stabilized` : la capture de la fenêtre du jeu. La fenêtre est
    choisie parmi celles dont le titre convient : la première où l'on voit le tapis de jeu (un
    terminal dont le titre contient « belote » ne convient donc pas). Tant qu'elle n'est pas
    trouvée, ou qu'elle est réduite, grab() attend (et le dit une fois)."""
    from .video import find_game

    if sys.platform != "win32":
        raise RuntimeError("capture d'une fenêtre : seulement sous Windows (sinon --ecran-entier)")
    names = names or TITLES
    say = log or (lambda m: None)
    state = {"hwnd": None, "said": set(), "black": 0}

    def once(key, msg):
        if key not in state["said"]:
            state["said"].add(key)
            say(msg)

    def find():
        for hwnd, title in windows(names):
            img = capture(hwnd)
            if img is not None and find_game(img) is not None:
                say(f"fenêtre lue : « {title} » (elle peut être derrière d'autres fenêtres, pas réduite)")
                state["said"].clear()
                return hwnd
        return None

    def grab():
        while not (stop and stop()):
            if state["hwnd"] is None:
                state["hwnd"] = find()
                if state["hwnd"] is None:
                    once("absente", "fenêtre du jeu introuvable (titre contenant : " + ", ".join(names)
                         + ") : ouvrez l'écran du téléphone dans « Lien avec Windows », partie lancée"
                         " (ou --fenetre \"morceau du titre\")")
                    time.sleep(1)
                    continue
            img = capture(state["hwnd"])
            if img is None:
                once("reduite", "fenêtre réduite ou fermée : la remettre à l'écran (elle peut rester"
                     " derrière d'autres fenêtres)")
                if not windows(names):
                    state["hwnd"] = None
                time.sleep(0.5)
                continue
            # Image toute noire de suite : Windows refuse de dessiner cette fenêtre à part.
            state["black"] = state["black"] + 1 if img.max() < 16 else 0
            if state["black"] == 10:
                say("la capture de la fenêtre reste noire : relancer avec --ecran-entier (capture"
                    " de l'écran, fenêtre du jeu visible)")
            return img
        return None

    return grab
