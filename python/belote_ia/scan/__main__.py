"""python -m belote_ia.scan video.mp4 [--importer]   ou   python -m belote_ia.scan --direct"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

from .video import live_frames, read_frames, recorded, to_text, video_frames


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lire une partie de belote.com (vidéo ou écran en direct).")
    ap.add_argument("video", nargs="?", help="vidéo d'écran (mp4…)")
    ap.add_argument("--direct", action="store_true",
                    help="lire en direct la fenêtre « Lien avec Windows » ; Ctrl+C pour finir")
    ap.add_argument("--zone", default=None, help="zone du jeu à l'écran « x,y,largeur,hauteur » (sinon cherchée seule)")
    ap.add_argument("-o", "--sortie", default=None, help="fichier texte à écrire")
    ap.add_argument("--importer", action="store_true", help="importer la partie tout de suite")
    ap.add_argument("--bot", default="hybride_apprise")
    ap.add_argument("--fenetre", action="append", default=None,
                    help="direct (Windows) : morceau du titre de la fenêtre à lire (par défaut « Lien avec Windows »,"
                         " « Phone Link », « Belote ») ; seule cette fenêtre est lue et filmée, même derrière d'autres")
    ap.add_argument("--ecran-entier", action="store_true",
                    help="direct : lire l'écran (ce qui est affiché) au lieu de la fenêtre seule")
    ap.add_argument("--ecran", type=int, default=1, help="avec --ecran-entier : écran à lire (1 = principal, 2 = deuxième…)")
    ap.add_argument("--ips", type=float, default=3.0, help="direct : images lues par seconde")
    ap.add_argument("--sans-video", action="store_true",
                    help="direct : ne pas garder la vidéo de ce qui a été lu (parties/lue-….mp4)")
    args = ap.parse_args(argv)
    if not args.video and not args.direct:
        ap.error("donner une vidéo, ou --direct")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.sortie or f"parties/lue-{stamp}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.direct:
        zone = tuple(int(x) for x in args.zone.split(",")) if args.zone else None
        stop = {"v": False}
        signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("v", True))
        print("Recherche du jeu à l'écran… (Ctrl+C à la fin de la partie)")
        t0 = time.time()
        def log(m):
            print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

        window = None
        if not args.ecran_entier and sys.platform == "win32":
            window = args.fenetre or []  # [] : la fenêtre de « Lien avec Windows », cherchée seule
        frames = live_frames(zone, args.ips, stop=lambda: stop["v"], screen=args.ecran, log=log, window=window)
        video = out.with_suffix(".mp4")
        if not args.sans_video:
            frames = recorded(frames, video, args.ips)
        count = {"n": 0, "t": None}

        def counted(it):
            for fr in it:
                if count["t"] is None:
                    count["t"] = time.time()
                    print(f"Jeu trouvé (après {count['t'] - t0:.0f} s) : lecture en cours.", flush=True)
                count["n"] += 1
                yield fr

        deals = read_frames(counted(frames), log=log)
        if count["t"] is None:
            if window is not None:
                print("Le jeu n'a jamais été trouvé dans la fenêtre : écran du téléphone ouvert dans « Lien avec"
                      " Windows », partie lancée, fenêtre pas réduite ? (sinon essayer --ecran-entier)")
            else:
                print("Le jeu n'a jamais été trouvé à l'écran : fenêtre « Lien avec Windows » visible et en grand,"
                      " sur l'écran principal (ou --ecran 2) ?")
        else:
            secs = max(1e-9, time.time() - count["t"])
            print(f"{count['n']} images en {secs:.0f} s ({count['n'] / secs:.1f} par seconde ;"
                  f" il en faut au moins 2,5)")
            if not args.sans_video:
                print(f"Vidéo de ce qui a été lu : {video} (relire : python -m belote_ia.scan {video})")
        title = f"Partie lue en direct le {time.strftime('%d/%m/%Y %H:%M')}"
    else:
        deals = read_frames(video_frames(args.video),
                            progress=lambda k: print(f"\r{k // 3} s de vidéo lues", end="", flush=True))
        print()
        title = f"Partie lue dans {Path(args.video).name}"
    text, notes = to_text(deals, args.bot, title)
    out.write_text(text, encoding="utf-8")
    print(f"{len(deals)} donne(s) lue(s) → {out}")
    for n in notes:
        print(" -", n)
    if not deals:
        print("Aucun pli vu dans le cadre « Dernier pli » : la partie a-t-elle commencé ? (écran de"
              " chargement de belote.com, menu… ; la vidéo montre ce qui a été vu)")
        return 1
    if args.importer:
        from ..import_partie import ImportError_, import_file

        try:
            import_file(out)
        except ImportError_ as e:
            print(f"Import impossible : {e}\nCorrigez le fichier {out}, puis : python -m belote_ia.import_partie {out}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
