"""python -m belote_ia.scan video.mp4 [--importer]   ou   python -m belote_ia.scan --direct"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

from .video import live_frames, read_frames, to_text, video_frames


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lire une partie de belote.com (vidéo ou écran en direct).")
    ap.add_argument("video", nargs="?", help="vidéo d'écran (mp4…)")
    ap.add_argument("--direct", action="store_true",
                    help="lire l'écran en direct (fenêtre « Lien avec Windows » visible) ; Ctrl+C pour finir")
    ap.add_argument("--zone", default=None, help="zone du jeu à l'écran « x,y,largeur,hauteur » (sinon cherchée seule)")
    ap.add_argument("-o", "--sortie", default=None, help="fichier texte à écrire")
    ap.add_argument("--importer", action="store_true", help="importer la partie tout de suite")
    ap.add_argument("--bot", default="hybride_apprise")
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
        print("Lecture de l'écran… (Ctrl+C à la fin de la partie)")
        deals = read_frames(live_frames(zone, stop=lambda: stop["v"]),
                            progress=lambda k: print(f"\r{k // 3} s", end="", flush=True))
        print()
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
