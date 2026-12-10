"""Lance l'interface web :  python -m belote_ia.web  [--port 8000]

Puis ouvrir http://localhost:8000 dans le navigateur. Les amis connectés au même réseau
(Wi-Fi) peuvent rejoindre avec l'adresse « réseau local » affichée au démarrage.
"""

from __future__ import annotations

import argparse
import socket

import uvicorn

from ..records import DEFAULT_PATH
from .server import create_app


def local_ip() -> str:
    """L'adresse de ce PC sur le réseau local (pour les amis sur le même Wi-Fi)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Interface web de belota-ia")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = accessible depuis le réseau local")
    parser.add_argument("--db", default=str(DEFAULT_PATH), help="fichier où enregistrer les parties")
    parser.add_argument("--no-record", action="store_true", help="ne pas enregistrer les parties")
    args = parser.parse_args()
    db = None if args.no_record else args.db
    print()
    print("  Belota : interface web")
    print(f"  Sur ce PC         : http://localhost:{args.port}")
    print(f"  Réseau local      : http://{local_ip()}:{args.port}")
    print(f"  Parties enregistrées dans : {db}" if db else "  Parties non enregistrées")
    print("  Arrêter           : Ctrl+C")
    print()
    uvicorn.run(create_app(db), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
