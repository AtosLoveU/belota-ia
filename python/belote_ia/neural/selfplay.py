"""Apprentissage par renforcement : point d'entrée (le code est dans ppo.py).

    python -m belote_ia.neural.selfplay --iterations 200

Ce fichier reste volontairement léger (il ne charge pas PyTorch tout de suite) : sous Windows,
chaque processus de calcul relit le module lancé ; sans cette précaution, les 15 processus
qui jouent les donnes chargeraient chacun PyTorch pour rien (~500 Mo chacun).
"""

from __future__ import annotations


def __getattr__(name: str):
    # « from belote_ia.neural.selfplay import train » continue de fonctionner.
    from . import ppo

    return getattr(ppo, name)


def main() -> None:
    from .ppo import main as run

    run()


if __name__ == "__main__":
    main()
