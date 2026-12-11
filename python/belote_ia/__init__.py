"""belote_ia : bot de belote classique avec annonces.

Le moteur de règles est écrit en Rust (dossier engine/) et compilé dans le module
`belote_ia._moteur`. Ce paquet le ré-exporte et ajoute le code Python (bots, tables de jeu).

Conventions :
- une carte est un entier de 0 à 31 (card_name(id) → "V♥") ;
- une couleur est un entier : 0 pique, 1 cœur, 2 carreau, 3 trèfle ;
- une action est un entier de 0 à 39 :
  0–31 jouer la carte, 32 passer, 33 prendre, 34–37 prendre à la couleur 0–3,
  38 annoncer, 39 ne pas annoncer.
"""

from ._moteur import (
    FEATURE_SIZE,
    action_from_canonical,
    canonical_action,
    DECLARE_NO,
    DECLARE_YES,
    NUM_ACTIONS,
    PASS,
    TAKE,
    TAKE_SUIT_BASE,
    Deal,
    Match,
    Rules,
    action_name,
    card_name,
    card_points,
    parse_card,
    pimc_scores,
    suit_name,
    suit_symbol,
)
from .agents import BOTS, Agent, RandomAgent, make_bot
from .heuristic import PROFILES, HeuristicAgent, Profile
from .table import play_deal, play_match


def pimc_scores_available() -> bool:
    """Vrai si le moteur compilé contient le bot PIMC (recompiler avec maturin sinon)."""
    return callable(pimc_scores)

__all__ = [
    "FEATURE_SIZE",
    "action_from_canonical",
    "canonical_action",
    "BOTS",
    "HeuristicAgent",
    "PROFILES",
    "Profile",
    "make_bot",
    "Agent",
    "DECLARE_NO",
    "DECLARE_YES",
    "Deal",
    "Match",
    "NUM_ACTIONS",
    "PASS",
    "RandomAgent",
    "Rules",
    "TAKE",
    "TAKE_SUIT_BASE",
    "action_name",
    "card_name",
    "card_points",
    "parse_card",
    "pimc_scores",
    "pimc_scores_available",
    "play_deal",
    "play_match",
    "suit_name",
    "suit_symbol",
]
