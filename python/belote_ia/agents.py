"""L'interface commune à tous les joueurs (humains, bots, IA).

Un agent reçoit une observation (un dictionnaire : ce que voit son joueur) et renvoie
le numéro d'une action autorisée, prise dans obs["legal_actions"].

Tous les bots du projet hériteront de la classe Agent. Comme ils ne reçoivent que
l'observation, ils ne peuvent pas voir les cartes des autres joueurs.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Callable


class Agent(ABC):
    """Un joueur de belote."""

    #: Nom affiché (interface, statistiques).
    name: str = "agent"

    @abstractmethod
    def choose(self, obs: dict) -> int:
        """Choisit une action parmi obs["legal_actions"]."""

    def on_deal_end(self, deal_outcome: dict) -> None:
        """Appelé à la fin de chaque donne (utile plus tard pour apprendre). Ne fait rien par défaut."""


class RandomAgent(Agent):
    """Joue une action autorisée au hasard. Sert de point de comparaison."""

    name = "aléatoire"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def choose(self, obs: dict) -> int:
        return self.rng.choice(obs["legal_actions"])


# ---------------------------------------------------------------------------
# Catalogue des bots disponibles (utilisé par l'interface web et les évaluations).
# Clé = identifiant technique ; valeur = (nom affiché, fonction qui crée le bot à partir d'une graine).


def _catalog() -> dict[str, tuple[str, Callable[[int | None], Agent]]]:
    from .heuristic import PROFILES, HeuristicAgent

    bots: dict[str, tuple[str, Callable[[int | None], Agent]]] = {
        "aleatoire": ("Aléatoire", lambda seed: RandomAgent(seed)),
    }
    for key, profile in PROFILES.items():
        bots[key] = (profile.name, lambda seed, p=profile: HeuristicAgent(p, seed))

    from .pimc import PimcAgent

    bots["pimc"] = ("PIMC", lambda seed: PimcAgent(seed))

    # Réseau de neurones entraîné (si PyTorch est installé et qu'un réseau existe).
    from .neural import models_dir, torch_available

    # PIMC guidé par le réseau de croyance (calculé par le moteur Rust : PyTorch n'est pas utile).
    belief = models_dir() / "croyance" / "croyance.bin"
    if belief.exists():
        bots["pimc_croyance"] = ("PIMC + croyance",
                                 lambda seed: PimcAgent(seed, belief=str(belief), name="PIMC + croyance"))

    if torch_available():
        from .neural import model_label, version_label, versions_dir

        def neural(path, label):
            # PyTorch n'est chargé qu'au moment où on crée réellement un bot réseau.
            def make(seed):
                from .neural.agent import NeuralAgent

                return NeuralAgent(path, seed, name=label)

            return make

        # Tous les réseaux du dossier models/ (reseau.pt, reseau_rl.pt, et ceux nommés dans l'interface).
        if models_dir().exists():
            for path in sorted(models_dir().glob("*.pt")):
                key = path.stem if path.stem in ("reseau", "reseau_rl") else "net_" + path.stem
                label = model_label(path.stem)
                bots[key] = (label, neural(path, label))
        # Bot hybride (phase 6.3) : le meilleur réseau (renforcement, sinon imitation) + recherche.
        best = next((models_dir() / f"{n}.pt" for n in ("reseau_rl", "reseau") if (models_dir() / f"{n}.pt").exists()), None)
        if best is not None:
            def hybrid(pt, label, belief_bin=None, bidding="reseau", margin=0.0, bid_net=None, endgame=5,
                       model_humans="", worlds=32, refine_gap=0.0, human_ties=False, variant="projet"):
                def make(seed):
                    from .hybrid import HybridAgent
                    from .neural.export import ensure_bin
                    from .variantes import make_rules

                    return HybridAgent(ensure_bin(pt), seed, worlds=worlds, belief=belief_bin, name=label, bidding=bidding,
                                       bid_margin=margin, bid_net=bid_net, endgame=endgame,
                                       model_humans=model_humans, refine_gap=refine_gap, human_ties=human_ties,
                                       rules=make_rules(variant))

                return make

            # (les identifiants ne changent pas de sens, pour que l'historique des duels reste juste)
            bots["hybride"] = ("Hybride (prise réseau)", hybrid(best, "Hybride (prise réseau)"))
            # Même jeu de la carte, mais prise et annonces par le bot à règles (comme le PIMC) :
            # pour comparer seulement le jeu de la carte.
            bots["hybride_regles"] = ("Hybride (prise Règles)", hybrid(best, "Hybride (prise Règles)", bidding="regles"))
            # Prise décidée par la recherche (chaque enchère essayée dans des donnes imaginées),
            # avec une marge de prudence de 10 points en faveur de « passer ».
            bots["hybride_recherche"] = ("Hybride (prise recherche)",
                                         hybrid(best, "Hybride (prise recherche)", bidding="recherche", margin=10.0))
            if belief.exists():
                bots["hybride_croyance"] = ("Hybride + croyance", hybrid(best, "Hybride + croyance", str(belief)))
                # Le meilleur réglage mesuré (prise par les règles) avec la croyance en plus.
                bots["hybride_regles_croyance"] = ("Hybride (prise Règles) + croyance",
                                                   hybrid(best, "Hybride (prise Règles) + croyance", str(belief),
                                                          bidding="regles"))
            # Prise apprise sur les résultats réels des donnes (neural/bidnet.py), si elle existe.
            prise = models_dir() / "prise" / "prise.bin"
            if prise.exists():
                bots["hybride_apprise"] = ("Hybride (prise apprise)",
                                           hybrid(best, "Hybride (prise apprise)", bidding="apprise", bid_net=str(prise)))
                # Même bot, fin de donne calculée dès 6 cartes (plus juste, environ 3 fois plus lent).
                bots["hybride_apprise_fin6"] = ("Hybride (prise apprise, fin 6)",
                                                hybrid(best, "Hybride (prise apprise, fin 6)", bidding="apprise",
                                                       bid_net=str(prise), endgame=6))
                # Plus de mondes imaginés (plus juste, plus lent), et fin calculée dès 6 cartes.
                for w in (64, 128):
                    bots[f"hybride_apprise_m{w}"] = (f"Hybride (prise apprise, {w} mondes)",
                                                     hybrid(best, f"Hybride (prise apprise, {w} mondes)", bidding="apprise",
                                                            bid_net=str(prise), worlds=w))
                bots["hybride_apprise_m64_fin6"] = ("Hybride (prise apprise, 64 mondes, fin 6)",
                                                    hybrid(best, "Hybride (prise apprise, 64 mondes, fin 6)",
                                                           bidding="apprise", bid_net=str(prise), worlds=64, endgame=6))
                # Précision adaptative (audit du 14/12) : 192 donnes de plus quand les deux meilleures
                # cartes sont à moins de 4 points ; égalités départagées comme un humain.
                bots["hybride_apprise_m64_precis"] = ("Hybride (prise apprise, 64 mondes, précis)",
                                                      hybrid(best, "Hybride (prise apprise, 64 mondes, précis)",
                                                             bidding="apprise", bid_net=str(prise), worlds=64,
                                                             refine_gap=4.0, human_ties=True))
                # Modélisation du partenaire au jeu de la carte : dans les donnes imaginées, la carte du
                # partenaire est jouée par le bot à règles (comme un humain) et non par le réseau.
                bots["hybride_apprise_modele"] = ("Hybride (prise apprise, modèle du partenaire)",
                                                  hybrid(best, "Hybride (prise apprise, modèle du partenaire)",
                                                         bidding="apprise", bid_net=str(prise),
                                                         model_humans="partenaire"))
                if belief.exists():
                    bots["hybride_apprise_croyance"] = (
                        "Hybride (prise apprise) + croyance",
                        hybrid(best, "Hybride (prise apprise) + croyance", str(belief), bidding="apprise",
                               bid_net=str(prise)))
            # Prise apprise avec les règles de belote.com (neural/bidnet.py --regles belote.com) : bot
            # utilisé pour les parties de belote.com (import, vérifications), avec ces règles.
            prise_bc = models_dir() / "prise" / "prise_belotecom.bin"
            if prise_bc.exists():
                bots["hybride_apprise_belotecom"] = ("Hybride (prise apprise, règles belote.com)",
                                                     hybrid(best, "Hybride (prise apprise, règles belote.com)",
                                                            bidding="apprise", bid_net=str(prise_bc),
                                                            variant="belote.com"))
            # Prise apprise sur des donnes jouées par le bot hybride (neural/bidnet.py --jeu hybride).
            prise_h = models_dir() / "prise" / "prise_hybride.bin"
            if prise_h.exists():
                bots["hybride_apprise_hyb"] = ("Hybride (prise apprise sur hybride)",
                                               hybrid(best, "Hybride (prise apprise sur hybride)", bidding="apprise",
                                                      bid_net=str(prise_h)))
            # Prise apprise avec un faux humain pour partenaire (modélisation du partenaire, --partenaire humain).
            # Utilisée automatiquement à une table quand le partenaire du bot est un humain.
            prise_hum = models_dir() / "prise" / "prise_humain.bin"
            if prise_hum.exists():
                bots["hybride_apprise_humain"] = ("Hybride (prise apprise, partenaire humain)",
                                                  hybrid(best, "Hybride (prise apprise, partenaire humain)",
                                                         bidding="apprise", bid_net=str(prise_hum)))
                if belief.exists():
                    bots["hybride_apprise_croyance_humain"] = (
                        "Hybride (prise apprise) + croyance, partenaire humain",
                        hybrid(best, "Hybride (prise apprise) + croyance, partenaire humain", str(belief),
                               bidding="apprise", bid_net=str(prise_hum)))
            # Prise apprise par un bot seul avec trois faux humains (--partenaire tous). Pas utilisée
            # automatiquement : elle s'adapte aux faux humains, plus faibles que de vrais joueurs, et
            # prend alors encore plus (mesuré le 14/12, GUIDE 6.9).
            prise_hums = models_dir() / "prise" / "prise_humains.bin"
            if prise_hums.exists():
                bots["hybride_apprise_humains"] = ("Hybride (prise apprise face aux humains)",
                                                   hybrid(best, "Hybride (prise apprise face aux humains)",
                                                          bidding="apprise", bid_net=str(prise_hums)))
        # Anciennes versions datées (identifiant « v_… »), pour les comparer dans l'arène.
        if versions_dir().exists():
            for path in sorted(versions_dir().glob("*.pt")):
                label = version_label(path.stem)
                bots["v_" + path.stem] = (label, neural(path, label))
    # Bots d'un autre programme (belote-cli, `pip install belote-cli`), pour se mesurer à l'extérieur.
    from . import external

    if external.available():
        for level, label in (("medium", "belote-cli (moyen)"), ("hard", "belote-cli (difficile)")):
            bots[f"externe_{level}"] = (label, lambda s, level=level: external.BeloteCliAgent(s, level))
    return bots


BOTS = _catalog()


def refresh_bots() -> None:
    """Relit le catalogue (par exemple après l'entraînement d'un nouveau réseau)."""
    new = _catalog()
    BOTS.clear()
    BOTS.update(new)


#: À une table, bot à utiliser à la place quand le partenaire est un humain (s'il existe).
PARTNER_HUMAN_VARIANT = {"hybride_apprise": "hybride_apprise_humain",
                         "hybride_apprise_croyance": "hybride_apprise_croyance_humain"}


#: Face à des humains (parties, conseiller), les bots hybrides imaginent au moins ce nombre de
#: donnes par décision : mesuré +3 points par donne pour 64 au lieu de 32 (128 ne fait guère
#: mieux), et une demi-seconde de plus par décision ne se voit pas contre un humain. L'arène et
#: les duels gardent les réglages du catalogue, pour que l'historique reste comparable.
HUMAN_TABLE_WORLDS = 64


#: Écart de notes (points espérés) sous lequel le bot joue la carte la plus naturelle (for_humans).
HUMAN_TIE_GAP = 1.0
#: Donnes imaginées en fin de donne (4 cartes ou moins) pour les tables avec humains (for_humans).
HUMAN_ENDGAME_WORLDS = 512


def for_humans(agent: Agent) -> Agent:
    """Règle un bot pour jouer avec ou contre des humains (plus de donnes imaginées)."""
    if hasattr(agent, "worlds") and agent.worlds < HUMAN_TABLE_WORLDS:
        agent.worlds = HUMAN_TABLE_WORLDS
    if hasattr(agent, "human_ties"):
        # Quand la suite est jouée d'avance, toutes les cartes se valent : on joue comme un humain
        # (ne pas lâcher un as ou un 10 pour rien), ce qui ne change rien au résultat.
        agent.human_ties = True
        # Et quand deux cartes ne diffèrent que d'un point au plus (moins que l'incertitude des
        # notes), même chose : la plus naturelle. Évite les choix qui paraissent étranges.
        agent.tie_gap = HUMAN_TIE_GAP
        # En fin de donne (4 cartes ou moins), beaucoup plus de donnes imaginées : moins de hasard
        # dans les notes, pour un coût minime (voir HybridAgent.endgame_worlds).
        agent.endgame_worlds = HUMAN_ENDGAME_WORLDS
    return agent


def table_bot(kind: str, seed: int | None, partner_is_human: bool, humans_at_table: bool = False) -> Agent:
    """Crée le bot d'une place à une table : avec un partenaire humain, la variante qui a appris
    à prendre avec des partenaires humains est utilisée si elle existe (modélisation du partenaire).
    S'il y a un humain à la table, le bot est réglé pour les humains (voir `for_humans`)."""
    if partner_is_human and PARTNER_HUMAN_VARIANT.get(kind) in BOTS:
        agent = make_bot(PARTNER_HUMAN_VARIANT[kind], seed)
        agent.name = BOTS[kind][0]  # même nom affiché : c'est le même bot, adapté à son partenaire
    else:
        agent = make_bot(kind, seed)
    return for_humans(agent) if humans_at_table or partner_is_human else agent


def make_bot(kind: str, seed: int | None = None) -> Agent:
    """Crée un bot du catalogue à partir de son identifiant."""
    if kind not in BOTS:
        raise ValueError(f"bot inconnu : {kind}")
    return BOTS[kind][1](seed)
