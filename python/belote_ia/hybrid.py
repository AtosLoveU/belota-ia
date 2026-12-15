"""Le bot hybride (phase 6.3) : le réseau de neurones + une recherche dans des mondes imaginés.

- Prise et annonces : le réseau décide seul (comme le bot « Réseau »).
- Jeu de la carte : pour chaque carte jouable, le moteur Rust imagine des répartitions des
  cartes cachées (avec le réseau de croyance s'il existe), y joue la carte, puis laisse le
  réseau finir la donne pour les quatre joueurs, chacun ne voyant que sa main. La carte dont
  le résultat moyen est le meilleur est jouée (voir engine/src/hybrid.rs).

Aucun de ces bots n'a besoin de PyTorch : le réseau est calculé par le moteur (fichier .bin).
"""

from __future__ import annotations

import random
from pathlib import Path

from ._moteur import (
    DECLARE_YES,
    FEATURE_SIZE,
    PASS,
    Rules,
    RustNet,
    canonical_action,
    heuristic_card_scores,
    hybrid_bid_scores,
    hybrid_scores,
)
from .agents import Agent
from .pimc import default_threads


def net_input(obs: dict, size: int):
    """L'entrée d'un réseau qui attend `size` nombres : les 484 de base (`features`), suivis des
    46 entrées dérivées (`derived`) pour un réseau entraîné avec (530 entrées, GUIDE 6.15)."""
    f = obs["features"]
    if size == FEATURE_SIZE:
        return f
    d = obs["derived"]
    return f + d if isinstance(f, bytes) else list(f) + list(d)


class RustNetAgent(Agent):
    """Le réseau de neurones calculé par le moteur Rust : joue l'action la plus probable."""

    def __init__(self, net: str | Path, name: str = "Réseau") -> None:
        self.net = RustNet(str(net))
        self.name = name

    def logits(self, obs: dict) -> list[float]:
        return self.net.forward(net_input(obs, self.net.input_size))[0]

    def choose(self, obs: dict) -> int:
        legal = obs["legal_actions"]
        if len(legal) == 1:
            return legal[0]
        z = self.logits(obs)
        perm = obs["suit_perm"]
        return max(legal, key=lambda a: z[canonical_action(a, perm)])


class HybridAgent(Agent):
    def __init__(
        self,
        net: str | Path,
        seed: int | None = None,
        worlds: int = 32,
        threads: int | None = None,
        belief: str | Path | None = None,
        rules: Rules | None = None,
        name: str = "Hybride",
        bidding: str = "reseau",
        bid_margin: float = 0.0,
        endgame: int = 5,
        bid_net: str | Path | None = None,
        model_humans: str = "",
        refine_gap: float = 0.0,
        refine_worlds: int = 192,
        human_ties: bool = False,
    ) -> None:
        """bidding : qui décide la prise : « reseau » (le réseau seul), « regles » (le bot à
        règles, comme le PIMC : utile pour comparer seulement le jeu de la carte) ou
        « recherche » (chaque enchère est essayée dans des donnes imaginées, dont le réseau
        joue toute la suite). Les annonces sont toujours décidées par le réseau.
        bid_margin : avec « recherche » ou « apprise », points d'avance exigés pour prendre plutôt que passer
        (prudence : un réseau faible défend mal dans les donnes imaginées, ce qui rend la prise
        trop flatteuse).
        endgame : fin de donne calculée. Quand il reste `endgame` cartes (ou moins) au joueur qui
        doit jouer, la suite des donnes imaginées est calculée exactement par le solveur au lieu
        d'être jouée par le réseau. 0 = jamais.
        bid_net : avec bidding="apprise", le réseau de prise (neural/bidnet.py) : l'enchère choisie
        est celle dont la valeur prédite est la plus haute (annonces : bot à règles).
        model_humans : modélisation des humains dans les donnes imaginées. « partenaire » : la carte
        de mon partenaire y est jouée par le bot à règles (comme un humain), « autres » : celle des
        trois autres joueurs ; « » : tout le monde est joué par le réseau. 5 par défaut : mesuré +6 points par donne,
        sans ralentir (le solveur est très rapide sur si peu de cartes).
        refine_gap : précision adaptative. Si les deux meilleures cartes ont des notes à moins de
        `refine_gap` points, on imagine `refine_worlds` donnes de plus et on refait la moyenne
        (0 = jamais). Les notes à 64 donnes ont une incertitude d'une dizaine de points : sans cela,
        les choix serrés se font en partie au hasard (audit du 14/12, GUIDE 6.10).
        human_ties : à égalité parfaite (la suite est jouée d'avance), départager comme un humain
        (bot à règles : garder ses as et ses 10, jouer petit) plutôt que par le réseau."""
        self.rng = random.Random(seed)
        self.refine_gap, self.refine_worlds, self.human_ties = refine_gap, refine_worlds, human_ties
        #: Donnes imaginées quand il me reste 4 cartes ou moins (0 : comme d'habitude). En fin de
        #: donne, chaque donne imaginée coûte très peu (la fin est calculée exactement), et 32 ou 64
        #: donnes laissent beaucoup de hasard : sur la partie du 15/12 (17 h 52, pli 7), le même coup
        #: était noté 9♠ +34 / A♠ +46 ou 9♠ +30 / A♠ +55 selon le tirage, et 9♠ +47 / A♠ +32 avec
        #: 4 096 donnes. 512 suffisent (environ 0,3 s par coup à 4 cartes).
        self.endgame_worlds = 0
        #: Écart de notes sous lequel deux cartes sont « à égalité » (départagées comme ci-dessus).
        #: Presque 0 par défaut ; 1 point pour les tables avec humains (`for_humans`) : un écart si
        #: petit est du hasard (64 donnes imaginées), autant jouer la carte la plus naturelle.
        self.tie_gap = 1e-9
        #: Notes de la dernière décision ({action: écart de points espéré pour son équipe}), ou None :
        #: le Conseiller les affiche (« prendre +4, passer −10 »).
        self.last_values: dict[int, float] | None = None
        self.net_path = str(net)
        self.policy = RustNetAgent(net)
        self.bidding = bidding
        self.bid_margin = bid_margin
        self.endgame = endgame
        self.model_humans = model_humans
        self.bid_net = RustNet(str(bid_net)) if bidding == "apprise" else None
        if bidding in ("regles", "apprise"):
            from .heuristic import HeuristicAgent

            self.bidder: Agent = HeuristicAgent("regles", self.rng.getrandbits(32))
        else:
            self.bidder = self.policy
        self.worlds = worlds
        self.threads = threads if threads is not None else default_threads()
        self.belief = str(belief) if belief else None
        self.rules = rules
        self.name = name

    def choose(self, obs: dict) -> int:
        legal = obs["legal_actions"]
        self.last_values = None
        if len(legal) == 1:
            return legal[0]
        if obs["phase"] != "jeu" or DECLARE_YES in legal:
            if self.bidding == "recherche" and obs["phase"] != "jeu":
                return self.search_bid(obs)
            if self.bid_net is not None and obs["phase"] != "jeu":
                q = self.bid_net.forward(net_input(obs, self.bid_net.input_size))[0]
                perm = obs["suit_perm"]
                # Le réseau de prise prédit l'écart de points de la donne ÷ 100.
                self.last_values = {a: 100.0 * q[canonical_action(a, perm)] for a in legal}
                # Prudence (bid_margin, en points) : une prise doit battre « passe » d'au moins autant.
                return max(legal, key=lambda a: self.last_values[a] - (self.bid_margin if a != PASS else 0.0))
            return self.bidder.choose(obs)
        scores = dict(self.score_cards(obs))
        if self.refine_gap > 0 and len(scores) > 1:
            top = sorted(scores.values(), reverse=True)
            if top[0] - top[1] < self.refine_gap:
                more = dict(hybrid_scores(obs, self.net_path, self.refine_worlds, self.rng.getrandbits(63),
                                          self.threads, self.rules, self.belief, self.endgame, self.humans_mask(obs)))
                w0, w1 = self.worlds, self.refine_worlds
                scores = {c: (v * w0 + more.get(c, v) * w1) / (w0 + w1) for c, v in scores.items()}
        self.last_values = dict(scores)
        best = max(scores.values())
        tied = [c for c, v in scores.items() if v >= best - self.tie_gap]
        if len(tied) == 1:
            return tied[0]
        if self.human_ties:
            # À égalité, comme un humain : la carte que préfère le bot à règles.
            heur = dict(zip(obs["legal_actions"], heuristic_card_scores(obs), strict=True))
            return max(tied, key=lambda c: heur.get(c, 0.0))
        # À égalité, l'avis du réseau départage.
        z = self.policy.logits(obs)
        perm = obs["suit_perm"]
        return max(tied, key=lambda c: z[canonical_action(c, perm)])

    def humans_mask(self, obs: dict) -> int:
        me = obs["seat"]
        if self.model_humans == "partenaire":
            return 1 << ((me + 2) % 4)
        if self.model_humans == "autres":
            return 0b1111 & ~(1 << me)
        return 0

    def search_bid(self, obs: dict) -> int:
        scores = dict(hybrid_bid_scores(obs, self.net_path, self.worlds, self.rng.getrandbits(63), self.threads,
                                        self.rules, self.endgame, self.humans_mask(obs)))
        if not scores:
            return self.policy.choose(obs)
        self.last_values = dict(scores)
        scores = {a: v - (self.bid_margin if a != PASS else 0.0) for a, v in scores.items()}
        best = max(scores.values())
        tied = [a for a, v in scores.items() if v >= best - 1e-9]
        z = self.policy.logits(obs)
        perm = obs["suit_perm"]
        return max(tied, key=lambda a: z[canonical_action(a, perm)])

    def score_cards(self, obs: dict) -> list[tuple[int, float]]:
        worlds = self.worlds
        if self.endgame_worlds and len(obs["hand"]) <= 4:
            worlds = max(worlds, self.endgame_worlds)
        return hybrid_scores(obs, self.net_path, worlds, self.rng.getrandbits(63), self.threads,
                             self.rules, self.belief, self.endgame, self.humans_mask(obs))
