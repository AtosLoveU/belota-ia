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
    PASS,
    Rules,
    RustNet,
    canonical_action,
    hybrid_bid_scores,
    hybrid_scores,
)
from .agents import Agent
from .pimc import default_threads


class RustNetAgent(Agent):
    """Le réseau de neurones calculé par le moteur Rust : joue l'action la plus probable."""

    def __init__(self, net: str | Path, name: str = "Réseau") -> None:
        self.net = RustNet(str(net))
        self.name = name

    def logits(self, obs: dict) -> list[float]:
        return self.net.forward(obs["features"])[0]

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
    ) -> None:
        """bidding : qui décide la prise : « reseau » (le réseau seul), « regles » (le bot à
        règles, comme le PIMC : utile pour comparer seulement le jeu de la carte) ou
        « recherche » (chaque enchère est essayée dans des donnes imaginées, dont le réseau
        joue toute la suite), « apprise » (le réseau de prise `bid_net`) ou « score » (un réseau de
        prise qui voit aussi le score de la partie, donné par la table dans `self.match` : voir
        neural/scorebid.py). Les annonces sont toujours décidées par le réseau.
        bid_margin : avec « recherche », points d'avance exigés pour prendre plutôt que passer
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
        sans ralentir (le solveur est très rapide sur si peu de cartes)."""
        self.rng = random.Random(seed)
        self.net_path = str(net)
        self.policy = RustNetAgent(net)
        self.bidding = bidding
        self.bid_margin = bid_margin
        self.endgame = endgame
        self.model_humans = model_humans
        self.bid_net = RustNet(str(bid_net)) if bidding in ("apprise", "score") else None
        # Score de la partie, donné par la table avant chaque décision (prise selon le score) :
        # {"scores": [équipe A, équipe B], "pot": points en litige, "target": score visé}.
        self.match: dict | None = None
        if bidding in ("regles", "apprise", "score"):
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
        if len(legal) == 1:
            return legal[0]
        if obs["phase"] != "jeu" or DECLARE_YES in legal:
            if self.bidding == "recherche" and obs["phase"] != "jeu":
                return self.search_bid(obs)
            if self.bid_net is not None and obs["phase"] != "jeu":
                x = obs["features"]
                if self.bidding == "score":
                    from .neural.scorebid import TARGET, context

                    m = self.match or {}
                    x = list(x) + context(obs["seat"] % 2, list(m.get("scores", [0, 0])), int(m.get("pot", 0)),
                                          int(m.get("target", TARGET)))
                q = self.bid_net.forward(x)[0]
                perm = obs["suit_perm"]
                return max(legal, key=lambda a: q[canonical_action(a, perm)])
            return self.bidder.choose(obs)
        scores = dict(self.score_cards(obs))
        best = max(scores.values())
        tied = [c for c, v in scores.items() if v >= best - 1e-9]
        if len(tied) == 1:
            return tied[0]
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
        scores = {a: v - (self.bid_margin if a != PASS else 0.0) for a, v in scores.items()}
        best = max(scores.values())
        tied = [a for a, v in scores.items() if v >= best - 1e-9]
        z = self.policy.logits(obs)
        perm = obs["suit_perm"]
        return max(tied, key=lambda a: z[canonical_action(a, perm)])

    def score_cards(self, obs: dict) -> list[tuple[int, float]]:
        return hybrid_scores(obs, self.net_path, self.worlds, self.rng.getrandbits(63), self.threads,
                             self.rules, self.belief, self.endgame, self.humans_mask(obs))
