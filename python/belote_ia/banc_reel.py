"""Banc d'essai sur les vraies parties : `python -m belote_ia.banc_reel parties/*.txt --bots A,B`.

Jusqu'ici, les bots étaient comparés en jouant entre eux. Les parties jouées ailleurs (belote.com,
lues automatiquement ou écrites à la main, voir import_partie.py) apportent autre chose : de vraies
situations de jeu, dont on connaît, une fois la donne finie, toutes les cartes.

Pour chaque décision de ces parties (« position »), on demande à chaque bot comparé ce qu'il
jouerait, en ne lui montrant que ce que le joueur voyait. Quand deux bots ne font pas le même choix,
chaque choix est rejoué avec les vraies cartes, et la suite de la donne est jouée plusieurs fois par
un bot de référence (comme le bouton « Vérifier » du Laboratoire). On obtient ce que chaque choix
aurait rapporté dans cette donne-là.

Sur une seule décision, c'est jugé après coup (avec des cartes que le joueur ne voyait pas). Mais en
moyenne sur beaucoup de positions, c'est une mesure honnête : les vraies mains sont un échantillon
des donnes réelles. Plus il y a de parties enregistrées, plus la mesure est précise (la marge
d'erreur est donnée).

Positions utilisées : toutes mes décisions (prise, annonces, cartes) et les cartes jouées par les
trois autres joueurs (leurs mains entières sont connues à la fin ; pour leurs enchères, on ne sait
pas quelles étaient leurs 5 premières cartes : elles ne sont pas utilisées).

Les fichiers ou parties en double (même paquet, mêmes actions) ne comptent qu'une fois.

Un bot se décrit par son nom, avec des options : « hybride_apprise+p20 » (prudence de 20 points à
la prise), « hybride_apprise+m8 » (8 donnes imaginées : plus rapide, utile pour jouer les suites).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from ._moteur import Deal


@dataclass
class RealDeal:
    deck: list[int]
    dealer: int
    history: list[list[int]]
    variant: str
    source: str


@dataclass
class Position:
    deal: RealDeal
    step: int  # rang de la décision dans l'historique
    seat: int
    played: int  # ce qui a vraiment été joué
    choices: dict = field(default_factory=dict)  # bot → action


def load_deals(paths: list[str]) -> list[RealDeal]:
    """Les donnes complètes des fichiers d'import (sans doublons)."""
    from .advisor import finished_deal
    from .import_partie import build_state, parse, parse_rules
    from .variantes import variant_of

    out, seen = [], set()
    for path in paths:
        text = Path(path).read_text(encoding="utf-8")
        _bot, deals = parse(text)
        rules = parse_rules(text)
        for k, dt in enumerate(deals, 1):
            try:
                st = build_state("regles", dt, k, rules)
                _s, d = finished_deal(st.__dict__)
            except ValueError:
                continue
            key = hashlib.sha1(json.dumps([d.deck, d.history()]).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            out.append(RealDeal(list(d.deck), st.dealer, [list(x) for x in d.history()], variant_of(rules),
                                f"{Path(path).name} donne {k}"))
    return out


def _replay(rd: RealDeal, upto: int) -> Deal:
    from .variantes import make_rules

    d = Deal.from_deck(rd.deck, rd.dealer, make_rules(rd.variant))
    for _s, a in rd.history[:upto]:
        d.apply(a)
    return d


def positions(deals: list[RealDeal], places: str = "toutes") -> list[Position]:
    out = []
    for rd in deals:
        d = _replay(rd, 0)
        for i, (seat, action) in enumerate(rd.history):
            obs = d.observation(seat)
            legal = obs["legal_actions"]
            mine = seat == 0
            card = obs["phase"] == "jeu" and action < 32
            if places == "prise":
                keep = mine and obs["phase"] != "jeu"
            elif places == "jeu":
                keep = card
            else:
                keep = mine or (places == "toutes" and card)
            if len(legal) > 1 and keep:
                out.append(Position(rd, i, seat, action))
            d.apply(action)
    return out


def make_agent(spec: str, seed: int, variant: str, humans: bool = True):
    """Un bot d'après sa description : son nom, suivi d'options « +p20 » (prudence à la prise : 20
    points, voir HybridAgent.bid_margin) ou « +m8 » (8 donnes imaginées au lieu de 32/64 : plus rapide).
    humans : réglages des tables avec humains (for_humans), comme dans le Conseiller."""
    from .agents import for_humans, make_bot
    from .variantes import make_rules, with_rules

    name, *opts = spec.split("+")
    agent = make_bot(name, seed)
    if humans:
        agent = for_humans(agent)
    for o in opts:
        if o.startswith("p") and hasattr(agent, "bid_margin"):
            agent.bid_margin = float(o[1:])
        elif o.startswith("m") and hasattr(agent, "worlds"):
            agent.worlds = int(o[1:])
        else:
            raise ValueError(f"option inconnue « {o} » dans « {spec} »")
    return with_rules(agent, make_rules(variant))


def _agent(bot: str, seed: int, variant: str):
    return make_agent(bot, seed, variant)


def outcome_after(pos: Position, action: int, runs: int, follow: str, seed: int = 0) -> list[float]:
    """Écart de points (équipe de celui qui décide) en fin de donne, pour chaque suite jouée."""
    team = pos.seat % 2
    res = []
    for k in range(runs):
        d = _replay(pos.deal, pos.step)
        d.apply(action)
        bots = [make_agent(follow, seed + 1000 * k + s, pos.deal.variant, humans=False) for s in range(4)]
        while (p := d.current_player()) is not None:
            d.apply(bots[p].choose(d.observation(p)))
        pts = d.outcome()["points"]
        res.append(pts[team] - pts[1 - team])
    return res


def run(paths: list[str], bots: list[str], runs: int = 8, follow: str = "hybride_apprise", places: str = "toutes",
        log=print) -> dict:
    """Compare les bots `bots` (et « moi » : ce qui a vraiment été joué) sur les vraies positions."""
    deals = load_deals(paths)
    pos = positions(deals, places)
    log(f"{len(deals)} donne(s), {len(pos)} position(s) ; bots : {', '.join(bots)} ; suite jouée par {follow}")
    t0 = time.time()
    names = ["moi", *bots]
    pair: dict[tuple[str, str], list[float]] = {(a, b): [] for a in names for b in names if a < b}
    evaluated = 0
    for n, p in enumerate(pos, 1):
        d = _replay(p.deal, p.step)
        obs = d.observation(p.seat)
        p.choices = {b: _agent(b, 7 + p.step, p.deal.variant).choose(obs) for b in bots}
        # « moi » : seulement à ma place (ailleurs, ce sont les autres joueurs de la table).
        if p.seat == 0:
            p.choices["moi"] = p.played
        actions = set(p.choices.values())
        if len(actions) > 1:
            values = {a: statistics.mean(outcome_after(p, a, runs, follow, seed=10_000 * n)) for a in actions}
            evaluated += 1
            for a in names:
                for b in names:
                    if a < b and a in p.choices and b in p.choices and p.choices[a] != p.choices[b]:
                        pair[(a, b)].append(values[p.choices[a]] - values[p.choices[b]])
        if n % 20 == 0:
            log(f"  {n}/{len(pos)} positions ({evaluated} où les choix diffèrent), {time.time() - t0:.0f} s")
    table = []
    for (a, b), diffs in pair.items():
        if not diffs:
            continue
        m = statistics.mean(diffs)
        margin = 1.96 * statistics.stdev(diffs) / len(diffs) ** 0.5 if len(diffs) > 1 else float("nan")
        table.append({"a": a, "b": b, "positions": len(diffs), "ecart": round(m, 1), "marge": round(margin, 1)})
    return {"deals": len(deals), "positions": len(pos), "evaluated": evaluated, "pairs": table,
            "seconds": round(time.time() - t0)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Comparer des bots sur les vraies parties enregistrées")
    ap.add_argument("fichiers", nargs="+", help="fichiers d'import (par exemple parties/*.txt)")
    ap.add_argument("--bots", default="hybride_apprise", help="bots à comparer, séparés par des virgules")
    ap.add_argument("--suites", type=int, default=8, help="suites jouées pour chaque choix")
    ap.add_argument("--suite-par", default="hybride_apprise", help="bot qui joue la suite des donnes")
    ap.add_argument("--places", choices=["moi", "toutes", "prise", "jeu"], default="toutes",
                    help="« moi » : seulement mes décisions ; « toutes » : aussi les cartes des autres joueurs ; "
                         "« prise » : seulement mes enchères ; « jeu » : seulement les cartes (toutes les places)")
    a = ap.parse_args(argv)
    files = [f for pat in a.fichiers for f in (glob.glob(pat) or [pat])]
    r = run(files, [b.strip() for b in a.bots.split(",") if b.strip()], a.suites, a.suite_par, a.places)
    print(f"\n{r['deals']} donnes, {r['positions']} positions, {r['evaluated']} où les choix diffèrent ({r['seconds']} s)")
    print("Écart moyen (points de fin de donne, avec les vraies cartes) du premier sur le second, là où ils diffèrent :")
    for row in sorted(r["pairs"], key=lambda x: (x["a"], x["b"])):
        print(f"  {row['a']:>28} contre {row['b']:<28} {row['ecart']:+7.1f} ± {row['marge']:.1f}  ({row['positions']} positions)")


if __name__ == "__main__":
    main()
