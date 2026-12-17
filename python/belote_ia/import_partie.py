"""Importer une partie jouée ailleurs (par exemple filmée sur une application), pour la revoir et
l'analyser : `python -m belote_ia.import_partie partie.txt`.

Le fichier décrit chaque donne vue de ma place (« moi ») ; les places sont, dans l'ordre de jeu :
moi, apres (l'adversaire qui joue après moi), partenaire, avant (l'adversaire qui joue avant moi).

    # Partie sur belote.com, 14/12/2026          (les lignes « # » sont ignorées)
    bot: hybride_apprise                          (le bot qui donne son avis, facultatif)
    regles: belote.com                            (facultatif : variante de règles, voir variantes.py)

    donne
    premier: apres                                (qui parle et joue en premier)
    main: 7♠ A♠ 10♥ R♣ D♦                          (mes 5 premières cartes)
    retournee: V♥
    encheres: passe prend                         (à partir du premier ; 2e tour : « prend ♠ »)
    recu: 8♣ 9♦ A♦                                 (mes cartes reçues après la prise : 3, ou 2 si je prends)
    annonce: oui                                  (facultatif : ai-je annoncé ? par défaut oui si je peux)
    montre partenaire: 9♣ 10♣ V♣                   (facultatif : cartes montrées en annonce par un autre)
    pli: 7♠ 8♠ A♠ 10♠                              (cartes dans l'ordre où elles sont jouées)
    pli: moi=7♠ apres=8♠ partenaire=A♠ avant=10♠   (ou bien : la carte de chaque place, dans
                                                   n'importe quel ordre ; l'ordre de jeu est
                                                   retrouvé par le moteur)
    pli: ...                                      (8 plis)
    annonces vues: ils 50                         (facultatif : message de belote.com après le
                                                   1er pli — vous N, ils N, egalite, aucune)
    possible avant: V♣ D♣ R♣ A♣                    (avec « annonces vues » : annonce que ce
                                                   joueur pouvait faire ; l'import choisit qui
                                                   a annoncé pour retrouver le message)
    arretee: oui                                  (facultatif : donne arrêtée avant la fin, par
                                                   exemple par belote.com quand le résultat est
                                                   joué d'avance ; moins de 8 plis, importée
                                                   comme inachevée)

    donne
    ...

Les cartes s'écrivent 7, 8, 9, 10, V, D, R, A suivis de la couleur (♠ ♥ ♦ ♣, ou p c k t).
Chaque donne est rejouée dans le moteur (règles du projet) : un coup impossible est signalé
avec le numéro de la donne et du pli. Les donnes sont enregistrées comme une partie
« enregistrée », avec à chacune de mes décisions ce que le bot aurait fait et ses notes ; elles se
revoient dans Laboratoire › Revoir les parties.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ._moteur import DECLARE_NO, DECLARE_YES, PASS, TAKE, TAKE_SUIT_BASE, parse_card
from .advisor import (
    AdvisorError,
    AdvisorState,
    advise,
    bot_label,
    deal_to_save,
    rebuild,
)

PLACES = {"moi": 0, "apres": 1, "après": 1, "partenaire": 2, "avant": 3}
SUITS = {"♠": 0, "p": 0, "♥": 1, "c": 1, "♦": 2, "k": 2, "♣": 3, "t": 3}


class ImportError_(ValueError):
    pass


# Variantes de règles (ligne « regles: … » en tête du fichier) : voir variantes.py. Sur belote.com,
# les annonces ne comptent pas pour savoir si le contrat est rempli (partie du 15/12 à 17 h 22 : 68
# points de cartes plus une cinquante et la belote, contre 94, « dedans » sur belote.com).
from .variantes import RULESETS


def parse_rules(text: str) -> dict:
    """Les règles demandées par la ligne « regles: … » (par défaut celles du projet)."""
    for raw in text.splitlines():
        key, _, val = raw.split("#", 1)[0].partition(":")
        if key.strip().lower() in ("regles", "règles"):
            return dict(RULESETS.get(val.strip(), {}))
    return {}


@dataclass
class DealText:
    first: int = 1
    hand5: list[int] = field(default_factory=list)
    turned: int | None = None
    bids: list[int] = field(default_factory=list)
    rest: list[int] = field(default_factory=list)
    declare: bool | None = None
    shown: dict[int, list[int]] = field(default_factory=dict)
    tricks: list = field(default_factory=list)  # liste de cartes (ordre de jeu) ou {place: carte}
    stopped: bool = False  # donne arrêtée avant la fin (« arretee: oui ») : moins de 8 plis
    seen: tuple[str, int | None] | None = None  # message des annonces vu à l'écran (« annonces vues »)
    possible: dict[int, list[int]] = field(default_factory=dict)  # annonces possibles des autres


def _cards(text: str, where: str) -> list[int]:
    try:
        return [parse_card(t) for t in text.split()]
    except Exception as e:
        raise ImportError_(f"{where} : carte illisible ({e})") from e


def _bid(word: str, suit: str | None, where: str) -> int:
    if word == "passe":
        return PASS
    if word == "prend" and suit is None:
        return TAKE
    if word == "prend" and suit in SUITS:
        return TAKE_SUIT_BASE + SUITS[suit]
    raise ImportError_(f"{where} : enchère inconnue « {word} {suit or ''} »")


def parse(text: str) -> tuple[str, list[DealText]]:
    bot, deals = "hybride_apprise", []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        where = f"ligne {n}"
        if line == "donne":
            deals.append(DealText())
            continue
        key, _, val = line.partition(":")
        key, val = key.strip().lower(), val.strip()
        if key == "bot":
            bot = val
            continue
        if key in ("regles", "règles"):
            if val not in RULESETS:
                raise ImportError_(f"{where} : règles inconnues « {val} » ({', '.join(RULESETS)})")
            continue
        if not deals:
            raise ImportError_(f"{where} : « donne » attendu avant « {key} »")
        d = deals[-1]
        if key == "premier":
            if val not in PLACES:
                raise ImportError_(f"{where} : place inconnue « {val} » (moi, apres, partenaire, avant)")
            d.first = PLACES[val]
        elif key == "main":
            d.hand5 = _cards(val, where)
        elif key in ("retournee", "retournée"):
            d.turned = _cards(val, where)[0]
        elif key in ("encheres", "enchères"):
            toks = val.split()
            i = 0
            while i < len(toks):
                if toks[i] == "prend" and i + 1 < len(toks) and toks[i + 1] in SUITS:
                    d.bids.append(_bid("prend", toks[i + 1], where))
                    i += 2
                else:
                    d.bids.append(_bid(toks[i], None, where))
                    i += 1
        elif key in ("recu", "reçu"):
            d.rest = _cards(val, where)
        elif key in ("arretee", "arrêtée"):
            d.stopped = val.lower() in ("oui", "o", "yes")
        elif key == "annonce":
            d.declare = val.lower() in ("oui", "o", "yes")
        elif key in ("annonces vues", "annonces"):
            parts = val.lower().replace("é", "e").split()
            if not parts or parts[0] not in ("vous", "ils", "egalite", "aucune"):
                raise ImportError_(f"{where} : « annonces vues: vous 20 / ils 50 / egalite / aucune »")
            d.seen = (parts[0], int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None)
        elif key.startswith("possible"):
            who = key.split()[-1]
            if who not in PLACES or PLACES[who] == 0:
                raise ImportError_(f"{where} : « possible apres / partenaire / avant »")
            d.possible[PLACES[who]] = _cards(val, where)
        elif key.startswith("montre"):
            who = key.split()[-1]
            if who not in PLACES or PLACES[who] == 0:
                raise ImportError_(f"{where} : « montre apres / partenaire / avant »")
            d.shown[PLACES[who]] = _cards(val, where)
        elif key == "pli":
            if "=" in val:
                trick = {}
                for tok in val.split():
                    who, _, card = tok.partition("=")
                    if who not in PLACES:
                        raise ImportError_(f"{where} : place inconnue « {who} »")
                    trick[PLACES[who]] = _cards(card, where)[0]
                if len(trick) != 4:
                    raise ImportError_(f"{where} : il faut les 4 places (moi, apres, partenaire, avant)")
                d.tricks.append(trick)
            else:
                d.tricks.append(_cards(val, where))
        else:
            raise ImportError_(f"{where} : mot inconnu « {key} »")
    return bot, deals


def build_state(bot: str, dt: DealText, number: int, rules: dict | None = None) -> AdvisorState:
    """Rejoue la donne dans le moteur et renvoie l'état complet (toutes les actions)."""
    if len(dt.hand5) != 5 or dt.turned is None:
        raise ImportError_(f"donne {number} : il faut « main » (5 cartes) et « retournee »")
    state = AdvisorState(bot=bot, dealer=(dt.first - 1) % 4, hand5=dt.hand5, turned=dt.turned,
                         shown=dt.shown, rules=dict(rules or {}))
    bids = list(dt.bids)
    ordered = all(isinstance(t, list) for t in dt.tricks)
    cards = [c for t in dt.tricks for c in t] if ordered else []
    used = 0
    while True:
        try:
            d = rebuild(state)
        except AdvisorError as e:
            last = state.actions[-1] if state.actions else None
            raise ImportError_(f"donne {number} : coup impossible avec nos règles ({e}) ; dernier coup lu : {last}") from e
        p = d.current_player()
        if p is None:
            break
        obs = d.observation(0)
        if obs["taker"] is not None and not state.rest:
            want = 2 if obs["taker"] == 0 else 3
            if len(dt.rest) != want:
                raise ImportError_(f"donne {number} : « recu » doit avoir {want} cartes")
            state.rest = dt.rest
            continue
        legal = d.legal_actions()
        if obs["phase"] != "jeu":
            if not bids:
                raise ImportError_(f"donne {number} : enchères incomplètes")
            a = bids.pop(0)
        elif DECLARE_YES in legal:
            a = DECLARE_YES if (dt.declare is None or dt.declare) else DECLARE_NO
        elif dt.stopped and (not cards if ordered else len(obs["tricks"]) >= len(dt.tricks)):
            break  # donne arrêtée : tous les plis écrits sont joués
        elif ordered:
            if not cards:
                raise ImportError_(f"donne {number} : plis incomplets ({len(state.actions)} coups lus)")
            a = cards.pop(0)
        else:
            k = len(obs["tricks"])
            if k >= len(dt.tricks) or not isinstance(dt.tricks[k], dict):
                raise ImportError_(f"donne {number} : pli {k + 1} manquant (ou plis écrits de deux façons)")
            a = dt.tricks[k][p]
            used += 1
        # Ma main est connue : on vérifie tout de suite. Pour les autres, c'est la reconstruction
        # de la donne au tour suivant qui vérifie qu'une répartition des cartes cachées convient.
        if p == 0 and a not in legal:
            n_trick = len(obs["tricks"]) + 1
            raise ImportError_(f"donne {number}, pli {n_trick} : je ne peux pas jouer « {a} » avec nos règles")
        state.actions.append((p, a))
    if bids or cards or (not ordered and used != 4 * len(dt.tricks)):
        raise ImportError_(f"donne {number} : il reste des enchères ou des cartes non jouées")
    return state


def _declaration_result(d, declarers: set[int]) -> tuple[str, int | None]:
    """Ce que belote.com afficherait après le 1er pli, pour une donne rejouée."""
    obs = d.observation(0)
    if obs["revealed"]:
        team = obs["revealed"][0][0] % 2
        return ("vous" if team == 0 else "ils", sum(obs["revealed_points"]))
    if {s % 2 for s in declarers} == {0, 1}:
        return ("egalite", None)
    return ("aucune", None)


def resolve_declarations(bot: str, dt: DealText, number: int, rules: dict | None = None) -> str | None:
    """Avec « annonces vues » : choisit qui a annoncé (moi, et les autres parmi leurs annonces
    possibles) pour retrouver le message de belote.com ; met à jour dt (montre / annonce).
    S'il y a plusieurs choix, on garde celui où le plus de joueurs annoncent (c'est l'habitude).
    Renvoie une remarque si aucun choix ne colle."""
    import itertools
    import random

    from .advisor import _deck, _replay

    if dt.seen is None or dt.stopped:
        return None
    kind, n = dt.seen
    base = DealText(**{**dt.__dict__, "shown": {}, "declare": None})
    state = build_state(bot, base, number, rules)
    rng = random.Random(0)
    deck = None
    for _ in range(400):
        deck = _deck(state, rng)
        if deck is not None and _replay(state, deck) is not None:
            break
    if deck is None:
        return None
    mine = [i for i, (s, a) in enumerate(state.actions) if s == 0 and a in (DECLARE_YES, DECLARE_NO)]
    others = sorted(dt.possible)
    best = None
    for me in ([True, False] if mine else [None]):
        for k in range(len(others) + 1):
            for who in itertools.combinations(others, k):
                actions = list(state.actions)
                if mine:
                    actions[mine[0]] = (0, DECLARE_YES if me else DECLARE_NO)
                trial = AdvisorState(bot=state.bot, dealer=state.dealer, hand5=state.hand5, turned=state.turned,
                                     rest=state.rest, actions=actions, shown={s: dt.possible[s] for s in who},
                                     rules=state.rules)
                d = _replay(trial, deck)
                if d is None:
                    continue
                # Un joueur qui « montre » n'annonce que s'il a vraiment une annonce.
                declarers = {s for s in who} | ({0} if me else set())
                got = _declaration_result(d, declarers)
                if got[0] != kind or (n is not None and got[1] != n):
                    continue
                score = (len(declarers), me is not False)
                if best is None or score > best[0]:
                    best = (score, me, who)
    if best is None:
        return f"donne {number} : aucune façon d'annoncer ne donne « {kind}{f' {n}' if n else ''} » (annonces ignorées)"
    _score, me, who = best
    dt.shown = {s: dt.possible[s] for s in who}
    if me is not None:
        dt.declare = me
    return None


def my_decisions(state: AdvisorState) -> dict[str, dict]:
    """À chacune de mes décisions (plusieurs choix possibles), ce que le bot aurait fait."""
    out: dict[str, dict] = {}
    for n, (p, _a) in enumerate(state.actions):
        if p != 0:
            continue
        taken = any(a == TAKE or TAKE_SUIT_BASE <= a < TAKE_SUIT_BASE + 4 for _s, a in state.actions[:n])
        part = AdvisorState(bot=state.bot, dealer=state.dealer, hand5=state.hand5, turned=state.turned,
                            rest=state.rest if taken else [], actions=state.actions[:n], shown=state.shown,
                            rules=state.rules)
        view = advise(part.__dict__)
        adv = view.get("advice")
        if adv and len(view.get("legal") or []) > 1:
            out[str(n)] = {"action": adv["action"], "values": adv["values"]}
    return out


def import_file(path: str | Path, db: str | Path | None = None, log=print) -> dict:
    from .agents import BOTS
    from .records import DEFAULT_PATH, GameRecorder
    from .variantes import bot_for, variant_of

    text = Path(path).read_text(encoding="utf-8")
    bot, deals = parse(text)
    rules = parse_rules(text)
    bot = bot_for(bot, variant_of(rules))
    if bot not in BOTS:
        log(f"Bot « {bot} » introuvable (réseaux absents ?) : avis du bot « Règles » à la place.")
        bot = "regles"
    if not deals:
        raise ImportError_("aucune « donne » dans le fichier")
    try:
        for k, dt in enumerate(deals, 1):
            note = resolve_declarations(bot, dt, k, rules)
            if note:
                log(note)
        states = [build_state(bot, dt, k, rules) for k, dt in enumerate(deals, 1)]  # tout vérifier avant d'écrire
    except AdvisorError as e:
        raise ImportError_(str(e)) from e
    rec = GameRecorder(db or DEFAULT_PATH)
    seats = [{"kind": "humain", "name": "Moi"}, {"kind": "humain", "name": "Adversaire après"},
             {"kind": "humain", "name": "Partenaire"}, {"kind": "humain", "name": "Adversaire avant"}]
    _state0, deal0, _known = deal_to_save(states[0].__dict__)
    match_id = rec.start_match("enregistrement", seats, deal0.rules)
    ids = []
    for k, (st, dt) in enumerate(zip(states, deals, strict=True), 1):
        log(f"donne {k}/{len(states)} : avis du bot…")
        advices = my_decisions(st)
        _s, deal, known = deal_to_save(st.__dict__)
        notes = {"source": "conseiller", "mode": "enregistrement", "bot": bot, "bot_label": bot_label(bot),
                 "advices": advices}
        if known is not None:  # (seule une donne « arretee: oui » peut ne pas être terminée)
            # Donne arrêtée : enregistrée comme inachevée, avec les cartes vraiment vues.
            notes["known"] = known
            notes["arretee"] = len(dt.tricks)
        ids.append(rec.record_deal(match_id, k, deal, notes=notes, unfinished=known is not None))
    log(f"Partie enregistrée : {len(ids)} donne(s), à revoir dans Laboratoire › Revoir les parties.")
    return {"match_id": match_id, "deal_ids": ids}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Importer une partie jouée ailleurs, pour la revoir et l'analyser.")
    ap.add_argument("fichier")
    ap.add_argument("--db", default=None, help="base de données (par défaut celle du serveur)")
    args = ap.parse_args(argv)
    try:
        import_file(args.fichier, args.db)
    except ImportError_ as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
