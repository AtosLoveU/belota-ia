"""Vérifier un choix avec les vraies cartes (Laboratoire › Revoir les parties).

Pendant la partie, le bot note chaque choix possible en imaginant les mains des autres. Une fois
la donne finie, on connaît toutes les cartes : on peut alors rejouer la donne à partir de ce coup,
une fois avec chaque choix, et faire jouer la suite par 4 bots (qui, eux, ne voient que leurs
propres cartes, comme en vrai). En recommençant plusieurs fois, on obtient l'écart moyen de
points qu'aurait donné chaque choix *dans cette donne-là*.

C'est une vérification après coup, pas un conseil : elle ne sert qu'à revoir une partie finie.
Les mêmes graines (tirages au hasard des bots) servent pour chaque choix : les deux suites ne
diffèrent que par le coup vérifié, ce qui rend la comparaison plus juste.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .records import replay, rules_from_dict
from .stats import _connect


def verify_choice(db_path: str | Path, deal_id: int, step: int, options: list[int], runs: int = 24,
                  bot: str | None = None) -> dict:
    """Rejoue la donne `deal_id` jusqu'à sa décision n° `step` (rang dans l'historique), essaie
    chaque action de `options`, fait jouer la suite `runs` fois par 4 bots et renvoie, pour chaque
    action, l'écart moyen de points (équipe de la place qui décide moins l'autre) à la fin."""
    from .agents import BOTS, make_bot
    from .variantes import with_rules

    db = _connect(db_path)
    r = db.execute(
        "SELECT d.*, m.rules_json FROM deals d LEFT JOIN matches m ON m.id = d.match_id WHERE d.id = ?",
        (deal_id,),
    ).fetchone()
    db.close()
    if r is None:
        raise ValueError(f"donne {deal_id} introuvable")
    deck, history = json.loads(r["deck_json"]), json.loads(r["history_json"])
    rules = rules_from_dict(json.loads(r["rules_json"])) if r["rules_json"] else None
    if not 0 <= step < len(history):
        raise ValueError("décision introuvable")
    notes = json.loads(r["notes_json"]) if r["notes_json"] else {}
    if notes.get("known") is not None:
        raise ValueError("donne inachevée : les cartes des autres ne sont pas toutes connues")
    if bot is None:
        bot = next((b for b in (notes.get("bot"), "hybride_apprise", "regles") if b in BOTS), "regles")
    seat = history[step][0]
    start = replay(deck, r["dealer"], history[:step], rules)
    if start.current_player() != seat:
        raise ValueError("décision introuvable")
    legal = start.observation(seat)["legal_actions"]
    if any(a not in legal for a in options):
        raise ValueError("choix impossible à ce moment")
    team = seat % 2
    results = {}
    for a in options:
        diffs = []
        for k in range(runs):
            d = replay(deck, r["dealer"], history[:step], rules)
            d.apply(a)
            # mêmes graines pour chaque choix ; règles de la donne (par exemple celles de belote.com)
            bots = [with_rules(make_bot(bot, 1000 * k + s), rules) for s in range(4)]
            while (p := d.current_player()) is not None:
                d.apply(bots[p].choose(d.observation(p)))
            pts = d.outcome()["points"]
            diffs.append(pts[team] - pts[1 - team])
        results[a] = diffs
    mine = history[step][1]
    out = {"bot": bot, "bot_label": BOTS[bot][0], "runs": runs, "options": []}
    for a, diffs in results.items():
        row = {"action": a, "mean": round(statistics.mean(diffs), 1), "min": min(diffs), "max": max(diffs)}
        if a != mine and mine in results:
            # Écart avec mon choix, donne par donne (même suite au hasard) : moyenne ± marge à 95 %.
            delta = [x - y for x, y in zip(diffs, results[mine], strict=True)]
            sd = statistics.stdev(delta) if len(delta) > 1 else 0.0
            row["vs_mine"] = round(statistics.mean(delta), 1)
            row["margin"] = round(1.96 * sd / len(delta) ** 0.5, 1)
        out["options"].append(row)
    return out
