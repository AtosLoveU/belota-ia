"""Statistiques sur les parties enregistrées (pour l'onglet Laboratoire).

Toutes les fonctions lisent la base SQLite `data/belota.db` (voir records.py) et renvoient des
dictionnaires simples, prêts à être envoyés au navigateur.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from ._moteur import DECLARE_NO, DECLARE_YES
from .agents import BOTS
from .heuristic import HeuristicAgent
from .records import replay, rules_from_dict

OUTCOME_ORDER = ["reussi", "dedans", "litige", "capot", "redistribution"]


def _connect(db_path: str | Path) -> sqlite3.Connection:
    db = sqlite3.connect(db_path)
    db.row_factory = sqlite3.Row
    return db


def player_label(seat: dict) -> str:
    """Identifiant d'un joueur pour les statistiques : « bot:regles » ou « humain:Loris »."""
    if seat.get("kind") == "humain":
        return f"humain:{seat.get('name') or '?'}"
    return f"bot:{seat.get('bot')}"


def display_name(label: str) -> str:
    kind, _, rest = label.partition(":")
    if kind == "bot":
        return f"Bot {BOTS[rest][0]}" if rest in BOTS else f"Bot {rest}"
    return rest


def summary(db_path: str | Path, humans_only: bool = False) -> dict:
    """Vue d'ensemble : nombre de parties et de donnes, répartition des résultats."""
    db = _connect(db_path)
    # Les donnes du Conseiller (parties jouées ailleurs, en partie reconstituées) ne comptent pas.
    where = "WHERE m.source NOT IN ('conseiller', 'enregistrement')" + (" AND m.has_humans = 1" if humans_only else "")
    matches = db.execute(f"SELECT COUNT(*) n, SUM(finished_at IS NOT NULL) f FROM matches m {where}").fetchone()
    rows = db.execute(
        f"""SELECT d.kind, d.history_json FROM deals d JOIN matches m ON m.id = d.match_id {where}"""
    ).fetchall()
    outcomes = {k: 0 for k in OUTCOME_ORDER}
    takes_round = [0, 0]
    for r in rows:
        outcomes[r["kind"]] = outcomes.get(r["kind"], 0) + 1
        for _seat, action in json.loads(r["history_json"]):
            if action == 33:
                takes_round[0] += 1
                break
            if 34 <= action <= 37:
                takes_round[1] += 1
                break
    wins = db.execute(
        f"SELECT winner, COUNT(*) n FROM matches m {where} {'AND' if where else 'WHERE'} winner IS NOT NULL GROUP BY winner"
    ).fetchall()
    db.close()
    return {
        "matches": matches["n"] or 0,
        "finished": matches["f"] or 0,
        "deals": len(rows),
        "outcomes": [{"kind": k, "count": outcomes[k]} for k in OUTCOME_ORDER],
        "takes_round": takes_round,
        "wins": {str(w["winner"]): w["n"] for w in wins},
    }


def players(db_path: str | Path, humans_only: bool = False) -> list[dict]:
    """Statistiques par joueur (chaque bot et chaque humain, identifié par son nom)."""
    db = _connect(db_path)
    where = "WHERE m.source NOT IN ('conseiller', 'enregistrement')" + (" AND m.has_humans = 1" if humans_only else "")
    rows = db.execute(
        f"""SELECT d.kind, d.taker, d.points_a, d.points_b, d.outcome_json, m.seats_json
            FROM deals d JOIN matches m ON m.id = d.match_id {where}"""
    ).fetchall()
    db.close()
    acc: dict[str, dict] = defaultdict(lambda: {"deals": 0, "takes": 0, "made": 0, "dedans": 0, "capots": 0, "team_points": 0})
    for r in rows:
        if r["kind"] == "redistribution":
            continue
        seats = json.loads(r["seats_json"])
        outcome = json.loads(r["outcome_json"])
        points = [r["points_a"], r["points_b"]]
        for seat, cfg in enumerate(seats):
            a = acc[player_label(cfg)]
            a["deals"] += 1
            a["team_points"] += points[seat % 2]
            if r["taker"] == seat:
                a["takes"] += 1
                if outcome["contract_made"]:
                    a["made"] += 1
                if outcome["kind"] == "dedans":
                    a["dedans"] += 1
            if outcome["kind"] == "capot" and outcome["capot_team"] == seat % 2:
                a["capots"] += 1
    out = []
    for label, a in acc.items():
        n = a["deals"]
        out.append(
            {
                "label": label,
                "name": display_name(label),
                "human": label.startswith("humain:"),
                "deals": n,
                "take_rate": a["takes"] / n if n else 0.0,
                "made_rate": a["made"] / a["takes"] if a["takes"] else None,
                "dedans": a["dedans"],
                "capots": a["capots"],
                "avg_team_points": a["team_points"] / n if n else 0.0,
            }
        )
    out.sort(key=lambda x: (-x["human"], -x["deals"]))
    return out


def recent_deals(db_path: str | Path, limit: int = 50, humans_only: bool = False) -> list[dict]:
    db = _connect(db_path)
    where = "WHERE m.has_humans = 1" if humans_only else ""
    rows = db.execute(
        f"""SELECT d.id, d.played_at, d.number, d.kind, d.taker, d.trump, d.points_a, d.points_b,
                   m.id match_id, m.seats_json
            FROM deals d JOIN matches m ON m.id = d.match_id {where}
            ORDER BY d.id DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    db.close()
    return [
        {
            "id": r["id"],
            "played_at": r["played_at"],
            "match_id": r["match_id"],
            "number": r["number"],
            "kind": r["kind"],
            "taker": r["taker"],
            "trump": r["trump"],
            "points": [r["points_a"], r["points_b"]],
            "names": [s.get("name") for s in json.loads(r["seats_json"])],
        }
        for r in rows
    ]


def recent_matches(db_path: str | Path, limit: int = 50, humans_only: bool = False) -> list[dict]:
    """Les dernières parties, chacune avec la liste de ses donnes (pour « Revoir les parties »)."""
    db = _connect(db_path)
    where = "WHERE has_humans = 1" if humans_only else ""
    matches = db.execute(
        f"""SELECT id, started_at, finished_at, source, seats_json, has_humans, winner, score_a, score_b
            FROM matches {where} ORDER BY id DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    out = []
    for m in matches:
        deals = db.execute(
            """SELECT id, number, played_at, kind, taker, trump, points_a, points_b FROM deals
               WHERE match_id = ? ORDER BY number""",
            (m["id"],),
        ).fetchall()
        seats = json.loads(m["seats_json"])
        # Score à la fin de chaque donne (les points de chaque donne s'additionnent).
        running = [0, 0]
        rows = []
        for d in deals:
            running = [running[0] + d["points_a"], running[1] + d["points_b"]]
            rows.append({"id": d["id"], "number": d["number"], "played_at": d["played_at"], "kind": d["kind"],
                         "taker": d["taker"], "trump": d["trump"], "points": [d["points_a"], d["points_b"]],
                         "scores": running})
        bilan = None
        if m["source"] in ("conseiller", "enregistrement"):
            # Écart avec le bot sur toute la partie (somme des donnes).
            bilan = {"decisions": 0, "followed": 0, "equal": 0, "differ": 0, "gap": 0.0}
            for row in rows:
                try:
                    b = deal_review(db_path, row["id"])["bilan"]
                except Exception:  # noqa: BLE001, S112 - une donne illisible ne doit pas cacher la partie
                    continue
                row["bilan"] = {k: b[k] for k in ("decisions", "followed", "equal", "differ", "gap")}
                for k in bilan:
                    bilan[k] += b[k]
            bilan["gap"] = round(bilan["gap"], 1)
        out.append({
            "id": m["id"], "started_at": m["started_at"], "finished_at": m["finished_at"], "bilan": bilan,
            "names": [s.get("name") for s in seats],
            "players": [display_name(player_label(s)) if s.get("kind") != "humain" else s.get("name") for s in seats],
            "humans": bool(m["has_humans"]), "winner": m["winner"], "source": m["source"],
            "scores": [m["score_a"], m["score_b"]] if m["score_a"] is not None else running,
            "deals": rows,
        })
    db.close()
    return out


def bot_summary(steps: list[dict]) -> dict:
    """Ce que le bot aurait fait à ma place (parties du Conseiller et parties enregistrées).

    Pour chacune de mes décisions avec un avis du bot : mon choix et sa note, le choix du bot et
    sa note, et l'écart (en points espérés à la fin de la donne, selon le bot). Un écart de moins
    d'un point est du hasard (les notes viennent de donnes imaginées) : les deux se valent."""
    rows, plays = [], 0
    for i, st in enumerate(steps):
        if st["phase"] == "jeu" and st["action"] < 32:
            plays += 1
        c = st.get("conseil")
        if not c:
            continue
        values = {int(a): v for a, v in c.get("values") or []}
        gap = max(0.0, c["gap"]) if c["gap"] is not None else None
        rows.append({"step": i, "phase": st["phase"], "trick": (plays - 1) // 4 + 1 if st["phase"] == "jeu" and st["action"] < 32 else None,
                     "action": st["action"], "best": c["best"], "mine": values.get(st["action"]),
                     "bot": values.get(c["best"]), "gap": gap, "followed": c["followed"],
                     "values": c.get("values") or []})
    real = [r for r in rows if not r["followed"] and (r["gap"] or 0) >= 1]
    return {"decisions": len(rows), "followed": sum(r["followed"] for r in rows),
            "equal": sum(not r["followed"] and (r["gap"] or 0) < 1 for r in rows),
            "differ": len(real), "gap": round(sum(r["gap"] for r in real), 1), "rows": rows}


def deal_review(db_path: str | Path, deal_id: int) -> dict:
    """Rejoue une donne enregistrée, décision par décision, avec l'avis du bot « Règles ».

    Pour chaque décision, on indique l'action jouée et, si elle diffère, celle que le bot
    « Règles » aurait choisie avec l'écart de note. C'est une aide à l'analyse : le bot n'est
    pas parfait, un écart ne veut pas forcément dire une erreur.
    """
    db = _connect(db_path)
    r = db.execute(
        """SELECT d.*, m.seats_json, m.rules_json FROM deals d LEFT JOIN matches m ON m.id = d.match_id
           WHERE d.id = ?""",
        (deal_id,),
    ).fetchone()
    db.close()
    if r is None:
        raise ValueError(f"donne {deal_id} introuvable")
    deck = json.loads(r["deck_json"])
    history = json.loads(r["history_json"])
    rules = rules_from_dict(json.loads(r["rules_json"])) if r["rules_json"] else None
    seats = json.loads(r["seats_json"]) if r["seats_json"] else [{"name": f"Place {i + 1}"} for i in range(4)]

    from ._moteur import Deal

    adviser = HeuristicAgent("regles")
    deal = Deal.from_deck(deck, r["dealer"], rules)
    first_hands = [deal.observation(s)["hand"] for s in range(4)]  # les 5 cartes de la prise
    # Donne du Conseiller : les conseils donnés au bot (place 0), enregistrés pendant la partie. On
    # ne donne pas l'avis de « Règles » sur les autres : leurs 5 premières cartes sont reconstituées.
    notes = json.loads(r["notes_json"]) if "notes_json" in r.keys() and r["notes_json"] else None
    conseil = notes if notes and notes.get("source") == "conseiller" else None
    played_actions = []  # actions renseignées dans le Conseiller (sans les annonces automatiques des autres)
    steps = []
    for seat, action in history:
        obs = deal.observation(seat)
        step = {"seat": seat, "action": action, "phase": obs["phase"], "advice": None}
        if conseil is not None:
            auto = seat != 0 and action in (DECLARE_YES, DECLARE_NO)
            if not auto:
                adv = conseil["advices"].get(str(len(played_actions)))
                played_actions.append(action)
                if seat == 0 and adv:
                    values = {int(a): v for a, v in adv.get("values") or []}
                    step["conseil"] = {"best": adv["action"], "followed": adv["action"] == action,
                                       "values": adv.get("values"),
                                       "gap": round(values[adv["action"]] - values[action], 1)
                                       if adv["action"] in values and action in values else None}
        elif len(obs["legal_actions"]) > 1:
            scores = adviser.score_actions(obs)
            best = max(scores, key=scores.get)
            if best != action:
                step["advice"] = {"best": best, "gap": round(scores[best] - scores[action], 1)}
        steps.append(step)
        deal.apply(action)
    final = replay(deck, r["dealer"], history, rules)
    starting = final.starting_hands()
    outcome = final.outcome() or json.loads(r["outcome_json"])  # donne inachevée : résultat enregistré
    tricks = final.observation(0)["tricks"]
    known = conseil.get("known") if conseil else None
    if known is not None:
        # Donne inachevée du Conseiller : on ne montre que les cartes vraiment vues (le reste des
        # mains des autres a été inventé pour pouvoir rejouer la donne), et le pli en cours.
        first_hands = [[c for c in h if c in known[s]] for s, h in enumerate(first_hands)]
        starting = [[c for c in h if c in known[s]] for s, h in enumerate(starting)]
        current = final.observation(0)["current_trick"]
        if current["cards"]:
            tricks = [*tricks, {**current, "winner": None}]
    elif conseil and outcome["kind"] == "redistribution":
        # Conseiller, tout le monde a passé : aucune carte des autres n'a été vue, leurs mains sont
        # inventées. On ne montre que celle du bot.
        first_hands = [first_hands[0], [], [], []]
        starting = [starting[0], [], [], []]
    return {
        "id": deal_id,
        "conseil": {"bot": conseil.get("bot_label") or conseil.get("bot"), "mode": conseil.get("mode", "conseil"),
                    "unfinished": known is not None}
        if conseil else None,
        "names": [s.get("name") for s in seats],
        "kinds": [s.get("kind") for s in seats],
        "dealer": r["dealer"],
        "turned": deck[20],
        "taker": final.taker,
        "trump": final.trump,
        "first_hands": first_hands,
        "starting_hands": starting,
        "announced": final.observation(0)["announced"],
        "tricks": tricks,
        "revealed": final.observation(0)["revealed"],
        "steps": steps,
        "bilan": bot_summary(steps),
        "outcome": outcome,
    }
