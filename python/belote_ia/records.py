"""Enregistrement des parties dans une base de données SQLite (fichier `data/belota.db`).

SQLite est une base de données contenue dans un seul fichier, sans serveur à installer.
Chaque donne est enregistrée avec son paquet et la liste des actions : c'est suffisant pour la
rejouer exactement (fonction `replay`). Ces données serviront :
- à l'onglet Laboratoire (statistiques) ;
- à rendre les faux humains plus réalistes (parties jouées par de vrais humains) ;
- plus tard, à l'entraînement des IA.

Tables :
- `matches` : une ligne par partie (qui jouait, règles, résultat) ;
- `deals`   : une ligne par donne (paquet, actions, résultat).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ._moteur import Deal, Rules

DEFAULT_PATH = Path("data") / "belota.db"

RULE_FIELDS = [
    "must_trump_when_partner_winning",
    "must_overtrump",
    "must_undertrump",
    "declarations_enabled",
    "declarations_count_for_contract",
    "belote_counts_for_contract",
    "capot_points",
    "capot_takes_all_declarations",
    "tie_nobody_scores",
    "target_score",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    source       TEXT NOT NULL,          -- 'web', 'evaluation', ...
    seats_json   TEXT NOT NULL,          -- [{kind, bot, name}, ...] pour les places 0 à 3
    rules_json   TEXT NOT NULL,
    has_humans   INTEGER NOT NULL,
    winner       INTEGER,                -- 0 = équipe A, 1 = équipe B
    score_a      INTEGER,
    score_b      INTEGER
);
CREATE TABLE IF NOT EXISTS deals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id      INTEGER REFERENCES matches(id),
    number        INTEGER NOT NULL,      -- numéro de la donne dans la partie
    played_at     TEXT NOT NULL,
    dealer        INTEGER NOT NULL,
    deck_json     TEXT NOT NULL,         -- les 32 cartes dans l'ordre de distribution
    history_json  TEXT NOT NULL,         -- [[place, action], ...]
    outcome_json  TEXT NOT NULL,
    kind          TEXT NOT NULL,         -- reussi, dedans, litige, capot, redistribution
    taker         INTEGER,
    trump         INTEGER,
    points_a      INTEGER NOT NULL,
    points_b      INTEGER NOT NULL,
    notes_json    TEXT                   -- conseiller : les conseils du bot à chaque décision
);
CREATE INDEX IF NOT EXISTS deals_match ON deals(match_id);
CREATE TABLE IF NOT EXISTS duels (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    bot_a      TEXT NOT NULL,
    bot_b      TEXT NOT NULL,
    deals      INTEGER NOT NULL,
    mean_diff  REAL NOT NULL,            -- points par donne, A moins B
    margin     REAL NOT NULL,            -- marge d'erreur à 95 %
    take_a     REAL, take_b REAL,        -- taux de prise
    made_a     REAL, made_b REAL         -- taux de contrats réussis
);
CREATE TABLE IF NOT EXISTS arena_runs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT NOT NULL,
    deals_per_pair INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS arena_pairs (
    run_id   INTEGER REFERENCES arena_runs(id),
    mode     TEXT NOT NULL,              -- 'elo' (bot contre bot) ou 'partenaire'
    bot_a    TEXT NOT NULL,
    bot_b    TEXT NOT NULL,
    deals    INTEGER NOT NULL,
    wins_a   INTEGER NOT NULL,
    ties     INTEGER NOT NULL,
    wins_b   INTEGER NOT NULL,
    sum_diff REAL NOT NULL,
    sum_sq   REAL NOT NULL,
    version_a TEXT,                      -- versions des bots (voir arena.bot_version)
    version_b TEXT
);
"""


def rules_to_dict(rules: Rules) -> dict:
    return {f: getattr(rules, f) for f in RULE_FIELDS}


def rules_from_dict(d: dict) -> Rules:
    return Rules(**{k: v for k, v in d.items() if k in RULE_FIELDS})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class GameRecorder:
    def __init__(self, path: str | Path = DEFAULT_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        # Anciennes bases : ajouter les colonnes apparues depuis.
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(arena_pairs)")}
        for c in ("version_a", "version_b"):
            if c not in cols:
                self.db.execute(f"ALTER TABLE arena_pairs ADD COLUMN {c} TEXT")
        if "notes_json" not in {r[1] for r in self.db.execute("PRAGMA table_info(deals)")}:
            self.db.execute("ALTER TABLE deals ADD COLUMN notes_json TEXT")
        self.db.commit()

    def start_match(self, source: str, seats: list[dict], rules: Rules) -> int:
        has_humans = any(s.get("kind") == "humain" for s in seats)
        cur = self.db.execute(
            "INSERT INTO matches (started_at, source, seats_json, rules_json, has_humans) VALUES (?, ?, ?, ?, ?)",
            (_now(), source, json.dumps(seats, ensure_ascii=False), json.dumps(rules_to_dict(rules)), int(has_humans)),
        )
        self.db.commit()
        return cur.lastrowid

    def record_deal(self, match_id: int | None, number: int, deal: Deal, notes: dict | None = None,
                    unfinished: bool = False) -> int:
        """notes : informations en plus (pour le Conseiller : les conseils du bot).
        unfinished : accepter une donne inachevée (Conseiller : donne abandonnée en cours de
        route) ; elle est enregistrée avec le résultat « inachevee » et 0 point de chaque côté."""
        o = deal.outcome()
        if o is None:
            if not unfinished:
                raise ValueError("la donne n'est pas terminée")
            o = {"kind": "inachevee", "points": [0, 0], "tricks": len(deal.observation(0)["tricks"])}
        cur = self.db.execute(
            """INSERT INTO deals (match_id, number, played_at, dealer, deck_json, history_json, outcome_json,
                                  kind, taker, trump, points_a, points_b, notes_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                match_id,
                number,
                _now(),
                deal.dealer,
                json.dumps(deal.deck),
                json.dumps(deal.history()),
                json.dumps(o),
                o["kind"],
                deal.taker,
                deal.trump,
                o["points"][0],
                o["points"][1],
                json.dumps(notes, ensure_ascii=False) if notes is not None else None,
            ),
        )
        self.db.commit()
        return cur.lastrowid

    def delete_deal(self, deal_id: int) -> None:
        """Supprime une donne (le Conseiller la remplace quand on corrige une donne déjà finie)."""
        self.db.execute("DELETE FROM deals WHERE id = ?", (deal_id,))
        self.db.commit()

    def finish_match(self, match_id: int, winner: int | None, scores: list[int]) -> None:
        self.db.execute(
            "UPDATE matches SET finished_at = ?, winner = ?, score_a = ?, score_b = ? WHERE id = ?",
            (_now(), winner, scores[0], scores[1], match_id),
        )
        self.db.commit()

    def record_duel(self, result) -> int:
        """Enregistre le résultat d'un duel (voir evaluation.duel)."""
        cur = self.db.execute(
            """INSERT INTO duels (created_at, bot_a, bot_b, deals, mean_diff, margin, take_a, take_b, made_a, made_b)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (_now(), result.bot_a, result.bot_b, result.deals, result.mean_diff, result.margin,
             *result.take_rate, *result.made_rate),
        )
        self.db.commit()
        return cur.lastrowid

    def duels(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute(
            """SELECT id, created_at, bot_a, bot_b, deals, mean_diff, margin, take_a, take_b, made_a, made_b
               FROM duels ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        keys = ["id", "created_at", "bot_a", "bot_b", "deals", "mean_diff", "margin", "take_a", "take_b", "made_a", "made_b"]
        return [dict(zip(keys, r)) for r in rows]

    def start_arena_run(self, deals_per_pair: int) -> int:
        cur = self.db.execute("INSERT INTO arena_runs (created_at, deals_per_pair) VALUES (?, ?)", (_now(), deals_per_pair))
        self.db.commit()
        return cur.lastrowid

    def record_arena_pair(self, run_id: int, r) -> None:
        """Enregistre un duel de l'arène (arena.PairResult) dès qu'il est fini."""
        self.db.execute(
            """INSERT INTO arena_pairs (run_id, mode, bot_a, bot_b, deals, wins_a, ties, wins_b, sum_diff, sum_sq,
                                        version_a, version_b)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, r.mode, r.bot_a, r.bot_b, r.deals, r.wins_a, r.ties, r.wins_b, r.sum_diff, r.sum_sq,
             r.version_a, r.version_b),
        )
        self.db.commit()

    def record_arena(self, results: list, deals_per_pair: int) -> int:
        """Enregistre les résultats d'un tournoi de l'arène (liste de arena.PairResult)."""
        run_id = self.start_arena_run(deals_per_pair)
        for r in results:
            self.record_arena_pair(run_id, r)
        return run_id

    def arena_pairs(self) -> list:
        """Tous les résultats de l'arène enregistrés."""
        from .arena import PairResult

        rows = self.db.execute(
            "SELECT mode, bot_a, bot_b, deals, wins_a, ties, wins_b, sum_diff, sum_sq, version_a, version_b FROM arena_pairs"
        ).fetchall()
        return [PairResult(*r) for r in rows]

    def arena_info(self) -> dict:
        row = self.db.execute("SELECT COUNT(*), MAX(created_at) FROM arena_runs").fetchone()
        return {"runs": row[0], "last": row[1]}

    def clear_arena(self) -> None:
        """Efface les résultats de l'arène (à faire quand un bot a été modifié)."""
        self.db.execute("DELETE FROM arena_pairs")
        self.db.execute("DELETE FROM arena_runs")
        self.db.commit()

    def close(self) -> None:
        self.db.close()


def replay(deck: list[int], dealer: int, history: list[list[int]], rules: Rules | None = None) -> Deal:
    """Rejoue une donne enregistrée et renvoie la donne terminée (identique à l'originale)."""
    d = Deal.from_deck(deck, dealer, rules)
    for seat, action in history:
        if d.current_player() != seat:
            raise ValueError("historique incohérent")
        d.apply(action)
    return d


def load_deal(db_path: str | Path, deal_id: int) -> Deal:
    """Charge et rejoue une donne enregistrée."""
    db = sqlite3.connect(db_path)
    row = db.execute(
        """SELECT d.deck_json, d.dealer, d.history_json, m.rules_json
           FROM deals d LEFT JOIN matches m ON m.id = d.match_id WHERE d.id = ?""",
        (deal_id,),
    ).fetchone()
    db.close()
    if row is None:
        raise ValueError(f"donne {deal_id} introuvable")
    deck, dealer, history, rules = row
    return replay(json.loads(deck), dealer, json.loads(history), rules_from_dict(json.loads(rules)) if rules else None)
