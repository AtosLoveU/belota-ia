"""Le « Résumé » du Laboratoire : où en sont les bots et leurs entraînements.

Rassemble, en un seul appel, ce qui se trouve ailleurs : le classement Elo, les duels contre le
PIMC, les réseaux entraînés, les jeux de données, l'historique des itérations et des réseaux de
prise, et quelques chiffres sur les parties jouées.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .. import arena, stats
from ..agents import BOTS
from ..neural import model_label, models_dir
from ..records import GameRecorder
from .training import list_datasets, list_models


def _name(bot: str) -> str:
    return BOTS[bot][0] if bot in BOTS else bot


def _date(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def overview(recorder: GameRecorder | None, db_path: Path | None) -> dict:
    out: dict = {}
    # Classement Elo (résultats encore valables)
    pairs = arena.current_pairs(recorder.arena_pairs()) if recorder else []
    out["elo"] = arena.elo_ratings(pairs)[:8]

    # Duels contre le PIMC : le dernier pour chaque bot, du point de vue du bot.
    duels = recorder.duels(500) if recorder else []
    vs: dict[str, dict] = {}
    for d in duels:  # du plus récent au plus ancien
        if "pimc" not in (d["bot_a"], d["bot_b"]) or d["bot_a"] == d["bot_b"]:
            continue
        flip = d["bot_a"] == "pimc"
        bot = d["bot_b"] if flip else d["bot_a"]
        if bot in vs:
            continue
        vs[bot] = {"bot": bot, "name": _name(bot), "date": d["created_at"], "deals": d["deals"],
                   "mean": -d["mean_diff"] if flip else d["mean_diff"], "margin": d["margin"]}
    out["vs_pimc"] = sorted(vs.values(), key=lambda r: -r["mean"])
    out["duels"] = [{**d, "name_a": _name(d["bot_a"]), "name_b": _name(d["bot_b"])} for d in duels[:8]]

    # Réseaux et données
    models, versions = list_models()
    prise = sorted((models_dir() / "prise").glob("*.pt")) if (models_dir() / "prise").exists() else []
    for p in prise:
        if p.stem == "candidat":
            continue
        models.append({"stem": p.stem, "label": "Réseau de prise" + (" (sur hybride)" if "hybride" in p.stem else ""),
                       "size_kb": round(p.stat().st_size / 1024),
                       "updated": time.strftime("%d/%m/%Y %H:%M", time.localtime(p.stat().st_mtime))})
    out["models"] = models
    out["versions"] = len(versions)
    ds = list_datasets()
    out["data"] = {"decisions": sum(d["decisions"] for d in ds), "situations": sum(d["situations"] for d in ds),
                   "datasets": len(ds)}
    prise_data = Path("data") / "prise"
    out["data"]["prise_sets"] = sum(1 for p in prise_data.glob("*") if p.is_dir()) if prise_data.exists() else 0

    # Fil des entraînements : réseaux mis à jour, tours d'itération experte et de réseau de prise.
    events = []
    for p in sorted(models_dir().glob("*.pt")) if models_dir().exists() else []:
        events.append({"date": _date(p.stat().st_mtime), "what": f"{model_label(p.stem)} enregistré", "detail": ""})
    for r in _jsonl(models_dir() / "iteration" / "historique.jsonl"):
        events.append({"date": r.get("date", ""), "what": f"Itération experte, tour {r.get('tour')}",
                       "detail": f"candidat contre réseau actuel {r.get('ecart', 0):+.1f} ± {r.get('marge', 0):.1f} → "
                                 + ("adopté" if r.get("adopte") else "ancien gardé")})
    for r in _jsonl(models_dir() / "prise" / "historique.jsonl"):
        cur = r.get("contre_actuelle")
        detail = f"contre les règles {r['contre_regles'][0]:+.1f}" if r.get("contre_regles") else ""
        if cur:
            detail += f", contre la prise actuelle {cur[0]:+.1f}"
        events.append({"date": r.get("date", ""), "what": f"Réseau de prise, tour {r.get('tour')}",
                       "detail": detail + (" → adopté" if r.get("adopte") else " → ancien gardé")})
    out["timeline"] = sorted(events, key=lambda e: e["date"], reverse=True)[:12]

    # Parties jouées (toutes, et avec des humains)
    if db_path is not None:
        s_all = stats.summary(db_path, False)
        s_hum = stats.summary(db_path, True)
        out["games"] = {"matches": s_all["matches"], "deals": s_all["deals"], "human_matches": s_hum["matches"],
                        "human_deals": s_hum["deals"]}
    else:
        out["games"] = None
    return out
