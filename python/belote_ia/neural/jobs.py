"""Suivi des tâches longues (génération de données, entraînements).

Chaque tâche écrit régulièrement son état dans un petit fichier JSON (« fichier de statut ») :
étape en cours, avancement, temps écoulé, temps restant estimé. L'interface web lit ce fichier
pour afficher une barre de progression.

Pour arrêter proprement une tâche, l'interface crée un « fichier d'arrêt » : la tâche le
remarque à la prochaine étape (entre deux paquets de donnes, deux époques ou deux itérations),
enregistre ce qu'elle a fait et s'arrête.

Les durées mesurées sont gardées dans models/jobs/timings.json pour estimer la durée des
prochaines tâches. Tant que rien n'a été mesuré, l'estimation part des composants du PC
(hardware.py) ; une calibration d'environ 45 secondes (calibrate.py) la rend précise.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import models_dir


def jobs_dir() -> Path:
    return models_dir() / "jobs"


def timings_path() -> Path:
    return jobs_dir() / "timings.json"


#: Vitesses du serveur de référence (2 cœurs) où les premiers essais ont été chronométrés.
#: Elles sont adaptées aux composants du PC (hardware.py) tant que rien n'a été mesuré ici.
REFERENCE_TIMINGS = {
    # secondes pour 1 donne × 1 monde du PIMC, sur un cœur de référence (solveur accéléré)
    "datagen_sec_per_deal_world": 0.038,
    # secondes par décision et par époque (imitation), sur le processeur de référence (2 cœurs)
    "train_sec_per_sample_epoch_cpu": 3e-5,
    # renforcement, par donne : la jouer (un cœur), ajuster le réseau (processeur ; la carte
    # graphique va environ 4 fois plus vite), surcoût de la répartition entre processus
    "selfplay_play_sec_per_deal": 0.00115,
    "selfplay_update_sec_per_deal_cpu": 0.00077,
    "selfplay_parallel_overhead": 0.0001,
    # évaluation : par donne jouée (une donne dupliquée = 4 donnes jouées)
    "selfplay_eval_sec_per_deal": 0.0029,
    # réseau de croyance : jouer une donne entre faux humains (un cœur), et apprendre
    "belief_gen_sec_per_deal": 0.0015,
    "belief_train_sec_per_sample_epoch_cpu": 1.1e-5,
    # temps de démarrage d'une tâche (chargement de Python, PyTorch, des données)
    "startup_sec": 5.0,
}

#: À augmenter quand la vitesse du moteur change beaucoup (ex. solveur accéléré) : les mesures
#: faites avec l'ancien moteur sont alors ignorées, il faut refaire la mesure.
ENGINE_VERSION = 3

MEASURED_KEYS = ("datagen_sec_per_deal_world", "train_sec_per_sample_epoch_cpu", "train_sec_per_sample_epoch_cuda",
                 "selfplay_play_sec_per_deal", "selfplay_eval_sec_per_deal")


def hardware_timings(gpu_name: str | None = None) -> dict:
    """Vitesses attendues d'après les composants du PC (sans aucune mesure)."""
    from .hardware import capacity, cpu_info, gpu_train_speed

    cpu = cpu_info()
    r = REFERENCE_TIMINGS
    return {
        # sur UN cœur P de ce PC
        "datagen_sec_per_deal_world": r["datagen_sec_per_deal_world"] / cpu["speed"],
        # PyTorch répartit les calculs sur les cœurs, avec un rendement d'environ 50 %
        "train_sec_per_sample_epoch_cpu": r["train_sec_per_sample_epoch_cpu"]
        / max(1.0, 0.5 * capacity(cpu["threads"], cpu) * cpu["speed"]),
        "train_sec_per_sample_epoch_cuda": gpu_train_speed(gpu_name),
        "selfplay_play_sec_per_deal": r["selfplay_play_sec_per_deal"] / cpu["speed"],
        "selfplay_update_sec_per_deal": r["selfplay_update_sec_per_deal_cpu"] / (4.0 if gpu_name else cpu["speed"]),
        "selfplay_parallel_overhead": r["selfplay_parallel_overhead"],
        "selfplay_eval_sec_per_deal": r["selfplay_eval_sec_per_deal"] / cpu["speed"],
        "belief_gen_sec_per_deal": r["belief_gen_sec_per_deal"] / cpu["speed"],
        "belief_train_sec_per_sample_epoch_cpu": r["belief_train_sec_per_sample_epoch_cpu"]
        / max(1.0, 0.5 * capacity(cpu["threads"], cpu) * cpu["speed"]),
        # petit réseau : la carte graphique va environ 6 fois plus vite que le processeur de référence
        "belief_train_sec_per_sample_epoch_cuda": r["belief_train_sec_per_sample_epoch_cpu"] / 6,
        "startup_sec": r["startup_sec"],
        "datagen_capacity_scale": 1.0,
    }


def _read_saved() -> dict:
    try:
        data = json.loads(timings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if data.get("engine_version") != ENGINE_VERSION:
        return {}  # mesures faites avec un autre moteur : plus valables
    return data


def load_timings(gpu_name: str | None = None) -> dict:
    """Vitesses à utiliser : celles mesurées sur ce PC, sinon celles déduites des composants.

    "source" vaut "calibration" (mesure rapide lancée depuis l'interface), "taches" (mesurées
    pendant de vraies tâches) ou "composants" (rien de mesuré)."""
    t = hardware_timings(gpu_name)
    saved = _read_saved()
    t.update({k: v for k, v in saved.items() if isinstance(v, (int, float))})
    if saved.get("calibrated_at"):
        t["source"] = "calibration"
        t["calibrated_at"] = saved["calibrated_at"]
    elif any(k in saved for k in MEASURED_KEYS):
        t["source"] = "taches"
    else:
        t["source"] = "composants"
    t["measured"] = t["source"] != "composants"
    return t


def save_timing(key: str, value: float) -> None:
    """Enregistre une vitesse mesurée (moyenne avec la précédente pour lisser)."""
    data = _read_saved()
    old = data.get(key)
    data[key] = value if old is None else 0.5 * old + 0.5 * value
    _write_saved(data)


def _write_saved(data: dict) -> None:
    data["engine_version"] = ENGINE_VERSION
    path = timings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def datagen_capacity(workers: int, timings: dict | None = None) -> float:
    """Puissance réelle de `workers` processus de génération, en cœurs P de ce PC.

    Le modèle des composants (hardware.capacity) est corrigé par la calibration si elle a eu lieu."""
    from .hardware import capacity

    t = timings or load_timings()
    return capacity(workers) * float(t.get("datagen_capacity_scale", 1.0))


def estimate(kind: str, params: dict, cuda: bool, gpu_name: str | None = None) -> float:
    """Durée estimée (en secondes) d'une tâche."""
    t = load_timings(gpu_name)
    if kind == "datagen":
        workers = max(1, int(params.get("workers") or max(1, (os.cpu_count() or 2) - 1)))
        work = int(params["deals"]) * int(params["worlds"]) * t["datagen_sec_per_deal_world"]
        if params.get("teacher") == "hybride":
            work *= 0.4  # le bot hybride est environ 2,5 fois plus rapide que le PIMC à mondes égaux
        return t["startup_sec"] + work / datagen_capacity(workers, t)
    if kind == "train":
        key = "train_sec_per_sample_epoch_cuda" if cuda and params.get("device") != "cpu" else "train_sec_per_sample_epoch_cpu"
        return t["startup_sec"] + int(params.get("samples", 0)) * int(params["epochs"]) * t[key]
    if kind == "selfplay":
        it = int(params["iterations"])
        workers = max(1, int(params.get("workers") or 1))
        cap = datagen_capacity(workers, t) if workers > 1 else 1.0
        overhead = t["selfplay_parallel_overhead"] if workers > 1 else 0.0
        per_deal = t["selfplay_play_sec_per_deal"] / cap + overhead + t["selfplay_update_sec_per_deal"]
        evals = it // max(1, int(params.get("eval_every", 10))) + 1
        eval_time = evals * int(params.get("eval_deals", 200)) * 4 * t["selfplay_eval_sec_per_deal"] / cap
        return t["startup_sec"] + (2.0 if workers > 1 else 0.0) + it * int(params["deals"]) * per_deal + eval_time
    if kind == "belief":
        workers = max(1, int(params.get("workers") or 1))
        gen = int(params.get("generate", 0)) * t["belief_gen_sec_per_deal"] / datagen_capacity(workers, t)
        key = "belief_train_sec_per_sample_epoch_cuda" if cuda else "belief_train_sec_per_sample_epoch_cpu"
        return t["startup_sec"] + gen + int(params.get("situations", 0)) * int(params["epochs"]) * t[key]
    if kind == "iterate":
        # Somme des étapes d'un tour : génération (professeur hybride), imitation, renforcement, duel.
        w = params.get("workers")
        gen = estimate("datagen", {"deals": params["deals"], "worlds": params["worlds"], "workers": w,
                                   "teacher": "hybride"}, cuda, gpu_name)
        imit = estimate("train", {"samples": int(params["deals"]) * 12, "epochs": params["epochs"]}, cuda, gpu_name)
        rl = estimate("selfplay", {"iterations": params["iterations"], "deals": 512, "workers": w, "eval_every": 10,
                                   "eval_deals": 200}, cuda, gpu_name)
        duel = int(params["duel"]) * 2 * 4 * t["selfplay_eval_sec_per_deal"]
        return (int(params["rounds"]) - int(params.get("skip") or 0)) * (gen + imit + rl + duel)
    if kind == "bidnet":
        # Par tour : donnes jouées par le réseau seul (~1,3 ms à la vitesse de référence),
        # apprentissage (~3,4 enchères par donne, 2 jeux de données), 2 duels de sélection.
        w = max(1, int(params.get("workers") or 1))
        speed = t["datagen_sec_per_deal_world"] / REFERENCE_TIMINGS["datagen_sec_per_deal_world"]
        per_deal = 0.0013 if params.get("play") != "hybride" else 0.035 * int(params.get("worlds") or 8)
        if params.get("partner") == "humain":
            per_deal = per_deal / 2 + 0.004  # deux places sur quatre jouées par des faux humains (Python)
        gen = int(params["deals"]) * per_deal * speed / datagen_capacity(w, t)
        fit = estimate("train", {"samples": int(params["deals"]) * 3.4 * 2, "epochs": params["epochs"]}, cuda, gpu_name)
        duels = 2 * int(params["duel"]) * 2 * 0.0014 * speed
        return (int(params["rounds"]) - int(params.get("skip") or 0)) * (gen + fit + duels)
    if kind == "calibrate":
        return 45.0
    raise ValueError(kind)


class Progress:
    """Écrit l'état d'une tâche dans un fichier JSON et surveille la demande d'arrêt."""

    def __init__(self, status_file: str | Path | None, stop_file: str | Path | None, kind: str) -> None:
        self.status_file = Path(status_file) if status_file else None
        self.stop_file = Path(stop_file) if stop_file else None
        self.kind = kind
        self.data: dict = {"kind": kind, "state": "running", "phase": "Démarrage…", "done": 0, "total": 0}
        # Reprise après une pause : le serveur passe l'état de la tâche arrêtée (variable
        # d'environnement BELOTA_REPRISE_ETAT). On continue son temps écoulé et ses courbes.
        before, self._base = 0.0, {}
        prev = os.environ.get("BELOTA_REPRISE_ETAT")
        if prev and Path(prev).exists():
            try:
                old = json.loads(Path(prev).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = {}
            before = float(old.get("elapsed") or 0)
            self.data["charts"] = old.get("charts") or {}
            for chart, c in self.data["charts"].items():
                for series, pts in c.get("series", {}).items():
                    if pts:
                        self._base[(chart, series)] = pts[-1][1]
        self.data["elapsed_before"] = round(before, 1)
        self.t0 = time.time() - before
        self._last_write = 0.0
        self.write(force=True)

    def minutes(self) -> float:
        """Temps écoulé depuis le début de la tâche (pauses non comprises), en minutes."""
        return round((time.time() - self.t0) / 60, 2)

    def update(self, phase: str | None = None, done: float | None = None, total: float | None = None,
               force: bool = False, **extra) -> None:
        if phase is not None:
            self.data["phase"] = phase
        if done is not None:
            self.data["done"] = done
        if total is not None:
            self.data["total"] = total
        self.data.update(extra)
        self.write(force)

    def write(self, force: bool = False) -> None:
        now = time.time()
        if not self.status_file or (not force and now - self._last_write < 0.5):
            return
        self._last_write = now
        d = self.data
        d["elapsed"] = round(now - self.t0, 1)
        done, total = d.get("done") or 0, d.get("total") or 0
        # Temps restant : d'après la vitesse depuis le début (ou depuis la reprise : `offset` est
        # l'avancement déjà acquis au démarrage, qu'il ne faut pas compter dans la vitesse).
        off = getattr(self, "offset", 0)
        d["eta"] = round(d["elapsed"] / (done - off) * (total - done), 1) if done > off and total else None
        d["pid"] = os.getpid()
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        # Sous Windows, remplacer un fichier échoue s'il est ouvert au même moment par un autre
        # programme (ici le serveur qui lit l'avancement) : on réessaie un peu plus tard.
        for attempt in range(40):
            try:
                tmp.replace(self.status_file)
                return
            except PermissionError:
                if not force and attempt >= 3:
                    return  # simple mise à jour : la suivante passera
                time.sleep(0.05)

    def point(self, chart: str, series: str, x: float, y: float, fmt: str = "num", x_label: str = "",
              cumulative: bool = False) -> None:
        """Ajoute un point à une courbe suivie pendant la tâche (affichée en direct dans le Laboratoire).

        fmt : « pct » (0 à 1, affiché en %), « pts » (points, avec signe), « int » (nombre entier) ou « num ».
        cumulative : y compte depuis le (re)démarrage ; après une reprise, on lui ajoute la dernière
        valeur d'avant la pause, pour que la courbe continue."""
        if cumulative:
            y = y + self._base.get((chart, series), 0)
        charts = self.data.setdefault("charts", {})
        c = charts.setdefault(chart, {"fmt": fmt, "x": x_label, "series": {}})
        pts = c["series"].setdefault(series, [])
        pts.append([x, round(float(y), 5)])
        if len(pts) > 600:  # au-delà, on garde un point sur deux (le fichier d'état reste petit)
            c["series"][series] = pts[::2]
        self.write()

    def should_stop(self) -> bool:
        return bool(self.stop_file and self.stop_file.exists())

    def finish(self, state: str = "done", **extra) -> None:
        self.data.update(extra)
        self.data["state"] = state
        self.write(force=True)

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0
