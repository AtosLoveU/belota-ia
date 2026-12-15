"""Lancer, suivre et arrêter les entraînements depuis l'interface web.

Chaque tâche (génération de données, imitation, renforcement) tourne dans un **processus
séparé** : exactement la même commande que dans le terminal, avec deux options en plus :
- `--status` : le fichier où la tâche écrit son avancement (lu par l'interface) ;
- `--stop-file` : le fichier dont la présence lui demande de s'arrêter proprement.

Ainsi, le serveur web reste fluide, et une tâche lancée depuis l'interface se comporte comme
une tâche lancée à la main. Une seule tâche à la fois.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from ..agents import refresh_bots
from ..neural import (
    model_label,
    models_dir,
    torch_available,
    version_label,
    versions_dir,
)
from ..neural.datagen import DATA_ROOT
from ..neural.hardware import cpu_info, describe
from ..neural.jobs import datagen_capacity, estimate, jobs_dir, load_timings

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
MODULES = {
    "datagen": "belote_ia.neural.datagen",
    "train": "belote_ia.neural.train",
    "selfplay": "belote_ia.neural.selfplay",
    "calibrate": "belote_ia.neural.calibrate",
    "belief": "belote_ia.neural.belief",
    "iterate": "belote_ia.neural.iterate",
    "bidnet": "belote_ia.neural.bidnet",
}
LABELS = {"datagen": "Génération des données", "train": "Imitation", "selfplay": "Renforcement",
          "calibrate": "Mesure de la vitesse du PC", "belief": "Réseau de croyance",
          "iterate": "Itération experte", "bidnet": "Réseau de prise"}

_gpu_cache: dict | None = None
_count_cache: dict[tuple[str, float], tuple[int, int]] = {}


def gpu_info() -> dict:
    """Carte graphique utilisable par PyTorch (calculé une seule fois : charger PyTorch prend du temps)."""
    global _gpu_cache
    if _gpu_cache is None:
        info = {"torch": torch_available(), "cuda": False, "gpu": None, "torch_version": None}
        if info["torch"]:
            try:
                import torch

                info["torch_version"] = torch.__version__
                info["cuda"] = bool(torch.cuda.is_available())
                if info["cuda"]:
                    info["gpu"] = torch.cuda.get_device_name(0)
            except Exception as e:  # PyTorch mal installé : on l'indique sans planter
                info["error"] = str(e)
        _gpu_cache = info
    return _gpu_cache


def _count_rows(path: Path, mtime: float | None = None) -> tuple[int, int]:
    """(décisions pour l'imitation, situations avec les vraies mains pour le réseau de croyance)."""
    key = (str(path), mtime if mtime is not None else path.stat().st_mtime)
    if key not in _count_cache:
        import numpy as np

        try:
            with np.load(path) as z:
                dec = int(z["action"].shape[0]) if "action" in z.files else 0
                sit = int(z["owner"].shape[0]) if "owner" in z.files else 0
                _count_cache[key] = (dec, sit)
        except Exception:
            _count_cache[key] = (0, 0)
    return _count_cache[key]


_dir_cache: dict[str, tuple[tuple, dict]] = {}


def _dataset_summary(d: Path) -> dict | None:
    """Résumé d'un jeu de données, recalculé seulement quand le dossier change.

    Un dossier peut contenir des milliers de paquets : on ne les relit pas (ni même leur date) à
    chaque rafraîchissement de la page. On lit le contenu du dossier en une seule fois (os.scandir,
    qui donne aussi les dates sous Windows) et on garde le résultat tant que le dossier n'a pas
    changé (même nombre de paquets, même date du plus récent)."""
    entries = [e for e in os.scandir(d) if e.name.endswith(".npz") and e.is_file()]
    if not entries:
        return None
    newest = max(e.stat().st_mtime for e in entries)
    key = (len(entries), newest)
    cached = _dir_cache.get(str(d))
    if cached and cached[0] == key:
        return cached[1]
    counts = [_count_rows(Path(e.path), e.stat().st_mtime) for e in entries]
    res = {
        "name": d.name,
        "files": len(entries),
        # décisions du PIMC (imitation) ; situations avec les vraies mains (croyance)
        "decisions": sum(c[0] for c in counts),
        "situations": sum(c[1] for c in counts),
        "updated": time.strftime("%d/%m/%Y %H:%M", time.localtime(newest)),
    }
    _dir_cache[str(d)] = (key, res)
    return res


def list_datasets() -> list[dict]:
    out = []
    if DATA_ROOT.exists():
        for d in sorted(p for p in DATA_ROOT.iterdir() if p.is_dir()):
            try:
                res = _dataset_summary(d)
            except OSError:
                # (Windows peut refuser momentanément, sous forte charge : on garde l'ancien résumé)
                res = _dir_cache.get(str(d), (None, None))[1]
            if res:
                out.append(res)
    return out


def list_models() -> tuple[list[dict], list[dict]]:
    def info(p: Path, label: str) -> dict:
        return {"stem": p.stem, "label": label, "size_kb": round(p.stat().st_size / 1024),
                "updated": time.strftime("%d/%m/%Y %H:%M", time.localtime(p.stat().st_mtime))}

    models = [info(p, model_label(p.stem)) for p in sorted(models_dir().glob("*.pt"))] if models_dir().exists() else []
    # Réseaux de croyance (dossier models/croyance) : ils ne jouent pas, ils aident le PIMC.
    bdir = models_dir() / "croyance"
    for p in sorted(bdir.glob("*.pt")) if bdir.exists() else []:
        m = info(p, f"Réseau de croyance « {p.stem} »")
        m["belief"] = True
        models.append(m)
    versions = [info(p, version_label(p.stem)) for p in sorted(versions_dir().glob("*.pt"), reverse=True)] \
        if versions_dir().exists() else []
    return models, versions


def delete_item(kind: str, name: str, running_job: dict | None = None) -> str:
    """Supprime un réseau (« model »), une version datée (« version ») ou un jeu de données (« dataset »).

    Refusé pendant une tâche, pour ne pas retirer un fichier qu'elle est en train d'utiliser."""
    if running_job:
        raise ValueError("impossible pendant une tâche en cours")
    if not NAME_RE.match(name or ""):
        raise ValueError("nom invalide")
    if kind == "model":
        path = models_dir() / f"{name}.pt"
    elif kind == "version":
        path = versions_dir() / f"{name}.pt"
    elif kind == "belief":
        path = models_dir() / "croyance" / f"{name}.pt"
    elif kind == "dataset":
        path = DATA_ROOT / name
    else:
        raise ValueError(f"type inconnu : {kind}")
    if not path.exists():
        raise ValueError("introuvable (déjà supprimé ?)")
    if path.is_dir():
        for f in path.glob("*.npz"):
            f.unlink()
        if not any(path.iterdir()):
            path.rmdir()
    else:
        path.unlink()
        path.with_suffix(".bin").unlink(missing_ok=True)  # copie pour le moteur Rust
    if kind in ("model", "belief"):
        refresh_bots()  # le bot correspondant disparaît des listes
    return str(path)


def _num(params: dict, key: str, lo: float, hi: float, cast=int):
    try:
        v = cast(params[key])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"paramètre manquant ou invalide : {key}") from e
    if not lo <= v <= hi:
        raise ValueError(f"{key} doit être entre {lo} et {hi}")
    return v


def _name(params: dict, key: str, default: str) -> str:
    v = str(params.get(key) or default)
    if not NAME_RE.match(v):
        raise ValueError(f"nom invalide « {v} » : lettres, chiffres, - et _ uniquement")
    return v


def build_command(kind: str, p: dict) -> tuple[list[str], dict]:
    """Vérifie les paramètres et construit la ligne de commande. Renvoie (arguments, paramètres retenus)."""
    cpu = os.cpu_count() or 2
    if kind == "datagen":
        q = {
            "deals": _num(p, "deals", 10, 2_000_000),
            "workers": _num(p, "workers", 1, cpu),
            "worlds": _num(p, "worlds", 2, 256),
            "dataset": _name(p, "dataset", "imitation"),
            "teacher": "hybride" if p.get("teacher") == "hybride" else "pimc",
        }
        args = ["--deals", q["deals"], "--workers", q["workers"], "--worlds", q["worlds"], "--dataset", q["dataset"],
                "--professeur", q["teacher"]]
    elif kind == "train":
        names = [n for n in (p.get("datasets") or []) if NAME_RE.match(str(n))]
        known = {d["name"]: d for d in list_datasets() if d["decisions"]}
        names = [n for n in names if n in known]
        if not names:
            raise ValueError("choisir au moins un jeu de données existant")
        q = {
            "datasets": names,
            "epochs": _num(p, "epochs", 1, 500),
            "batch": _num(p, "batch", 64, 16384),
            "lr": _num(p, "lr", 1e-5, 0.1, float),
            "hidden": _num(p, "hidden", 64, 4096),
            "device": p.get("device") if p.get("device") in ("cuda", "cpu") else "auto",
            "name": _name(p, "name", "reseau"),
            "samples": sum(known[n]["decisions"] for n in names),
        }
        args = ["--dataset", ",".join(names), "--epochs", q["epochs"], "--batch", q["batch"], "--lr", q["lr"],
                "--hidden", q["hidden"], "--name", q["name"]]
        if p.get("resume"):
            q["resume"] = True
            args.append("--reprendre")
        if q["device"] != "auto":
            args += ["--device", q["device"]]
    elif kind == "belief":
        known = {d["name"]: d for d in list_datasets() if d["situations"]}
        names = [n for n in (p.get("datasets") or []) if NAME_RE.match(str(n)) and n in known]
        q = {
            "generate": _num(p, "generate", 0, 2_000_000),
            "workers": _num(p, "workers", 1, cpu) if p.get("workers") else max(1, cpu - 1),
            "datasets": names,
            "epochs": _num(p, "epochs", 1, 200),
            "hidden": _num(p, "hidden", 32, 4096),
        }
        if not q["generate"] and not names:
            raise ValueError("générer des donnes ou choisir au moins un jeu de données avec les vraies mains")
        # Les donnes générées vont dans « croyance » ; on apprend sur ce jeu et ceux cochés.
        sets = (["croyance"] if q["generate"] or "croyance" in names else []) + [n for n in names if n != "croyance"]
        q["situations"] = sum(known[n]["situations"] for n in sets if n in known) + q["generate"] * 24
        args = ["--generer", q["generate"], "--workers", q["workers"], "--dataset", ",".join(sets),
                "--epochs", q["epochs"], "--hidden", q["hidden"]]
    elif kind == "selfplay":
        start = str(p.get("start") or "")
        start_path = None
        if start and start != "(nouveau)":
            cand = [models_dir() / f"{start}.pt", versions_dir() / f"{start}.pt"]
            start_path = next((c for c in cand if c.exists()), None)
            if start_path is None:
                raise ValueError(f"réseau de départ introuvable : {start}")
        q = {
            "start": start or "(nouveau)",
            "iterations": _num(p, "iterations", 1, 100_000),
            "deals": _num(p, "deals", 32, 8192),
            "human_partner": _num(p, "human_partner", 0, 1, float),
            "lr": _num(p, "lr", 1e-6, 0.01, float),
            "entropy": _num(p, "entropy", 0, 0.2, float),
            "eval_every": _num(p, "eval_every", 1, 10_000),
            "eval_deals": _num(p, "eval_deals", 10, 5000),
            "workers": _num(p, "workers", 1, cpu) if p.get("workers") else max(1, cpu - 1),
            "snapshots": _num(p, "snapshots", 0, 1, float) if p.get("snapshots") is not None else 0.4,
            "strong": _num(p, "strong", 0, 1, float) if p.get("strong") is not None else 0.0,
            "name": _name(p, "name", "reseau_rl"),
        }
        args = ["--iterations", q["iterations"], "--deals", q["deals"], "--human-partner", q["human_partner"],
                "--lr", q["lr"], "--entropy", q["entropy"], "--eval-every", q["eval_every"],
                "--eval-deals", q["eval_deals"], "--workers", q["workers"], "--snapshots", q["snapshots"], "--strong", q["strong"],
                "--name", q["name"]]
        if start_path is not None:
            args += ["--start", str(start_path)]
        else:
            args += ["--start", str(jobs_dir() / "aucun.pt")]  # fichier absent : on part d'un réseau neuf
    elif kind == "iterate":
        q = {
            "rounds": _num(p, "rounds", 1, 50),
            "deals": _num(p, "deals", 100, 1_000_000),
            "worlds": _num(p, "worlds", 4, 128),
            "epochs": _num(p, "epochs", 1, 200),
            "iterations": _num(p, "iterations", 0, 100_000),
            "duel": _num(p, "duel", 100, 50_000),
            "workers": _num(p, "workers", 1, cpu) if p.get("workers") else max(1, cpu - 1),
        }
        args = ["--tours", q["rounds"], "--donnes", q["deals"], "--mondes", q["worlds"], "--epochs", q["epochs"],
                "--iterations", q["iterations"], "--duel", q["duel"], "--workers", q["workers"]]
        if p.get("size"):
            q["size"] = _num(p, "size", 128, 2048)
            args += ["--taille", q["size"]]
        # (toujours transmis : sans l'option, le programme choisit « hybride » par défaut)
        q["selection"] = "reseau" if p.get("selection") == "reseau" else "hybride"
        args += ["--selection", q["selection"]]
        if p.get("derived"):
            q["derived"] = True
            args.append("--derivees")
        if p.get("resume"):
            q["resume"] = True
            args.append("--reprendre")
        if p.get("skip"):
            q["skip"] = int(p["skip"])
            args += ["--deja", q["skip"]]
    elif kind == "bidnet":
        q = {
            "rounds": _num(p, "rounds", 1, 50),
            "deals": _num(p, "deals", 1000, 5_000_000),
            "epochs": _num(p, "epochs", 1, 200),
            "duel": _num(p, "duel", 500, 200_000),
            "play": "hybride" if p.get("play") == "hybride" else "reseau",
            "partner": p.get("partner") if p.get("partner") in ("humain", "tous") else "bot",
            "worlds": _num(p, "worlds", 2, 64) if p.get("worlds") else 8,
            "workers": _num(p, "workers", 1, cpu) if p.get("workers") else max(1, cpu - 1),
        }
        args = ["--tours", q["rounds"], "--donnes", q["deals"], "--epochs", q["epochs"], "--duel", q["duel"],
                "--jeu", q["play"], "--mondes", q["worlds"], "--partenaire", q["partner"], "--workers", q["workers"]]
        if p.get("rules") == "belote.com":
            q["rules"] = "belote.com"
            args += ["--regles", "belote.com"]
        if p.get("resume"):
            q["resume"] = True
            args.append("--reprendre")
        if p.get("skip"):
            q["skip"] = int(p["skip"])
            args += ["--deja", q["skip"]]
    elif kind == "calibrate":
        q, args = {}, []
    else:
        raise ValueError(f"tâche inconnue : {kind}")
    return [str(a) for a in args], q


def timings_summary(gpu_name: str | None) -> dict:
    """Sur quoi reposent les durées estimées (affiché dans l'interface)."""
    t = load_timings(gpu_name)
    workers = max(1, (os.cpu_count() or 2) - 1)
    return {
        "source": t["source"],
        "calibrated_at": t.get("calibrated_at"),
        "speed": t.get("calib_speed"),
        "workers": workers,
        "capacity": round(datagen_capacity(workers, t), 1),
    }


def kill_tree(proc: subprocess.Popen) -> None:
    """Arrête un processus et tous ceux qu'il a lancés (processus de calcul)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            import signal

            os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        proc.terminate()


def resume_params(kind: str, q: dict, st: dict) -> dict | None:
    """Réglages pour reprendre une tâche arrêtée là où elle en était (None : pas de reprise possible)."""
    if st.get("state") != "stopped" or not q:
        return None
    p = dict(q)
    if kind == "datagen":
        left = int(q["deals"]) - int(st.get("done") or 0)
        if left < 10:
            return None
        p["deals"] = left  # même jeu de données : les nouvelles donnes s'ajoutent aux anciennes
    elif kind == "train":
        if not st.get("resumable"):
            return None
        p["resume"] = True
    elif kind == "selfplay":
        left = int(q["iterations"]) - int(st.get("done") or 0)
        if left < 1:
            return None
        p["iterations"], p["start"] = left, q["name"]  # on repart du réseau enregistré à l'arrêt
    elif kind in ("iterate", "bidnet"):
        done = int(st.get("rounds_done") or 0)
        if int(q["rounds"]) - done < 1:
            return None
        p["skip"] = done     # tours déjà faits : la numérotation continue (tour 2/3…)
        p["resume"] = True  # le tour interrompu continue sa génération là où elle en était
    else:
        return None
    p["_reprise"] = True  # le temps écoulé et les courbes de la tâche arrêtée continuent
    return {"kind": kind, "params": p}


class TrainingRunner:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.kind: str | None = None
        self.params: dict | None = None
        self.estimate: float | None = None
        self.started: float | None = None
        self._refreshed = True

    @property
    def status_file(self) -> Path:
        return jobs_dir() / "status.json"

    @property
    def stop_file(self) -> Path:
        return jobs_dir() / "stop"

    @property
    def log_file(self) -> Path:
        return jobs_dir() / "derniere_tache.log"

    @property
    def last_job_file(self) -> Path:
        """Type et réglages de la dernière tâche (pour la reprendre, même après un redémarrage du serveur)."""
        return jobs_dir() / "derniere_tache.json"

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def estimate_for(self, kind: str, params: dict) -> float:
        _, q = build_command(kind, params)
        g = gpu_info()
        return estimate(kind, q, g["cuda"], g["gpu"])

    def start(self, kind: str, params: dict) -> None:
        if self.running():
            raise ValueError("une tâche est déjà en cours")
        if kind in ("train", "selfplay", "belief", "iterate", "bidnet") and not torch_available():
            raise ValueError("PyTorch n'est pas installé (voir le guide)")
        args, q = build_command(kind, params)
        jobs_dir().mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        # Reprise : l'état de la tâche arrêtée (temps écoulé, courbes) est passé à la nouvelle.
        prev = jobs_dir() / "reprise_etat.json"
        prev.unlink(missing_ok=True)
        if params.get("_reprise") and self.status_file.exists():
            with contextlib.suppress(OSError):
                prev.write_text(self.status_file.read_text(encoding="utf-8"), encoding="utf-8")
                env["BELOTA_REPRISE_ETAT"] = str(prev)
        for f in (self.stop_file, self.status_file):
            f.unlink(missing_ok=True)
        log = open(self.log_file, "w", encoding="utf-8")
        # Groupe de processus à part : « Forcer l'arrêt » peut ainsi arrêter la tâche ET les
        # processus de calcul qu'elle a lancés.
        extra = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})
        self.proc = subprocess.Popen(
            [sys.executable, "-m", MODULES[kind], *args, "--status", str(self.status_file), "--stop-file", str(self.stop_file)],
            stdout=log, stderr=subprocess.STDOUT, cwd=os.getcwd(), env=env, **extra,
        )
        self.kind, self.params = kind, q
        g = gpu_info()
        self.estimate = estimate(kind, q, g["cuda"], g["gpu"])
        with contextlib.suppress(OSError):
            self.last_job_file.write_text(json.dumps({"kind": kind, "params": q, "estimate": self.estimate},
                                                     ensure_ascii=False), encoding="utf-8")
        self.started = time.time()
        self._refreshed = False

    def stop(self, force: bool = False) -> None:
        if not self.running():
            return
        if force:
            kill_tree(self.proc)
        else:
            self.stop_file.parent.mkdir(parents=True, exist_ok=True)
            self.stop_file.touch()

    def status(self) -> dict | None:
        if self.proc is None:
            # Serveur redémarré : on montre quand même la dernière tâche terminée ou arrêtée
            # (pour ses courbes et pour pouvoir la reprendre).
            try:
                st = json.loads(self.status_file.read_text(encoding="utf-8"))
                last = json.loads(self.last_job_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            if st.get("state") not in ("done", "stopped", "error") or last.get("kind") != st.get("kind"):
                return None
            st.update({"kind": last["kind"], "label": LABELS.get(last["kind"], last["kind"]), "params": last["params"],
                       "estimate": last.get("estimate"), "running": False, "since": st.get("elapsed", 0)})
            st["resume"] = resume_params(last["kind"], last["params"], st)
            return st
        try:
            st = json.loads(self.status_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st = {"phase": "Démarrage…", "done": 0, "total": 0, "state": "running"}
        code = self.proc.poll()
        st.update({"kind": self.kind, "label": LABELS.get(self.kind, self.kind), "params": self.params,
                   "estimate": self.estimate, "running": code is None,
                   "since": round(time.time() - (self.started or 0) + float(st.get("elapsed_before") or 0), 1)})
        if code is not None:
            if st.get("state") == "running":
                st["state"] = "error" if code != 0 else "done"
            if st["state"] == "error" or code != 0:
                try:
                    st["log_tail"] = self.log_file.read_text(encoding="utf-8", errors="replace")[-1500:]
                except OSError:
                    pass
            if not self._refreshed:
                refresh_bots()  # le nouveau réseau devient disponible comme bot
                self._refreshed = True
            st["resume"] = resume_params(self.kind, self.params, st)
        return st

    def delete(self, kind: str, name: str) -> str:
        return delete_item(kind, name, self.status() if self.running() else None)

    def overview(self) -> dict:
        models, versions = list_models()
        g = gpu_info()
        from .. import _moteur

        debug_build = bool(getattr(_moteur, "DEBUG_BUILD", False))
        return {
            "engine_debug": debug_build,
            **g,
            "cpu_count": os.cpu_count() or 2,
            "models": models,
            "versions": versions,
            "datasets": list_datasets(),
            "cpu": describe(),
            "cpu_known": cpu_info()["known"],
            "p_cores": cpu_info()["p_cores"],
            "e_cores": cpu_info()["e_cores"],
            "timings": timings_summary(g["gpu"]),
            "job": self.status(),
        }
