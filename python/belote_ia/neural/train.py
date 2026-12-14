"""Entraînement du réseau par imitation (apprentissage supervisé).

Le réseau apprend à prédire l'action choisie par le professeur (politique) et le résultat
final de la donne (valeur), à partir des données de datagen.py.

    python -m belote_ia.neural.train --epochs 15

Les courbes d'apprentissage sont écrites dans models/train_log.jsonl (une ligne par époque).
Une **époque** = un passage complet sur toutes les données.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .._moteur import FEATURE_SIZE
from . import models_dir, save_version
from .datagen import DATA_ROOT, DEFAULT_OUT
from .model import WITH_DERIVED, BeloteNet, masked_logits, net_inputs, save_model, widen


def load_dataset(data_dir: str | Path | list, derived: bool = False) -> dict[str, np.ndarray]:
    """Charge un ou plusieurs dossiers de données (tous les fichiers .npz qu'ils contiennent).
    derived : ne garder que les fichiers qui ont les entrées dérivées (« D », données générées
    depuis le 14 décembre), pour un réseau qui les utilise."""
    dirs = data_dir if isinstance(data_dir, list) else [data_dir]
    files = sorted(f for d in dirs for f in Path(d).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"aucune donnée dans {data_dir} (lancer d'abord neural.datagen)")
    parts = [np.load(f) for f in files]
    parts = [p for p in parts if len(p["action"])]
    if derived:
        parts = [p for p in parts if "D" in p.files]
        if not parts:
            raise FileNotFoundError("aucune donnée avec les entrées dérivées : relancer la génération")
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("X", "mask", "action", "value", "phase")}
    out["D"] = np.concatenate([p["D"] for p in parts]) if all("D" in p.files for p in parts) else None
    return out


def reprise_path(out: str | Path) -> Path:
    """Point de reprise d'un apprentissage par imitation : models/reprise/<nom>.pt."""
    out = Path(out)
    return out.parent / "reprise" / out.name


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def train(
    data_dir: str | Path = DEFAULT_OUT,
    out: str | Path | None = None,
    epochs: int = 15,
    batch: int = 1024,
    lr: float = 1e-3,
    value_weight: float = 0.5,
    val_frac: float = 0.05,
    hidden: int = 512,
    device: str | None = None,
    log_path: str | Path | None = None,
    seed: int = 0,
    progress=None,
    job=None,
    keep_version: bool = True,
    init: str | Path | None = None,
    resume: bool = False,
    derived: bool = False,
) -> dict:
    """job : objet jobs.Progress (barre de progression et arrêt depuis l'interface), facultatif.
    keep_version : garder une copie datée dans models/versions (non pour un « candidat »).
    init : réseau de départ (on continue son apprentissage au lieu de partir de zéro).
    resume : reprendre un apprentissage arrêté (fichier models/reprise/<nom>.pt, écrit à chaque époque).
    derived : réseau à entrées dérivées (530 entrées, GUIDE 6.15) ; un réseau de départ qui ne
    les a pas est élargi (`widen`). Un réseau de départ qui les a déjà les garde."""
    device = device or pick_device()
    out = Path(out) if out else models_dir() / "reseau.pt"
    log_path = Path(log_path) if log_path else out.with_name("train_log.jsonl")
    torch.manual_seed(seed)
    if init is not None:
        from .model import load_model

        model, _ = load_model(init, device)
        if derived:
            model = widen(model)
    else:
        model = BeloteNet(hidden, WITH_DERIVED if derived else FEATURE_SIZE).to(device)
    d = load_dataset(data_dir, derived=model.inputs != FEATURE_SIZE)
    n = len(d["action"])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    # Les entrées restent en float16 (comme sur le disque) : deux fois moins de mémoire, et
    # converties en float32 lot par lot (mêmes valeurs exactement).
    X = torch.from_numpy(np.ascontiguousarray(net_inputs(d["X"], d["D"], model.inputs), dtype=np.float16))
    M = torch.from_numpy(np.ascontiguousarray(d["mask"], dtype=bool))
    A = torch.from_numpy(d["action"].astype(np.int64))
    V = torch.from_numpy(d["value"].astype(np.float32))
    if device != "cpu":
        # Toutes les données sur la carte graphique d'un coup (si elles y tiennent) : on évite
        # d'envoyer chaque lot depuis la mémoire du PC, ce qui ralentissait l'imitation.
        try:
            X, M, A, V = X.to(device), M.to(device), A.to(device), V.to(device)
        except RuntimeError:  # pas assez de mémoire sur la carte : on garde l'ancienne méthode
            X, M, A, V = X.cpu(), M.cpu(), A.cpu(), V.cpu()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    steps_per_epoch = (len(tr_idx) + batch - 1) // batch

    def run(indices: np.ndarray, training: bool, ep: int = 0) -> tuple[float, float, float]:
        model.train(training)
        tot_p = tot_v = correct = 0.0
        count = 0
        order = rng.permutation(indices) if training else indices
        for step, i in enumerate(range(0, len(order), batch)):
            if training and job is not None and step % 20 == 0:
                job.update(done=(ep - 1) * steps_per_epoch + step, total=epochs * steps_per_epoch)
            b = torch.as_tensor(order[i:i + batch], device=X.device)
            x = X[b].to(device).float()
            m, a, v = M[b].to(device), A[b].to(device), V[b].to(device)
            with torch.set_grad_enabled(training):
                logits, value = model(x)
                logits = masked_logits(logits, m)
                loss_p = F.cross_entropy(logits, a)
                loss_v = F.mse_loss(value, v)
                loss = loss_p + value_weight * loss_v
                if training:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            k = len(b)
            tot_p += loss_p.item() * k
            tot_v += loss_v.item() * k
            correct += (logits.argmax(-1) == a).sum().item()
            count += k
        return tot_p / count, tot_v / count, correct / count

    log_path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    t0 = time.time()
    run_id = time.strftime("%Y-%m-%d %H:%M:%S")
    # Point de reprise : réseau, optimiseur et état du tirage, enregistrés à la fin de chaque époque
    # (quelques Mo, une fraction de seconde : négligeable devant une époque).
    # (dans un sous-dossier : il ne doit pas apparaître comme un réseau ni comme un bot)
    ckpt_path = reprise_path(out)
    first = 1
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        history, run_id, first = ck["history"], ck["run"], ck["epoch"] + 1
        if job is not None:  # (les courbes d'avant la pause sont reprises par jobs.Progress)
            job.update(phase=f"Reprise après l'époque {ck['epoch']}", force=True)
    if job is not None:
        job.update(phase=f"Apprentissage sur {len(tr_idx):,} décisions ({device})".replace(",", " "), force=True)
    for ep in range(first, epochs + 1):
        if job is not None and job.should_stop():
            break
        tp, tv, ta = run(tr_idx, True, ep)
        vp, vv, va = run(val_idx, False)
        sched.step()
        row = {
            "kind": "imitation", "run": run_id, "epoch": ep, "time": round(time.time() - t0, 1), "samples": int(len(tr_idx)),
            "train_policy_loss": tp, "train_value_loss": tv, "train_accuracy": ta,
            "val_policy_loss": vp, "val_value_loss": vv, "val_accuracy": va,
        }
        history.append(row)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if progress:
            progress(row)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": rng.bit_generator.state, "history": history, "run": run_id, "epoch": ep}, ckpt_path)
        if job is not None:
            if hasattr(job, "point"):
                job.point("Précision (validation)", "précision", ep, va, fmt="pct", x_label="époque")
            job.update(phase=f"Époque {ep}/{epochs} · précision {va:.1%}", done=ep * steps_per_epoch,
                       total=epochs * steps_per_epoch, force=True)
    if not history:
        raise RuntimeError("arrêt avant la fin de la première époque : aucun réseau enregistré")
    if len(history) and history[-1]["epoch"] == epochs:
        ckpt_path.unlink(missing_ok=True)  # apprentissage complet : plus besoin du point de reprise
    save_model(model.cpu(), out, {"kind": "imitation", "samples": int(n), "epochs": epochs,
                                   "val_accuracy": history[-1]["val_accuracy"]})
    version = save_version(out, "reseau") if keep_version else None
    from .jobs import save_timing

    key = "train_sec_per_sample_epoch_cuda" if device == "cuda" else "train_sec_per_sample_epoch_cpu"
    save_timing(key, (time.time() - t0) / (len(tr_idx) * len(history)))
    return {"model": str(out), "version": str(version), "history": history, "device": device}


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner le réseau par imitation du bot PIMC")
    parser.add_argument("--data", default=None, help="dossier(s) de données, séparés par des virgules")
    parser.add_argument("--dataset", default="imitation", help="nom(s) de jeux de données (data/neural/<nom>), séparés par des virgules")
    parser.add_argument("--out", default=None)
    parser.add_argument("--name", default=None, help="nom du réseau (models/<nom>.pt), par défaut « reseau »")
    parser.add_argument("--hidden", type=int, default=512, help="neurones par couche cachée")
    parser.add_argument("--status", default=None)
    parser.add_argument("--stop-file", default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default=None, help="cuda ou cpu (par défaut : cuda si disponible)")
    parser.add_argument("--reprendre", action="store_true", help="reprendre un apprentissage arrêté")
    parser.add_argument("--derivees", action="store_true", help="réseau à entrées dérivées (530 entrées, GUIDE 6.15)")
    args = parser.parse_args()

    def show(r: dict) -> None:
        print(f"  époque {r['epoch']:>3} · précision {r['val_accuracy']:.1%} · "
              f"erreur politique {r['val_policy_loss']:.3f} · erreur valeur {r['val_value_loss']:.3f} · {r['time']:.0f} s")

    from .jobs import Progress

    data = [Path(x) for x in args.data.split(",")] if args.data else [DATA_ROOT / x for x in args.dataset.split(",")]
    out = Path(args.out) if args.out else models_dir() / f"{args.name or 'reseau'}.pt"
    job = Progress(args.status, args.stop_file, "train")
    job.update(phase="Chargement des données…", force=True)
    print(f"Appareil : {args.device or pick_device()}")
    try:
        res = train(data, out, args.epochs, args.batch, args.lr, hidden=args.hidden, device=args.device,
                    progress=show, job=job, resume=args.reprendre, derived=args.derivees)
    except Exception as e:
        job.finish("error", phase=f"Erreur : {e}")
        raise
    ck = reprise_path(res["model"])
    job.finish("stopped" if job.should_stop() and ck.exists() else "done", resumable=ck.exists(),
               phase=f"Réseau enregistré : {Path(res['model']).name} · précision {res['history'][-1]['val_accuracy']:.1%}")
    print(f"Réseau enregistré : {res['model']} (copie datée : {res['version']})")


if __name__ == "__main__":
    main()
