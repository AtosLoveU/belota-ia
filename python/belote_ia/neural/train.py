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

from . import models_dir, save_version
from .datagen import DEFAULT_OUT
from .model import BeloteNet, masked_logits, save_model


def load_dataset(data_dir: str | Path) -> dict[str, np.ndarray]:
    files = sorted(Path(data_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"aucune donnée dans {data_dir} (lancer d'abord neural.datagen)")
    parts = [np.load(f) for f in files]
    parts = [p for p in parts if len(p["action"])]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("X", "mask", "action", "value", "phase")}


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
) -> dict:
    device = device or pick_device()
    out = Path(out) if out else models_dir() / "reseau.pt"
    log_path = Path(log_path) if log_path else out.with_name("train_log.jsonl")
    torch.manual_seed(seed)
    d = load_dataset(data_dir)
    n = len(d["action"])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, int(n * val_frac))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    X = torch.tensor(d["X"], dtype=torch.float32)
    M = torch.tensor(d["mask"], dtype=torch.bool)
    A = torch.tensor(d["action"], dtype=torch.long)
    V = torch.tensor(d["value"], dtype=torch.float32)

    model = BeloteNet(hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    def run(indices: np.ndarray, training: bool) -> tuple[float, float, float]:
        model.train(training)
        tot_p = tot_v = correct = 0.0
        count = 0
        order = rng.permutation(indices) if training else indices
        for i in range(0, len(order), batch):
            b = torch.as_tensor(order[i:i + batch])
            x, m, a, v = X[b].to(device), M[b].to(device), A[b].to(device), V[b].to(device)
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
    for ep in range(1, epochs + 1):
        tp, tv, ta = run(tr_idx, True)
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
    save_model(model.cpu(), out, {"kind": "imitation", "samples": int(n), "epochs": epochs,
                                   "val_accuracy": history[-1]["val_accuracy"]})
    version = save_version(out, "reseau")
    return {"model": str(out), "version": str(version), "history": history, "device": device}


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner le réseau par imitation du bot PIMC")
    parser.add_argument("--data", default=str(DEFAULT_OUT))
    parser.add_argument("--out", default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default=None, help="cuda ou cpu (par défaut : cuda si disponible)")
    args = parser.parse_args()

    def show(r: dict) -> None:
        print(f"  époque {r['epoch']:>3} · précision {r['val_accuracy']:.1%} · "
              f"erreur politique {r['val_policy_loss']:.3f} · erreur valeur {r['val_value_loss']:.3f} · {r['time']:.0f} s")

    print(f"Appareil : {args.device or pick_device()}")
    res = train(args.data, args.out, args.epochs, args.batch, args.lr, device=args.device, progress=show)
    print(f"Réseau enregistré : {res['model']} (copie datée : {res['version']})")


if __name__ == "__main__":
    main()
