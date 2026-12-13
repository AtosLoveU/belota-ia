"""Réseau de croyance : apprendre qui a probablement chaque carte cachée (phase 6.2).

Le bot PIMC imagine des répartitions des cartes cachées (des « mondes »). Jusqu'ici, il les
tire au hasard parmi celles qui respectent les déductions certaines (un joueur qui n'a pas
fourni n'a plus de la couleur, etc.). Mais un joueur raisonne aussi avec des indices : celui
qui a pris à pique a sûrement le valet ou le 9 de pique ; celui qui a défaussé un As n'en a
sans doute plus d'autre dans la couleur…

Le réseau de croyance apprend ces indices à partir des données générées (datagen.py), où l'on
connaît les vraies mains : pour chaque décision enregistrée, on sait qui avait chaque carte
cachée. Il donne, pour chaque carte, la probabilité que chacun des trois autres joueurs l'ait.
Le PIMC s'en sert ensuite pour tirer des mondes plus réalistes (moteur Rust, pimc.rs).

    python -m belote_ia.neural.belief --dataset imitation
(écrit models/croyance/croyance.pt et sa copie pour le moteur, croyance.bin)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import models_dir
from .datagen import DATA_ROOT
from .model import BeliefNet, save_model


def belief_dir() -> Path:
    """Les réseaux de croyance ont leur propre dossier (ils ne jouent pas : ce ne sont pas des bots)."""
    return models_dir() / "croyance"


def load_beliefs(dirs: list[Path]) -> dict[str, np.ndarray]:
    """Entrées et « vrais propriétaires » des cartes, des fichiers qui les contiennent."""
    files = sorted(f for d in dirs for f in Path(d).glob("*.npz"))
    xs, owners, skipped = [], [], 0
    for f in files:
        with np.load(f) as z:
            if "owner" not in z.files:
                skipped += 1
                continue
            if len(z["owner"]):
                xs.append(z["X"])
                owners.append(z["owner"])
    if not xs:
        raise FileNotFoundError(
            "aucune donnée avec les vraies mains : il faut générer de nouvelles données "
            "(les fichiers créés avant la phase 6 ne les contiennent pas)")
    if skipped:
        print(f"{skipped} fichier(s) ancien(s) sans les vraies mains, ignoré(s)")
    return {"X": np.concatenate(xs), "owner": np.concatenate(owners)}


def _gen_task(args: tuple[int, int, str]) -> int:
    """Joue `n` donnes entre faux humains et enregistre toutes les situations du jeu de la carte."""
    import random

    from .._moteur import DECLARE_YES, FEATURE_SIZE, Deal
    from ..agents import make_bot
    from .datagen import owners
    from .workers import HUMAN_LIKE

    seed, n, path = args
    rng = random.Random(seed)
    xs, os_ = [], []
    for _ in range(n):
        agents = [make_bot(rng.choice(HUMAN_LIKE), rng.getrandbits(32)) for _ in range(4)]
        deal = Deal.from_seed(rng.getrandbits(64), rng.randrange(4))
        while (seat := deal.current_player()) is not None:
            obs = deal.observation(seat, "bytes")
            if obs["phase"] == "jeu" and DECLARE_YES not in obs["legal_actions"]:
                xs.append(np.frombuffer(obs["features"], dtype=np.float32).astype(np.float16))
                os_.append(owners(deal, seat, obs["suit_perm"]))
            deal.apply(agents[seat].choose(obs))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=np.stack(xs) if xs else np.zeros((0, FEATURE_SIZE), np.float16),
                        owner=np.stack(os_) if os_ else np.zeros((0, 32), np.int8))
    return len(xs)


def generate_beliefs(n_deals: int, out_dir: Path, workers: int = 1, seed: int | None = None, job=None) -> int:
    """Données pour le réseau de croyance, sans le PIMC (très rapide) : des faux humains jouent,
    et chaque situation du jeu de la carte est enregistrée avec les vraies mains."""
    import os
    import random
    from concurrent.futures import ProcessPoolExecutor

    from .workers import single_thread_children

    rng = random.Random(seed)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    per = 500
    tasks = [(rng.getrandbits(32), min(per, n_deals - i), str(out_dir / f"croyance-{stamp}-{k:04d}.npz"))
             for k, i in enumerate(range(0, n_deals, per))]
    workers = max(1, min(workers or (os.cpu_count() or 2) - 1, len(tasks)))
    total = 0
    if job is not None:
        job.update(phase=f"Donnes jouées par les faux humains ({workers} cœurs)", done=0, total=len(tasks), force=True)
    if workers == 1:
        results = map(_gen_task, tasks)
    else:
        single_thread_children()
        pool = ProcessPoolExecutor(workers)
        results = pool.map(_gen_task, tasks)
    for k, n in enumerate(results, 1):
        total += n
        if job is not None:
            job.update(done=k, total=len(tasks))
    if workers > 1:
        pool.shutdown()
    return total


def train_belief(
    data_dirs: list[Path],
    out: Path | None = None,
    epochs: int = 10,
    batch: int = 1024,
    lr: float = 1e-3,
    hidden: int = 256,
    device: str | None = None,
    seed: int = 0,
    progress=None,
    job=None,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = out or belief_dir() / "croyance.pt"
    torch.manual_seed(seed)
    d = load_beliefs(data_dirs)
    n = len(d["owner"])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = max(1, n // 20)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    X = torch.from_numpy(np.ascontiguousarray(d["X"], dtype=np.float16))
    Y = torch.from_numpy(d["owner"].astype(np.int64))  # -1 = carte non cachée (ignorée)
    if device != "cpu":
        try:
            X, Y = X.to(device), Y.to(device)
        except RuntimeError:
            X, Y = X.cpu(), Y.cpu()
    model = BeliefNet(hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    steps = (len(tr_idx) + batch - 1) // batch

    def run(indices: np.ndarray, training: bool, ep: int = 0) -> tuple[float, float]:
        model.train(training)
        tot_loss = correct = count = 0.0
        order = rng.permutation(indices) if training else indices
        for step, i in enumerate(range(0, len(order), batch)):
            if training and job is not None and step % 20 == 0:
                job.update(done=(ep - 1) * steps + step, total=epochs * steps)
            b = torch.as_tensor(order[i:i + batch], device=X.device)
            x = X[b].to(device).float()
            y = Y[b].to(device).reshape(-1)
            with torch.set_grad_enabled(training):
                logits = model(x).reshape(-1, 3)
                loss = F.cross_entropy(logits, y, ignore_index=-1)
                if training:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            hidden_cards = int((y >= 0).sum())
            tot_loss += loss.item() * hidden_cards
            correct += int(((logits.argmax(-1) == y) & (y >= 0)).sum())
            count += hidden_cards
        return tot_loss / max(1, count), correct / max(1, count)

    history = []
    t0 = time.time()
    run_id = time.strftime("%Y-%m-%d %H:%M:%S")
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_name("train_log.jsonl")
    if job is not None:
        job.update(phase=f"Apprentissage sur {len(tr_idx):,} situations ({device})".replace(",", " "), force=True)
    for ep in range(1, epochs + 1):
        if job is not None and job.should_stop():
            break
        tl, ta = run(tr_idx, True, ep)
        vl, va = run(val_idx, False)
        sched.step()
        row = {"kind": "croyance", "run": run_id, "epoch": ep, "time": round(time.time() - t0, 1), "samples": int(len(tr_idx)),
               "train_loss": tl, "train_accuracy": ta, "val_loss": vl, "val_accuracy": va,
               # Repère : sans aucune information, 3 joueurs possibles → erreur ln 3 et 33 % de réussite.
               "uniform_loss": math.log(3)}
        history.append(row)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if progress:
            progress(row)
        if job is not None:
            job.point("Bonne réponse (validation)", "croyance", ep, va, fmt="pct", x_label="époque")
            job.update(phase=f"Époque {ep}/{epochs} · bonne réponse {va:.1%}", done=ep * steps, total=epochs * steps, force=True)
    if not history:
        raise RuntimeError("arrêt avant la fin de la première époque : aucun réseau enregistré")
    from .jobs import save_timing

    save_timing(f"belief_train_sec_per_sample_epoch_{'cuda' if device == 'cuda' else 'cpu'}",
                (time.time() - t0) / (len(tr_idx) * len(history)))
    save_model(model.cpu(), out, {"kind": "croyance", "samples": n, "epochs": len(history),
                                   "val_loss": history[-1]["val_loss"], "val_accuracy": history[-1]["val_accuracy"]})
    return {"model": str(out), "history": history, "device": device}


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner le réseau de croyance (qui a quelles cartes)")
    parser.add_argument("--dataset", default="croyance", help="jeu(x) de données (data/neural/<nom>), séparés par des virgules")
    parser.add_argument("--generer", type=int, default=0,
                        help="d'abord, jouer ce nombre de donnes entre faux humains pour créer les données (rapide)")
    parser.add_argument("--workers", type=int, default=None, help="cœurs utilisés pour --generer")
    parser.add_argument("--name", default="croyance", help="nom du réseau (models/croyance/<nom>.pt)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--status", default=None)
    parser.add_argument("--stop-file", default=None)
    args = parser.parse_args()
    from .jobs import Progress

    job = Progress(args.status, args.stop_file, "belief")
    job.update(phase="Chargement des données…", force=True)

    def show(r: dict) -> None:
        print(f"  époque {r['epoch']:>3} · bonne réponse {r['val_accuracy']:.1%} · erreur {r['val_loss']:.3f} "
              f"(sans information : {r['uniform_loss']:.3f}) · {r['time']:.0f} s", flush=True)

    try:
        from .jobs import datagen_capacity, save_timing

        if args.generer:
            dest = DATA_ROOT / args.dataset.split(",")[0]
            t = time.time()
            n = generate_beliefs(args.generer, dest, args.workers or 0, job=job)
            print(f"{n} situations enregistrées dans {dest} ({time.time() - t:.0f} s)", flush=True)
            if args.generer >= 2000:  # (trop court : surtout du temps de démarrage)
                workers = args.workers or max(1, (__import__("os").cpu_count() or 2) - 1)
                save_timing("belief_gen_sec_per_deal", (time.time() - t) * datagen_capacity(workers) / args.generer)
        res = train_belief([DATA_ROOT / x for x in args.dataset.split(",")], belief_dir() / f"{args.name}.pt",
                           args.epochs, args.batch, args.lr, args.hidden, args.device, progress=show, job=job)
    except Exception as e:
        job.finish("error", phase=f"Erreur : {e}")
        raise
    last = res["history"][-1]
    job.finish("stopped" if job.should_stop() else "done",
               phase=f"Réseau de croyance enregistré : {Path(res['model']).name} · bonne réponse {last['val_accuracy']:.1%}")
    print(f"Réseau de croyance enregistré : {res['model']}")


if __name__ == "__main__":
    main()
