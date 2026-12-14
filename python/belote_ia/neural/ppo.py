"""Apprentissage par renforcement en self-play (algorithme PPO).

Le réseau joue des milliers de donnes et ajuste ses choix selon le résultat :
- une donne bien jouée (beaucoup de points pour son équipe) rend plus probables les actions
  qui y ont mené ; une donne mal jouée les rend moins probables ;
- la **valeur** (ce que le réseau pensait gagner) sert de point de comparaison : on renforce
  une action si le résultat est *meilleur que prévu* (c'est l'« avantage »).

PPO (*Proximal Policy Optimization*) est une recette éprouvée pour faire ces ajustements
sans tout dérégler d'un coup : chaque mise à jour ne peut changer les probabilités que d'un
petit pourcentage (le « clip »).

Pour ne pas apprendre des « conventions privées » qui ne marchent qu'avec lui-même, le réseau
joue avec et contre un **pool** varié :
- son partenaire est soit lui-même, soit un faux humain (Joueur moyen, Débutant, Bon joueur…) ;
- ses adversaires sont des faux humains, le bot à règles, ou d'anciennes versions de lui-même.

Les donnes sont jouées sur plusieurs cœurs en même temps (workers.py) ; l'ajustement du
réseau se fait dans le processus principal, sur la carte graphique si elle est disponible.

Lancement :
    python -m belote_ia.neural.selfplay --iterations 200
(repart du réseau d'imitation models/reseau.pt s'il existe, écrit models/reseau_rl.pt)
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import models_dir, save_version
from .model import BeloteNet, load_model, masked_logits, save_model
from .npnet import NumpyNet
from .workers import ParallelPlay, eval_deals, play_games


@dataclass
class Config:
    iterations: int = 200
    deals_per_iter: int = 512          # donnes jouées avant chaque mise à jour
    parallel: int = 128                # donnes jouées en même temps (pour grouper les calculs du réseau)
    ppo_epochs: int = 4
    minibatch: int = 2048
    lr: float = 3e-4
    clip: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 0.01
    human_partner_prob: float = 0.5    # probabilité d'avoir un faux humain comme partenaire
    snapshot_prob: float = 0.4         # probabilité qu'un adversaire soit une ancienne version du réseau
    strong_prob: float = 0.0           # sinon, probabilité que ce soit un faux humain « fort » (Règles, Bon)
    snapshot_every: int = 10           # une ancienne version rejoint le pool tous les N tours
    eval_every: int = 10
    eval_deals: int = 200
    seed: int = 0
    device: str | None = None
    workers: int = 1                   # processus qui jouent les donnes en parallèle (1 = tout ici)


def torch_policy(model: BeloteNet, device: str):
    """Politique du réseau qui apprend, calculée avec PyTorch (dans le processus principal)."""

    @torch.no_grad()
    def policy(X: np.ndarray, M: np.ndarray, _gen):
        x = torch.as_tensor(X, device=device)
        m = torch.as_tensor(M, device=device)
        logits, values = model(x)
        dist = torch.distributions.Categorical(logits=masked_logits(logits, m))
        acts = dist.sample()
        return acts.cpu().numpy(), dist.log_prob(acts).cpu().numpy(), values.cpu().numpy()

    policy.inputs = model.inputs  # taille d'entrée (484, ou 530 avec les entrées dérivées)
    return policy


def collect(learner: BeloteNet, pool: list[BeloteNet], cfg: Config, rng: random.Random, device: str,
            runner: ParallelPlay | None = None) -> tuple[dict, dict]:
    """Joue cfg.deals_per_iter donnes et renvoie les décisions du réseau qui apprend.

    Avec `runner`, les donnes sont réparties entre ses processus ; sinon tout est joué ici."""
    learner.eval()
    if runner is not None:
        return runner.collect(learner, pool, cfg.deals_per_iter, cfg.parallel, cfg.human_partner_prob, rng,
                              cfg.snapshot_prob, cfg.strong_prob)
    snapshots = [NumpyNet.from_torch(m) for m in pool]
    gen = np.random.default_rng(rng.getrandbits(63))
    return play_games(torch_policy(learner, device), snapshots, cfg.deals_per_iter, cfg.parallel,
                      cfg.human_partner_prob, rng, gen, cfg.snapshot_prob, cfg.strong_prob)


def ppo_update(model: BeloteNet, opt: torch.optim.Optimizer, batch: dict, cfg: Config, device: str) -> dict:
    model.train()
    X = torch.as_tensor(batch["X"], dtype=torch.float32, device=device)
    M = torch.as_tensor(batch["mask"], dtype=torch.bool, device=device)
    A = torch.as_tensor(batch["action"], dtype=torch.long, device=device)
    old_lp = torch.as_tensor(batch["logp"], dtype=torch.float32, device=device)
    old_v = torch.as_tensor(batch["value"], dtype=torch.float32, device=device)
    R = torch.as_tensor(batch["ret"], dtype=torch.float32, device=device)
    adv = R - old_v
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(A)
    info = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clip_frac": 0.0}
    updates = 0
    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, cfg.minibatch):
            b = perm[i:i + cfg.minibatch]
            logits, v = model(X[b])
            dist = torch.distributions.Categorical(logits=masked_logits(logits, M[b]))
            lp = dist.log_prob(A[b])
            ratio = torch.exp(lp - old_lp[b])
            s1 = ratio * adv[b]
            s2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv[b]
            policy_loss = -torch.min(s1, s2).mean()
            value_loss = F.mse_loss(v, R[b])
            entropy = dist.entropy().mean()
            loss = policy_loss + cfg.value_weight * value_loss - cfg.entropy_weight * entropy
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            info["policy_loss"] += policy_loss.item()
            info["value_loss"] += value_loss.item()
            info["entropy"] += entropy.item()
            info["clip_frac"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
            updates += 1
    return {k: v / max(1, updates) for k, v in info.items()}


def evaluate(model: BeloteNet | str | Path, deals: int, seed: int, runner: ParallelPlay | None = None) -> dict:
    """Duels rapides du réseau (meilleure action) contre le bot à règles, et avec un partenaire moyen.

    Les donnes à jouer sont tirées ici, puis jouées ici ou réparties entre les processus de
    `runner` : le résultat est le même dans les deux cas."""
    from ..evaluation import mean_and_margin

    if not isinstance(model, BeloteNet):
        model, _ = load_model(model, "cpu")
    rng = random.Random(seed)
    items = [(rng.getrandbits(64), i % 4) for i in range(deals)]
    if runner is not None:
        diffs = runner.evaluate(model, items)
    else:
        diffs = eval_deals(NumpyNet.from_torch(model), items)
    res = {}
    for label, d in diffs.items():
        mean, margin = mean_and_margin(d)
        res[label] = {"mean": mean, "margin": margin}
    return res


def train(cfg: Config, start: Path | None = None, out: Path | None = None, log_path: Path | None = None,
          progress=None, keep_version: bool = True, job=None) -> Path:
    """Entraîne le réseau. Ctrl+C arrête proprement : le réseau atteint est enregistré."""
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = out or models_dir() / "reseau_rl.pt"
    log_path = log_path or out.with_name("train_log.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = start if start is not None else models_dir() / "reseau.pt"
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    if start and Path(start).exists():
        model, _ = load_model(start, device)
    else:
        model = BeloteNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    pool: list[BeloteNet] = [copy.deepcopy(model).cpu().eval()]
    t0 = time.time()
    run_id = time.strftime("%Y-%m-%d %H:%M:%S")
    done = [0]
    runner = None
    try:
        if cfg.workers > 1:
            if job is not None:
                job.update(phase=f"Démarrage de {cfg.workers} processus de jeu…", force=True)
            runner = ParallelPlay(cfg.workers)
        _loop(model, opt, pool, cfg, rng, device, out, log_path, progress, run_id, t0, job, done, runner)
    except KeyboardInterrupt:
        print("\nArrêt demandé : enregistrement du réseau atteint…")
    finally:
        if runner is not None:
            runner.close()
    save_model(model.cpu(), out, {"kind": "selfplay", "start": str(start), "run": run_id, "iterations": done[0]})
    if keep_version:
        kind = "reseau_rl" if out.stem == "reseau_rl" else out.stem
        print(f"Copie datée : {save_version(out, kind)}")
    return out


def _loop(model, opt, pool, cfg, rng, device, out, log_path, progress, run_id, t0, job=None, done=None,
          runner=None) -> None:
    from .jobs import datagen_capacity, load_timings, save_timing

    # Puissance des processus de jeu, en cœurs P : sert à ramener les durées mesurées à un cœur.
    cap = datagen_capacity(cfg.workers) if cfg.workers > 1 else 1.0

    for it in range(1, cfg.iterations + 1):
        if job is not None and job.should_stop():
            print("\nArrêt demandé depuis l'interface.")
            return
        t_iter = time.time()
        batch, stats = collect(model, pool, cfg, rng, device, runner)
        t_update = time.time()
        info = ppo_update(model, opt, batch, cfg, device)
        if it == 3:  # chronométrage (les premières itérations incluent des temps de démarrage)
            if cfg.workers > 1:
                # surcoût = durée réelle − durée idéale (travail d'un cœur réparti sans perte)
                ideal = load_timings()["selfplay_play_sec_per_deal"] / cap
                save_timing("selfplay_parallel_overhead", max(0.0, (t_update - t_iter) / cfg.deals_per_iter - ideal))
            else:
                save_timing("selfplay_play_sec_per_deal", (t_update - t_iter) / cfg.deals_per_iter)
            save_timing("selfplay_update_sec_per_deal", (time.time() - t_update) / cfg.deals_per_iter)
        row = {
            "kind": "selfplay", "run": run_id, "iteration": it, "time": round(time.time() - t0, 1),
            "decisions": len(batch["action"]), "reward": float(np.mean(stats["reward"])),
            "take_rate": stats["taken"] / cfg.deals_per_iter,
            "made_rate": stats["made"] / max(1, stats["taken"]),
            **info,
        }
        if it % cfg.snapshot_every == 0:
            pool.append(copy.deepcopy(model).cpu().eval())
            del pool[:-8]
        if it % cfg.eval_every == 0 or it == cfg.iterations:
            if job is not None:
                job.update(phase=f"Itération {it}/{cfg.iterations} · évaluation en cours…", force=True)
            t_eval = time.time()
            save_model(copy.deepcopy(model).cpu(), out, {"kind": "selfplay", "iteration": it})
            row["eval"] = evaluate(model, cfg.eval_deals, cfg.seed + it, runner)
            if it == cfg.eval_every:
                save_timing("selfplay_eval_sec_per_deal", (time.time() - t_eval) * cap / (cfg.eval_deals * 4))
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if done is not None:
            done[0] = it
        if job is not None:
            job.point("Gain moyen à l'entraînement", "gain", it, row["reward"] * 100, fmt="pts", x_label="itération")
            if row.get("eval"):
                e = row["eval"]
                job.point("Évaluation", "contre Règles", it, e["vs_regles"]["mean"], fmt="pts", x_label="itération")
                job.point("Évaluation", "avec partenaire moyen", it, e["avec_moyen"]["mean"], fmt="pts", x_label="itération")
            ev = row.get("eval")
            last = f" · dernière évaluation contre Règles {ev['vs_regles']['mean']:+.1f}" if ev else ""
            job.update(phase=f"Itération {it}/{cfg.iterations} · gain moyen {row['reward'] * 100:+.1f} pts/donne{last}",
                       done=it, total=cfg.iterations, force=True)
        if progress:
            progress(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apprentissage par renforcement en self-play (PPO)")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--deals", type=int, default=512, help="donnes par itération")
    parser.add_argument("--start", default=None, help="réseau de départ (par défaut models/reseau.pt)")
    parser.add_argument("--continuer", action="store_true",
                        help="reprendre le dernier réseau de renforcement (models/reseau_rl.pt)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-deals", type=int, default=200, help="donnes dupliquées par évaluation")
    parser.add_argument("--lr", type=float, default=3e-4, help="vitesse d'apprentissage")
    parser.add_argument("--entropy", type=float, default=0.01, help="poids de l'exploration (entropie)")
    parser.add_argument("--human-partner", type=float, default=0.5, help="part des donnes avec un faux humain comme partenaire")
    parser.add_argument("--name", default=None, help="nom du réseau produit (models/<nom>.pt), par défaut « reseau_rl »")
    parser.add_argument("--snapshots", type=float, default=0.4,
                        help="probabilité qu'un adversaire soit une ancienne version du réseau")
    parser.add_argument("--strong", type=float, default=0.0,
                        help="parmi les autres adversaires, part de faux humains forts (Règles, Bon joueur)")
    parser.add_argument("--workers", type=int, default=None,
                        help="processus qui jouent les donnes en parallèle (par défaut : nombre de fils - 1)")
    parser.add_argument("--status", default=None)
    parser.add_argument("--stop-file", default=None)
    args = parser.parse_args()
    cfg = Config(iterations=args.iterations, deals_per_iter=args.deals, device=args.device, eval_every=args.eval_every,
                 eval_deals=args.eval_deals, lr=args.lr, entropy_weight=args.entropy,
                 human_partner_prob=args.human_partner,
                 snapshot_prob=args.snapshots, strong_prob=args.strong,
                 workers=args.workers or max(1, (os.cpu_count() or 2) - 1))

    def show(r: dict) -> None:
        line = (f"  tour {r['iteration']:>4} · gain moyen {r['reward'] * 100:+6.1f} pts/donne · "
                f"prises {r['take_rate']:.0%} · entropie {r['entropy']:.2f} · {r['time'] / 60:.1f} min")
        if "eval" in r:
            e = r["eval"]
            line += (f"\n        évaluation : contre Règles {e['vs_regles']['mean']:+.1f} ± {e['vs_regles']['margin']:.1f}"
                     f" · avec partenaire moyen {e['avec_moyen']['mean']:+.1f} ± {e['avec_moyen']['margin']:.1f}")
        print(line, flush=True)

    start = Path(args.start) if args.start else None
    if args.continuer:
        rl = models_dir() / "reseau_rl.pt"
        start = rl if rl.exists() else None
        print(f"Reprise depuis : {start or models_dir() / 'reseau.pt'}")
    from .jobs import Progress

    job = Progress(args.status, args.stop_file, "selfplay")
    job.update(phase="Préparation…", done=0, total=cfg.iterations, force=True)
    out_path = Path(args.out) if args.out else (models_dir() / f"{args.name}.pt" if args.name else None)
    try:
        out = train(cfg, start, out_path, progress=show, job=job)
    except Exception as e:
        job.finish("error", phase=f"Erreur : {e}")
        raise
    job.finish("stopped" if job.should_stop() else "done", phase=f"Réseau enregistré : {out.name}")
    print(f"Réseau enregistré : {out}")


if __name__ == "__main__":
    main()
