"""Réseau de prise (phase 6.5) : apprendre à prendre à partir des vrais résultats des donnes.

Mesures du 12 décembre : la prise du réseau de jeu et la prise par la recherche prennent trop
souvent ; la meilleure prise reste celle du bot à règles. Ici, on apprend la prise autrement :

1. **Données.** Des donnes complètes sont jouées. À chaque décision d'enchère, le joueur suit le
   bot à règles, sauf une fois sur trois (« exploration ») où il choisit une enchère au hasard,
   pour voir aussi ce que rapportent les autres choix. Le jeu de la carte est fait par le réseau
   seul (environ 1 ms par donne : 300 000 donnes en moins d'une minute), ou par le bot hybride
   (plus juste mais 300 fois plus lent). On enregistre la situation,
   l'enchère choisie et le **résultat réel** de la donne pour l'équipe du joueur.
2. **Apprentissage.** Un réseau apprend à prédire, pour chaque enchère possible, le résultat
   moyen de la donne si on la choisit (une « valeur d'action », Q en anglais). Pour une
   situation donnée, il ne voit qu'une seule enchère et un seul résultat, très bruité (la
   suite de la donne dépend de cartes qu'on ne connaît pas) ; sur des centaines de milliers
   d'exemples, il retrouve la moyenne.
3. **Bot.** « Hybride (prise apprise) » choisit l'enchère dont la valeur prédite est la plus
   haute, puis joue la carte comme les autres bots hybrides.

Premier essai (réseau de Loris, 300 000 donnes jouées par le réseau, un million d'enchères) :
« Hybride (prise apprise) » contre « Hybride (prise Règles) » : +8,7 ± 3,8 par donne, en prenant
presque deux fois plus souvent. Le bot à règles était donc trop prudent.

    python -m belote_ia.neural.bidnet --donnes 300000
"""

from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .._moteur import Deal, canonical_action
from ..agents import Agent
from . import models_dir

DATA_ROOT = Path("data") / "prise"


def prise_path() -> Path:
    return models_dir() / "prise" / "prise.pt"


class Explorer(Agent):
    """Enchères : bot à règles, ou au hasard avec la probabilité `eps` ; le reste : `player`."""

    def __init__(self, player: Agent, bidder: Agent, eps: float, rng: random.Random, log: list) -> None:
        self.player, self.bidder, self.eps, self.rng, self.log = player, bidder, eps, rng, log

    def choose(self, obs: dict) -> int:
        legal = obs["legal_actions"]
        if obs["phase"] == "jeu":
            return self.player.choose(obs)
        a = self.rng.choice(legal) if self.rng.random() < self.eps else self.bidder.choose(obs)
        if len(legal) > 1:
            self.log.append((np.asarray(obs["features"], dtype=np.float16),
                             canonical_action(a, obs["suit_perm"]), obs["seat"] % 2))
        return a


def _work(job: tuple) -> tuple[str, int]:
    seed, n, eps, net, play, worlds, path = job
    os.environ["BELOTA_PIMC_THREADS"] = "1"
    from ..heuristic import HeuristicAgent
    from ..hybrid import HybridAgent, RustNetAgent

    rng = random.Random(seed)
    X, A, Y = [], [], []
    for _ in range(n):
        log: list = []
        agents = []
        for _seat in range(4):
            if play == "hybride":
                player: Agent = HybridAgent(net, rng.getrandbits(32), worlds=worlds, threads=1, bidding="regles")
            else:
                player = RustNetAgent(net)
            agents.append(Explorer(player, HeuristicAgent("regles", rng.getrandbits(32)), eps, rng, log))
        deal = Deal.from_seed(rng.getrandbits(64), rng.randrange(4))
        while (seat := deal.current_player()) is not None:
            deal.apply(agents[seat].choose(deal.observation(seat)))
        pts = deal.outcome()["points"]
        for x, a, team in log:
            X.append(x)
            A.append(a)
            Y.append((pts[team] - pts[1 - team]) / 100.0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=np.stack(X) if X else np.zeros((0, 0), np.float16),
                        action=np.asarray(A, dtype=np.int16), value=np.asarray(Y, dtype=np.float32))
    return path, len(A)


def generate(n_deals: int, net: str, out_dir: Path, workers: int, play: str = "hybride", worlds: int = 16,
             eps: float = 1 / 3, seed: int | None = None, progress=None, should_stop=None) -> int:
    from .workers import single_thread_children

    rng = random.Random(seed)
    per = max(5, min(100, n_deals // (workers * 20) or 5))
    jobs, k, left = [], 0, n_deals
    while left > 0:
        n = min(per, left)
        jobs.append((rng.getrandbits(32), n, eps, net, play, worlds, str(out_dir / f"{k:05d}.npz")))
        left -= n
        k += 1
    total = done = 0
    single_thread_children()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_work, j) for j in jobs]
        for f in as_completed(futures):
            if f.cancelled():
                continue
            total += f.result()[1]
            done += 1
            if progress:
                progress(done, len(jobs), total)
            if should_stop and should_stop():
                for other in futures:
                    other.cancel()
    return total


def load(dirs: list[Path]) -> dict[str, np.ndarray]:
    parts = [np.load(f) for d in dirs for f in sorted(Path(d).glob("*.npz"))]
    parts = [p for p in parts if len(p["action"])]
    if not parts:
        raise FileNotFoundError("aucune donnée de prise (lancer d'abord la génération)")
    return {k: np.concatenate([p[k] for p in parts]) for k in ("X", "action", "value")}


def train(dirs: list[Path], out: Path, epochs: int = 20, batch: int = 2048, lr: float = 1e-3, hidden: int = 256,
          seed: int = 0, job=None, log=print) -> dict:
    """Apprend la valeur de chaque enchère. Renvoie les erreurs (validation) du réseau et d'une
    référence naïve (la moyenne de chaque enchère, sans regarder la main)."""
    import torch

    from .model import BeloteNet, save_model

    torch.manual_seed(seed)
    d = load(dirs)
    n = len(d["action"])
    idx = np.random.default_rng(seed).permutation(n)
    n_val = max(1, n // 20)
    val, tr = idx[:n_val], idx[n_val:]
    X = torch.from_numpy(d["X"].astype(np.float32))
    A = torch.from_numpy(d["action"].astype(np.int64))
    Y = torch.from_numpy(d["value"])
    # Référence : moyenne par enchère (ce que donnerait « toujours la même valeur »).
    means = torch.zeros(int(A.max()) + 1)
    for a in A[tr].unique():
        means[a] = Y[tr][A[tr] == a].mean()
    base = float(((means[A[val]] - Y[val]) ** 2).mean())

    # Le réseau a la même forme que le réseau de jeu (pour être calculé par le moteur Rust) :
    # sa tête « politique » donne ici la valeur de chaque action ; la tête « valeur » ne sert pas.
    model = BeloteNet(hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def mse(ix: np.ndarray, training: bool) -> float:
        model.train(training)
        tot = 0.0
        order = np.random.permutation(ix) if training else ix
        for i in range(0, len(order), batch):
            b = torch.from_numpy(order[i:i + batch])
            with torch.set_grad_enabled(training):
                q = model(X[b])[0].gather(1, A[b][:, None]).squeeze(1)
                loss = ((q - Y[b]) ** 2).mean()
            if training:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot += float(loss) * len(b)
        return tot / len(order)

    best = float("inf")
    for ep in range(1, epochs + 1):
        tr_loss = mse(tr, True)
        sched.step()
        v = mse(val, False)
        log(f"époque {ep}/{epochs} : erreur {tr_loss:.4f} (apprentissage), {v:.4f} (validation), référence {base:.4f}")
        if v < best:
            best = v
            save_model(model, out, {"samples": n, "val_mse": v, "baseline_mse": base})
        if job is not None:
            job.update(phase=f"Apprentissage · époque {ep}/{epochs}", done=ep, total=epochs)
            if job.should_stop():
                break
    return {"samples": n, "val_mse": best, "baseline_mse": base}


def main() -> None:
    parser = argparse.ArgumentParser(description="Réseau de prise : apprendre à prendre à partir des résultats")
    parser.add_argument("--donnes", type=int, default=300000, help="donnes à jouer (0 = seulement réapprendre)")
    parser.add_argument("--jeu", choices=["hybride", "reseau"], default="reseau",
                        help="qui joue la carte pendant la génération")
    parser.add_argument("--mondes", type=int, default=16, help="mondes du bot hybride pendant la génération")
    parser.add_argument("--exploration", type=float, default=1 / 3, help="part d'enchères choisies au hasard")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    from .export import ensure_bin
    from .iterate import best_network

    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    if args.donnes > 0:
        out_dir = DATA_ROOT / time.strftime("%Y%m%d-%H%M%S")
        t0 = time.time()
        n = generate(args.donnes, str(ensure_bin(best_network())), out_dir, workers, args.jeu, args.mondes,
                     args.exploration, progress=lambda d, t, s: print(f"{d}/{t} paquets, {s} enchères", flush=True))
        print(f"{n} enchères enregistrées en {(time.time() - t0) / 60:.0f} min", flush=True)
    dirs = sorted(p for p in DATA_ROOT.glob("*") if p.is_dir())
    res = train(dirs, prise_path(), args.epochs)
    print(f"Réseau de prise : erreur {res['val_mse']:.4f} contre {res['baseline_mse']:.4f} pour la référence "
          f"({res['samples']} enchères)")


if __name__ == "__main__":
    main()
