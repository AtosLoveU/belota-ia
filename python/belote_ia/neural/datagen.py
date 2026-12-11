"""Génération des données d'imitation : le bot PIMC joue, on enregistre ses décisions.

Pour chaque décision d'un bot PIMC (le « professeur »), on garde :
- X : les 484 nombres décrivant la situation ;
- mask : les actions autorisées ;
- action : l'action choisie (numéro canonique) ;
- value : l'écart de points de la donne obtenu au final par son équipe (÷ 100).

Les autres places sont occupées au hasard par des bots PIMC ou des faux humains, pour que le
réseau voie des situations variées (y compris avec des partenaires imparfaits).

Lancement (sur tous les cœurs sauf un) :
    python -m belote_ia.neural.datagen --deals 20000
"""

from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .._moteur import NUM_ACTIONS, Deal, canonical_action

HUMAN_LIKE = ["regles", "bon", "moyen", "debutant", "prudent", "audacieux", "distrait"]
DEFAULT_OUT = Path("data") / "neural" / "imitation"


def _work(job: tuple[int, int, int, str]) -> tuple[str, int]:
    """Joue `n` donnes et enregistre les décisions des bots PIMC dans un fichier .npz."""
    seed, n, worlds, path = job
    os.environ["BELOTA_PIMC_THREADS"] = "1"
    from ..agents import make_bot
    from ..pimc import PimcAgent

    rng = random.Random(seed)
    X, M, A, V, P = [], [], [], [], []
    for _ in range(n):
        seats_teacher = [rng.random() < 0.5 for _ in range(4)]
        if not any(seats_teacher):
            seats_teacher[rng.randrange(4)] = True
        agents = [
            PimcAgent(rng.getrandbits(32), worlds=worlds, threads=1) if t else make_bot(rng.choice(HUMAN_LIKE), rng.getrandbits(32))
            for t in seats_teacher
        ]
        deal = Deal.from_seed(rng.getrandbits(64), rng.randrange(4))
        start = len(A)
        teams = []
        while (seat := deal.current_player()) is not None:
            obs = deal.observation(seat)
            action = agents[seat].choose(obs)
            if seats_teacher[seat] and len(obs["legal_actions"]) > 1:
                perm = obs["suit_perm"]
                mask = np.zeros(NUM_ACTIONS, dtype=bool)
                for a in obs["legal_actions"]:
                    mask[canonical_action(a, perm)] = True
                X.append(np.asarray(obs["features"], dtype=np.float16))
                M.append(mask)
                A.append(canonical_action(action, perm))
                P.append({"prise1": 0, "prise2": 1, "jeu": 2}[obs["phase"]])
                teams.append(seat % 2)
            deal.apply(action)
        pts = deal.outcome()["points"]
        for t in teams:
            V.append((pts[t] - pts[1 - t]) / 100.0)
        assert len(V) == len(A) == start + len(teams)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=np.stack(X) if X else np.zeros((0, 0), np.float16),
        mask=np.stack(M) if M else np.zeros((0, NUM_ACTIONS), bool),
        action=np.asarray(A, dtype=np.int8),
        value=np.asarray(V, dtype=np.float32),
        phase=np.asarray(P, dtype=np.int8),
    )
    return path, len(A)


def generate(n_deals: int, out_dir: str | Path = DEFAULT_OUT, workers: int | None = None,
             worlds: int = 24, deals_per_shard: int = 200, seed: int | None = None, progress=None) -> int:
    """Génère les données en parallèle. Renvoie le nombre de décisions enregistrées."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    jobs = []
    k = 0
    remaining = n_deals
    while remaining > 0:
        n = min(deals_per_shard, remaining)
        jobs.append((rng.getrandbits(32), n, worlds, str(out_dir / f"{stamp}-{k:04d}.npz")))
        remaining -= n
        k += 1
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    total = 0
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(_work, j) for j in jobs]):
            _, count = f.result()
            total += count
            done += 1
            if progress:
                progress(done, len(jobs), total)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Données d'imitation du bot PIMC")
    parser.add_argument("--deals", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--worlds", type=int, default=24, help="mondes du PIMC professeur")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    t0 = time.time()

    def show(done: int, total: int, samples: int) -> None:
        el = time.time() - t0
        eta = el / done * (total - done)
        print(f"\r  {done}/{total} paquets · {samples} décisions · {el / 60:.1f} min (reste ~{eta / 60:.0f} min)",
              end="", flush=True)

    print(f"Génération de {args.deals} donnes…")
    n = generate(args.deals, args.out, args.workers, args.worlds, progress=show)
    print(f"\n{n} décisions enregistrées dans {args.out}")


if __name__ == "__main__":
    main()
