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
DATA_ROOT = Path("data") / "neural"
DEFAULT_OUT = DATA_ROOT / "imitation"


def owners(deal: Deal, seat: int, perm: list[int]) -> np.ndarray:
    """Pour le réseau de croyance : qui a vraiment chaque carte cachée à ce moment.

    32 nombres, un par carte en couleurs canoniques (comme l'entrée du réseau) : 0, 1 ou 2 pour
    le joueur suivant, le partenaire ou le joueur précédent (places relatives, dans l'ordre du
    jeu) ; -1 si la carte n'est pas cachée pour ce joueur (dans sa main, ou déjà jouée)."""
    out = np.full(32, -1, dtype=np.int8)
    for k in (1, 2, 3):
        for c in deal.hand((seat + k) % 4):
            out[perm[c // 8] * 8 + c % 8] = k - 1
    return out


def teacher(seed: int, worlds: int, net: str | None, belief: str | None):
    """Le bot dont on enregistre les décisions."""
    if net:
        from ..hybrid import HybridAgent

        return HybridAgent(net, seed, worlds=worlds, threads=1, belief=belief)
    from ..pimc import PimcAgent

    return PimcAgent(seed, worlds=worlds, threads=1)


def _work(job: tuple[int, int, int, str]) -> tuple[str, int]:
    """Joue `n` donnes et enregistre les décisions des bots PIMC dans un fichier .npz."""
    seed, n, worlds, path = job[:4]
    # Professeur : le PIMC (par défaut), ou le bot hybride (phase 6.4 : itération experte)
    teacher_net, teacher_belief = (job[4], job[5]) if len(job) > 4 else (None, None)
    os.environ["BELOTA_PIMC_THREADS"] = "1"
    from ..agents import make_bot

    rng = random.Random(seed)
    X, D, M, A, V, P, O = [], [], [], [], [], [], []
    for _ in range(n):
        seats_teacher = [rng.random() < 0.5 for _ in range(4)]
        if not any(seats_teacher):
            seats_teacher[rng.randrange(4)] = True
        agents = [
            (teacher(rng.getrandbits(32), worlds, teacher_net, teacher_belief) if t
             else make_bot(rng.choice(HUMAN_LIKE), rng.getrandbits(32)))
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
                D.append(np.asarray(obs["derived"], dtype=np.float16))  # entrées dérivées (6.15)
                M.append(mask)
                A.append(canonical_action(action, perm))
                P.append({"prise1": 0, "prise2": 1, "jeu": 2}[obs["phase"]])
                O.append(owners(deal, seat, perm))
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
        D=np.stack(D) if D else np.zeros((0, 0), np.float16),
        mask=np.stack(M) if M else np.zeros((0, NUM_ACTIONS), bool),
        action=np.asarray(A, dtype=np.int8),
        value=np.asarray(V, dtype=np.float32),
        phase=np.asarray(P, dtype=np.int8),
        owner=np.stack(O) if O else np.zeros((0, 32), np.int8),
        deals=np.int32(n),
    )
    return path, len(A)


def generate(n_deals: int, out_dir: str | Path = DEFAULT_OUT, workers: int | None = None,
             worlds: int = 24, deals_per_shard: int | None = None, seed: int | None = None, progress=None,
             should_stop=None, teacher_net: str | None = None, teacher_belief: str | None = None) -> int:
    """Génère les données en parallèle. Renvoie le nombre de décisions enregistrées.

    should_stop() est consulté régulièrement : s'il renvoie vrai, les paquets pas encore commencés
    sont annulés (ceux déjà terminés sont gardés)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    if deals_per_shard is None:
        # Des paquets assez petits pour une barre de progression fluide (au moins ~4 par cœur).
        deals_per_shard = max(10, min(200, n_deals // (workers * 4) or 10))
    jobs = []
    k = len(list(out_dir.glob("*.npz")))  # à la suite des paquets déjà là (reprise)
    remaining = n_deals
    while remaining > 0:
        n = min(deals_per_shard, remaining)
        job = (rng.getrandbits(32), n, worlds, str(out_dir / f"{stamp}-{k:04d}.npz"))
        jobs.append(job + (teacher_net, teacher_belief) if teacher_net else job)
        remaining -= n
        k += 1
    total = 0
    done = 0
    from .workers import single_thread_children

    single_thread_children()  # un seul fil de calcul numpy par processus
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_work, j) for j in jobs]
        for f in as_completed(futures):
            if f.cancelled():
                continue
            _, count = f.result()
            total += count
            done += 1
            if progress:
                progress(done, len(jobs), total)
            if should_stop and should_stop():
                for other in futures:
                    other.cancel()
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Données d'imitation du bot PIMC")
    parser.add_argument("--deals", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--worlds", type=int, default=24, help="mondes du PIMC professeur")
    parser.add_argument("--out", default=None, help="dossier de sortie (prioritaire sur --dataset)")
    parser.add_argument("--dataset", default="imitation", help="nom du jeu de données (data/neural/<nom>)")
    parser.add_argument("--professeur", default="pimc",
                        help="« pimc » (par défaut) ou « hybride » : le bot hybride (meilleur réseau + recherche)")
    parser.add_argument("--status", default=None, help="fichier de statut (utilisé par l'interface)")
    parser.add_argument("--stop-file", default=None, help="fichier dont la présence demande l'arrêt")
    args = parser.parse_args()
    from .jobs import Progress, datagen_capacity, save_timing

    out = Path(args.out) if args.out else DATA_ROOT / args.dataset
    teacher_net = teacher_belief = None
    if args.professeur == "hybride":
        from . import models_dir
        from .export import ensure_bin

        best = next((models_dir() / f"{n}.pt" for n in ("reseau_rl", "reseau") if (models_dir() / f"{n}.pt").exists()), None)
        if best is None:
            raise SystemExit("aucun réseau entraîné : le professeur hybride a besoin de models/reseau_rl.pt ou reseau.pt")
        teacher_net = str(ensure_bin(best))
        b = models_dir() / "croyance" / "croyance.bin"
        teacher_belief = str(b) if b.exists() else None
        print(f"Professeur : bot hybride ({best.name}{' + croyance' if teacher_belief else ''})")
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    prog = Progress(args.status, args.stop_file, "datagen")
    who = "hybride" if teacher_net else "PIMC"
    prog.update(phase=f"Le bot {who} joue {args.deals} donnes sur {workers} cœurs", done=0, total=args.deals, force=True)
    t0 = time.time()
    deals_done = [0]
    shard = max(10, min(200, args.deals // (workers * 4) or 10))

    def show(done: int, total: int, samples: int) -> None:
        el = time.time() - t0
        eta = el / done * (total - done)
        deals_done[0] = min(args.deals, done * shard)
        prog.update(done=deals_done[0], samples=samples)
        prog.point("Décisions enregistrées", "décisions", prog.minutes(), samples, fmt="int",
                   x_label="minutes écoulées (pauses non comprises)", cumulative=True)
        print(f"\r  {done}/{total} paquets · {samples} décisions · {el / 60:.1f} min (reste ~{eta / 60:.0f} min)",
              end="", flush=True)

    print(f"Génération de {args.deals} donnes dans {out}…")
    n = generate(args.deals, out, workers, args.worlds, deals_per_shard=shard, progress=show,
                 should_stop=prog.should_stop, teacher_net=teacher_net, teacher_belief=teacher_belief)
    elapsed = time.time() - t0
    if deals_done[0] > 0 and not teacher_net:
        # ramené à UN cœur P de ce PC (voir jobs.datagen_capacity)
        save_timing("datagen_sec_per_deal_world", elapsed * datagen_capacity(workers) / (deals_done[0] * args.worlds))
    stopped = prog.should_stop()
    prog.finish("stopped" if stopped else "done", phase=f"{n} décisions enregistrées", samples=n)
    print(f"\n{n} décisions enregistrées dans {out}")


if __name__ == "__main__":
    main()
