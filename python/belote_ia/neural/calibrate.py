"""Calibration : mesure en ~45 secondes la vitesse réelle de ce PC pour chaque étape.

Les composants du PC donnent une première idée (hardware.py), mais la vitesse réelle dépend
aussi du refroidissement, du mode d'alimentation de Windows, des autres programmes ouverts…
Ce petit test chronomètre, en vrai et en petit :

1. le bot PIMC sur **un seul** cœur ;
2. le même travail sur **tous** les cœurs en même temps (pour savoir ce que rapportent
   vraiment les cœurs E et le second fil des cœurs P) ;
3. l'imitation sur la carte graphique, puis sur le processeur ;
4. le renforcement (parties jouées par le réseau) et ses évaluations.

Les résultats remplacent ceux de models/jobs/timings.json.

    python -m belote_ia.neural.calibrate
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor


#: Test de référence : toujours les mêmes donnes, pour comparer à travail égal ce PC, le serveur
#: de référence, un cœur seul et tous les cœurs ensemble.
BENCH = (7, 6, 8)  # (graine, donnes, mondes)
#: Durée de ce test sur un cœur du serveur de référence (secondes), avec le solveur actuel.
BENCH_REFERENCE_SEC = 2.05


def _bench(tag: str = "0", warmup: bool = False, bench: tuple[int, int, int] | None = None) -> float:
    """Le travail de la génération de données (datagen._work) sur les donnes de test ; renvoie sa durée.

    `bench` est passé explicitement aux processus de calcul : sous Windows, ils relisent ce
    module et ne verraient pas une valeur de BENCH modifiée entre-temps (par un test, par exemple)."""
    import tempfile
    from pathlib import Path

    from .datagen import _work

    seed, n, worlds = bench or BENCH
    with tempfile.TemporaryDirectory() as d:
        t0 = time.perf_counter()
        _work((seed, 1 if warmup else n, 2 if warmup else worlds, str(Path(d) / f"essai-{tag}.npz")))
        return time.perf_counter() - t0


def calibrate_datagen(workers: int, job=None) -> dict:
    from .hardware import capacity
    from .jobs import REFERENCE_TIMINGS

    if job:
        job.update(phase="1/4 · Bot PIMC sur un seul cœur", done=0, force=True)
    _bench(warmup=True)  # échauffement (chargements)
    single = min(_bench(bench=BENCH), _bench(bench=BENCH))
    if job:
        job.update(phase=f"2/4 · Bot PIMC sur {workers} cœurs en même temps", done=1, force=True)
    if workers > 1:
        tags = [str(i) for i in range(workers)]
        from .workers import single_thread_children

        single_thread_children()
        # « spawn » : même démarrage des processus que sous Windows, sur tous les systèmes.
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(_bench, tags, [True] * workers))  # démarrage des processus
            loaded = list(pool.map(_bench, tags, [False] * workers, [BENCH] * workers))
        # Ralentissement de chaque processus quand tous travaillent ensemble.
        slow = max(1.0, statistics.mean(loaded) / single)
    else:
        slow = 1.0
    measured_capacity = workers / slow  # en cœurs P (un processus seul tourne sur un cœur P)
    speed = BENCH_REFERENCE_SEC / single  # vitesse d'un cœur P de ce PC / serveur de référence
    return {
        "datagen_sec_per_deal_world": REFERENCE_TIMINGS["datagen_sec_per_deal_world"] / speed,
        "datagen_capacity_scale": measured_capacity / capacity(workers),
        "calib_speed": round(speed, 2),
        "calib_workers": workers,
        "calib_capacity": round(measured_capacity, 2),
    }


def _time_training(device: str, samples: int, batch: int = 1024) -> float:
    """Secondes par décision et par époque, sur des données synthétiques de la bonne forme."""
    import torch
    import torch.nn.functional as F

    from .._moteur import FEATURE_SIZE, NUM_ACTIONS
    from .model import BeloteNet, masked_logits

    g = torch.Generator().manual_seed(0)
    X = torch.rand(samples, FEATURE_SIZE, generator=g)
    M = torch.rand(samples, NUM_ACTIONS, generator=g) < 0.3
    M[:, 0] = True
    A = torch.zeros(samples, dtype=torch.long)
    V = torch.zeros(samples)
    model = BeloteNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def epoch() -> None:
        order = torch.randperm(samples)
        for i in range(0, samples, batch):
            b = order[i:i + batch]
            x, m, a, v = X[b].to(device), M[b].to(device), A[b].to(device), V[b].to(device)
            logits, value = model(x)
            loss = F.cross_entropy(masked_logits(logits, m), a) + 0.5 * F.mse_loss(value, v)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss.item()  # attend la fin du calcul (la carte graphique travaille en décalé)

    epoch()  # échauffement
    t0 = time.perf_counter()
    epoch()
    return (time.perf_counter() - t0) / samples


def calibrate_training(job=None) -> dict:
    import torch

    out = {}
    if torch.cuda.is_available():
        if job:
            job.update(phase="3/4 · Imitation sur la carte graphique", done=2, force=True)
        out["train_sec_per_sample_epoch_cuda"] = _time_training("cuda", 100_000)
    if job:
        job.update(phase="3/4 · Imitation sur le processeur", done=2.5, force=True)
    out["train_sec_per_sample_epoch_cpu"] = _time_training("cpu", 20_000)
    return out


def calibrate_selfplay(workers: int, job=None) -> dict:
    """Renforcement : jouer des donnes (un processus de jeu, puis `workers`), ajuster le
    réseau, évaluer. Les donnes sont jouées comme pendant un vrai entraînement : dans des
    processus de jeu séparés."""
    import torch

    from .jobs import datagen_capacity
    from .model import BeloteNet
    from .ppo import Config, ppo_update
    from .workers import ParallelPlay

    if job:
        job.update(phase="4/4 · Renforcement : parties jouées par le réseau", done=3, force=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    rng = random.Random(0)
    model = BeloteNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    pool = [BeloteNet().eval()]
    out = {}
    one = ParallelPlay(1)
    try:
        one.collect(model, pool, 16, 16, 0.5, rng)  # démarrage
        n = cfg.deals_per_iter  # comme une vraie itération (512 donnes)
        t0 = time.perf_counter()
        batch, _ = one.collect(model, pool, n, cfg.parallel, 0.5, rng)
        out["selfplay_play_sec_per_deal"] = (time.perf_counter() - t0) / n
        t0 = time.perf_counter()
        ppo_update(model, opt, batch, cfg, device)
        out["selfplay_update_sec_per_deal"] = (time.perf_counter() - t0) / n
        items = [(rng.getrandbits(64), i % 4) for i in range(8)]
        one.evaluate(model, items[:2])  # échauffement
        t0 = time.perf_counter()
        one.evaluate(model, items)
        out["selfplay_eval_sec_per_deal"] = (time.perf_counter() - t0) / (len(items) * 4)
    finally:
        one.close()
    if workers > 1:
        if job:
            job.update(phase=f"4/4 · Renforcement sur {workers} processus", done=3.5, force=True)
        runner = ParallelPlay(workers)
        try:
            n = cfg.deals_per_iter  # comme une vraie itération
            runner.collect(model, pool, workers, 16, 0.5, rng)  # démarrage des processus
            t0 = time.perf_counter()
            runner.collect(model, pool, n, cfg.parallel, 0.5, rng)
            par = time.perf_counter() - t0
        finally:
            runner.close()
        ideal = n * out["selfplay_play_sec_per_deal"] / datagen_capacity(workers)
        out["selfplay_parallel_overhead"] = max(0.0, par - ideal) / n  # secondes de surcoût par donne
    return out


def run(workers: int | None = None, job=None) -> dict:
    from . import torch_available
    from .hardware import describe
    from .jobs import _read_saved, _write_saved

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    res = calibrate_datagen(workers, job)
    if torch_available():
        res.update(calibrate_training(job))
        res.update(calibrate_selfplay(workers, job))
    data = _read_saved()
    data.update(res)
    data["calibrated_at"] = time.strftime("%d/%m/%Y %H:%M")
    data["hardware"] = describe()
    _write_saved(data)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Mesure la vitesse de ce PC pour estimer les entraînements")
    parser.add_argument("--workers", type=int, default=None, help="cœurs utilisés pour la génération")
    parser.add_argument("--status", default=None, help="fichier de statut (utilisé par l'interface)")
    parser.add_argument("--stop-file", default=None, help="ignoré (la calibration est courte)")
    args = parser.parse_args()
    from .hardware import describe
    from .jobs import Progress

    prog = Progress(args.status, args.stop_file, "calibrate")
    prog.update(phase="Démarrage", done=0, total=4, force=True)
    print(f"Calibration sur {describe()}…")
    res = run(args.workers, prog)
    workers = res["calib_workers"]
    def fr(x: float, d: int) -> str:
        return f"{x:.{d}f}".replace(".", ",")

    msg = f"Un cœur P de ce PC va {fr(res['calib_speed'], 2)} fois la vitesse de référence"
    if workers > 1:
        msg += f" ; {workers} processus en même temps valent {fr(res['calib_capacity'], 1)} cœurs P"
    print(msg)
    for k, v in res.items():
        print(f"  {k} = {v:.3g}" if isinstance(v, float) else f"  {k} = {v}")
    prog.finish("done", phase=msg, done=4)


if __name__ == "__main__":
    main()
