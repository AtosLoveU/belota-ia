"""Itération experte automatique (phase 6.4).

Le bot hybride (meilleur réseau + recherche) joue bien mieux que le réseau seul. Il devient
donc le professeur du réseau. Un « tour » :

1. **génération** : le bot hybride joue des donnes ; ses décisions sont enregistrées ;
2. **imitation** : un « candidat », copie du réseau actuel, apprend à l'imiter (sur les données
   des derniers tours) ;
3. **renforcement** : le candidat progresse en jouant ;
4. **comparaison** : duel candidat contre réseau actuel (réseaux seuls, rapide). Si le candidat
   gagne, il devient le réseau actuel (reseau.pt et reseau_rl.pt ; les anciens restent dans
   models/versions). Sinon, on garde l'ancien.

Le tour suivant repart du meilleur réseau : le professeur s'améliore avec l'élève. C'est le
principe d'AlphaZero (avec une recherche plus simple).

    python -m belote_ia.neural.iterate --tours 3
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from . import models_dir, save_version
from .datagen import DATA_ROOT, generate
from .export import ensure_bin
from .resume import mark_done, partial, samples_in


class Step:
    """Avancement d'une étape, ramené à l'avancement global (pour la barre de progression)."""

    def __init__(self, job, label: str, start: float, width: float, tag: str = "") -> None:
        self.job, self.label, self.start, self.width, self.tag = job, label, start, width, tag

    def update(self, phase: str | None = None, done: float | None = None, total: float | None = None,
               force: bool = False, **extra) -> None:
        if self.job is None:
            return
        kw = {}
        if phase is not None:
            kw["phase"] = f"{self.label} · {phase}"
        if done is not None and total:
            kw["done"] = round(1000 * (self.start + self.width * min(1.0, done / total)))
            kw["total"] = 1000
        self.job.update(force=force, **kw)

    def should_stop(self) -> bool:
        return self.job is not None and self.job.should_stop()

    def point(self, chart: str, series: str, x: float, y: float, **kw) -> None:
        if self.job is not None and hasattr(self.job, "point"):
            self.job.point(chart, f"{series} {self.tag}".strip(), x, y, **kw)

    def minutes(self) -> float:
        return self.job.minutes() if self.job is not None and hasattr(self.job, "minutes") else 0.0


def recent_datasets(window: int) -> list[Path]:
    """Les `window` derniers jeux de données de l'itération experte (ceux qui contiennent des données)."""
    dirs = sorted(p for p in DATA_ROOT.glob("iteration-*") if p.is_dir() and any(p.glob("*.npz")))
    return dirs[-max(1, window):]


def best_network() -> Path:
    for name in ("reseau_rl", "reseau"):
        p = models_dir() / f"{name}.pt"
        if p.exists():
            return p
    raise SystemExit("aucun réseau entraîné : il faut d'abord models/reseau.pt (imitation du PIMC)")


def duel_nets(a: Path, b: Path, deals: int, seed: int = 0) -> tuple[float, float]:
    """Écart moyen (et marge) du réseau a contre le réseau b, en donnes dupliquées."""
    from ..agents import BOTS
    from ..evaluation import mean_and_margin, team_duel
    from ..hybrid import RustNetAgent

    BOTS["_iter_a"] = ("candidat", lambda s: RustNetAgent(ensure_bin(a)))
    BOTS["_iter_b"] = ("actuel", lambda s: RustNetAgent(ensure_bin(b)))
    try:
        st = team_duel(("_iter_a", "_iter_a"), ("_iter_b", "_iter_b"), deals, seed)
    finally:
        BOTS.pop("_iter_a", None)
        BOTS.pop("_iter_b", None)
    return mean_and_margin(st.diffs)


def _hybrid_chunk(job: tuple) -> object:
    """Un morceau de duel « bot hybride avec le réseau a » contre « bot hybride avec le réseau b »."""
    a, b, prise, worlds, seed, n = job
    os.environ["BELOTA_PIMC_THREADS"] = "1"
    from ..agents import BOTS
    from ..evaluation import team_duel
    from ..hybrid import HybridAgent

    def make(net):
        return lambda s: HybridAgent(net, s, worlds=worlds, threads=1, bidding="apprise" if prise else "reseau",
                                     bid_net=prise)

    BOTS["_hyb_a"], BOTS["_hyb_b"] = ("candidat", make(a)), ("actuel", make(b))
    return team_duel(("_hyb_a", "_hyb_a"), ("_hyb_b", "_hyb_b"), n, seed)


def duel_hybrids(a: Path, b: Path, deals: int, workers: int, seed: int = 0, worlds: int = 32,
                 progress=None, should_stop=None) -> tuple[float, float]:
    """Écart moyen (et marge) du bot hybride construit sur le réseau a contre celui construit sur b
    (même prise : le réseau de prise s'il existe), en donnes dupliquées, sur plusieurs cœurs.
    Plus lent que `duel_nets`, mais mesure ce qui compte : la force du bot hybride."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from ..evaluation import mean_and_margin, merge_stats

    prise = models_dir() / "prise" / "prise.bin"
    prise_s = str(prise) if prise.exists() else None
    size = 20
    jobs = [(str(ensure_bin(a)), str(ensure_bin(b)), prise_s, worlds, seed * 100_003 + i, min(size, deals - i * size))
            for i in range((deals + size - 1) // size)]
    total, done = None, 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_hybrid_chunk, j) for j in jobs]
        for f in as_completed(futs):
            st = f.result()
            total = st if total is None else merge_stats(total, st)
            done += 1
            if progress:
                progress(done, len(jobs))
            if should_stop and should_stop():
                for g in futs:
                    g.cancel()
                break
    return mean_and_margin(total.diffs) if total else (0.0, 0.0)


def iterate(rounds: int = 1, deals: int = 20000, worlds: int = 24, epochs: int = 15, rl_iterations: int = 0,
            duel_deals: int = 4000, workers: int | None = None, strong: float = 0.5, window: int = 3,
            lr: float = 3e-4, job=None, log=print, resume: bool = False, skip: int = 0,
            size: int = 0, selection: str = "hybride", derived: bool = False) -> list[dict]:
    """size : taille du réseau candidat. 0 (ou la taille actuelle) : le candidat part du réseau
    actuel. Une autre taille : un réseau neuf de cette taille, entraîné sur les données des
    derniers tours (il lui faut beaucoup de données : augmenter `deals`).
    selection : « reseau » (duel des réseaux seuls, rapide) ou « hybride » (duel des bots hybrides
    construits sur chaque réseau : plus lent, mais c'est la force de l'hybride qui compte).
    derived : le candidat reçoit les 46 entrées dérivées (GUIDE 6.15) ; s'il part du réseau
    actuel, celui-ci est élargi (les nouvelles entrées partent de 0). Une fois un tel réseau
    adopté, les tours suivants les gardent, même sans cette option."""
    import torch

    from .ppo import Config
    from .ppo import train as train_rl
    from .train import train as train_imitation

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    history = []
    log_path = models_dir() / "iteration" / "historique.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for k in range(skip + 1, rounds + 1):
        if job is not None and job.should_stop():
            break
        base = (k - 1 - skip) / (rounds - skip)
        span = 1 / (rounds - skip)

        def step(label: str, a: float, b: float, k=k, base=base, span=span) -> Step:
            return Step(job, f"Tour {k}/{rounds} · {label}", base + span * a, span * (b - a), tag=f"(tour {k})")

        current = best_network()
        hidden = torch.load(current, map_location="cpu", weights_only=False)["hidden"]
        fresh = bool(size) and size != hidden  # nouvelle taille : réseau neuf
        if fresh:
            hidden = size
        belief = models_dir() / "croyance" / "croyance.bin"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        data = DATA_ROOT / f"iteration-{stamp}"
        t0 = time.time()
        todo, already = deals, 0
        # Reprise après une pause : on continue la génération interrompue, dans le même dossier.
        # (Les paquets écrits avant cette version ne disent pas leur nombre de donnes : 50.)
        olds = sorted(p for p in DATA_ROOT.glob("iteration-*") if p.is_dir())
        part = partial(olds, legacy=50) if resume and k == skip + 1 else None
        if part:
            data, already = part
            todo = max(0, deals - already)
            log(f"Tour {k} : reprise de {data.name} ({already} donnes déjà jouées, encore {todo})")

        # 1. Le bot hybride joue (l'étape la plus longue).
        s = step("1/4 génération par le bot hybride", 0.0, 0.7)
        s.update(phase=f"{deals} donnes sur {workers} cœurs", done=0, total=1, force=True)
        if already:
            # La barre repart de là où elle en était (et le temps restant ne compte que la suite).
            s.update(phase=f"reprise : {already} donnes déjà jouées, encore {todo}", done=already, total=deals,
                     force=True)
            if job is not None and hasattr(job, "data"):
                job.offset = job.data.get("done") or 0
                job.write(force=True)  # temps restant recalculé tout de suite (sans la partie déjà faite)
        # Petits paquets : une donne du bot hybride est lente, la barre avance ainsi régulièrement.
        shard = max(5, min(50, deals // (workers * 20) or 5))
        n = generate(todo, data, workers, worlds, deals_per_shard=shard, teacher_net=str(ensure_bin(current)),
                     teacher_belief=str(belief) if belief.exists() else None, should_stop=s.should_stop,
                     progress=lambda d, t, samples, s=s, a=already, td=todo: (
                         s.update(phase=f"{samples} décisions", done=a + td * d / t, total=deals),
                         s.point("Donnes jouées par le bot hybride", "donnes", s.minutes(), td * d / t, fmt="int",
                                 x_label="minutes écoulées (pauses non comprises)", cumulative=True)))
        if s.should_stop():
            break
        mark_done(data, deals)
        n = samples_in(data)
        log(f"Tour {k} : {n} décisions du bot hybride ({(time.time() - t0) / 60:.0f} min)")

        # 2. Imitation.
        s = step("2/4 imitation", 0.7, 0.75)
        work = models_dir() / "iteration"  # sous-dossier : les candidats n'apparaissent pas comme bots
        work.mkdir(parents=True, exist_ok=True)
        cand = work / "candidat.pt"
        # Le candidat part du réseau actuel (il garde ce qu'il sait déjà) et apprend sur les
        # données des derniers tours (fenêtre glissante : pas seulement les 20 000 dernières donnes).
        sets = recent_datasets(window)
        res = train_imitation(sets, out=cand, epochs=epochs, hidden=hidden, lr=1e-3 if fresh else lr,
                              init=None if fresh else current, job=s, keep_version=False, derived=derived)
        acc = res["history"][-1]["val_accuracy"] if res.get("history") else None
        log(f"Tour {k} : imitation sur {len(sets)} jeu(x) de données, précision {acc:.1%}" if acc is not None else f"Tour {k} : imitation")
        if s.should_stop():
            break

        # 3. Renforcement.
        s = step("3/4 renforcement", 0.75, 0.97)
        cand_rl = work / "candidat_rl.pt"
        if rl_iterations > 0:
            train_rl(Config(iterations=rl_iterations, workers=workers, strong_prob=strong), start=cand, out=cand_rl,
                     log_path=work / "train_log.jsonl", keep_version=False, job=s)
        else:
            shutil.copy2(cand, cand_rl)
        if s.should_stop():
            break

        # 4. Comparaison : réseaux seuls (rapide) ou bots hybrides (plus juste).
        s = step("4/4 comparaison", 0.97, 1.0)
        if selection == "hybride":
            s.update(phase=f"duel des bots hybrides, {duel_deals} donnes", done=0, total=1, force=True)
            mean, margin = duel_hybrids(cand_rl, current, duel_deals, workers, seed=k,
                                        progress=lambda d, t, s=s: s.update(done=d, total=t),
                                        should_stop=s.should_stop)
        else:
            s.update(phase=f"duel de {duel_deals} donnes", done=0, total=1, force=True)
            mean, margin = duel_nets(cand_rl, current, duel_deals, seed=k)
        # Adopté seulement s'il gagne nettement (plus de la moitié de la marge d'erreur) : sinon
        # on adopterait des réseaux « meilleurs » par simple chance.
        promoted = mean > margin / 2
        row = {"tour": k, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "donnees": data.name, "decisions": n,
               "selection": selection,
               "precision_imitation": acc, "ecart": mean, "marge": margin, "adopte": promoted,
               "minutes": round((time.time() - t0) / 60, 1)}
        if promoted:
            # Le candidat devient le réseau actuel (les anciens restent dans models/versions).
            for src, name in ((cand, "reseau"), (cand_rl, "reseau_rl")):
                dst = models_dir() / f"{name}.pt"
                if dst.exists():
                    save_version(dst, name)
                shutil.copy2(src, dst)
                ensure_bin(dst)
        if job is not None:
            job.point("Candidat contre réseau actuel", "écart", k, mean, fmt="pts", x_label="tour")
        log(f"Tour {k} : candidat contre réseau actuel {mean:+.1f} ± {margin:.1f} → "
            + ("adopté" if promoted else "gardé l'ancien"))
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        history.append(row)
        s.update(done=1, total=1, force=True)
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Itération experte : le bot hybride devient le professeur du réseau")
    parser.add_argument("--tours", type=int, default=1)
    parser.add_argument("--donnes", type=int, default=20000, help="donnes jouées par le bot hybride à chaque tour")
    parser.add_argument("--mondes", type=int, default=24, help="mondes de la recherche hybride")
    parser.add_argument("--epochs", type=int, default=15)
    # Renforcement : 0 par défaut. Mesuré le 13/12 : après l'imitation, 300 itérations de
    # renforcement font perdre 7 points par donne au candidat (il « oublie » le bot hybride).
    parser.add_argument("--iterations", type=int, default=0, help="itérations de renforcement à chaque tour (0 conseillé)")
    parser.add_argument("--duel", type=int, default=4000, help="donnes du duel candidat contre réseau actuel")
    parser.add_argument("--forts", type=float, default=0.5, help="part d'adversaires forts pendant le renforcement")
    parser.add_argument("--fenetre", type=int, default=3, help="nombre de derniers jeux de données utilisés")
    parser.add_argument("--lr", type=float, default=3e-4, help="vitesse d'apprentissage de l'imitation")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--reprendre", action="store_true", help="continuer la génération interrompue (pause)")
    parser.add_argument("--deja", type=int, default=0, help="tours déjà faits avant une pause (reprise)")
    parser.add_argument("--taille", type=int, default=0,
                        help="taille du réseau candidat (0 : celle du réseau actuel, qu'il continue)")
    parser.add_argument("--selection", choices=["reseau", "hybride"], default="hybride",
                        help="duel de sélection : réseaux seuls (rapide) ou bots hybrides (plus juste)")
    parser.add_argument("--derivees", action="store_true",
                        help="candidat à entrées dérivées (530 entrées, GUIDE 6.15)")
    parser.add_argument("--status", default=None)
    parser.add_argument("--stop-file", default=None)
    args = parser.parse_args()
    from .jobs import Progress

    job = Progress(args.status, args.stop_file, "iterate")
    job.update(phase="Démarrage", done=0, total=1000, force=True)
    try:
        hist = iterate(args.tours, args.donnes, args.mondes, args.epochs, args.iterations, args.duel,
                       args.workers, args.forts, args.fenetre, args.lr, job=job, resume=args.reprendre, skip=args.deja, size=args.taille,
                       selection=args.selection, derived=args.derivees, log=lambda m: print(m, flush=True))
    except Exception as e:
        job.finish("error", phase=f"Erreur : {e}")
        raise
    adopted = sum(r["adopte"] for r in hist)
    job.finish("stopped" if job.should_stop() else "done",
               phase=f"{len(hist)} tour(s) terminé(s), {adopted} nouveau(x) réseau(x) adopté(s)", rounds_done=args.deja + len(hist))


if __name__ == "__main__":
    main()
