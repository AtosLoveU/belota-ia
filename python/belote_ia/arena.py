"""L'arène : classer tous les bots avec un score Elo, et mesurer chacun avec un partenaire humain.

Deux classements :

1. **Elo (bot contre bot)** : chaque paire de bots joue un duel en donnes dupliquées (chaque
   équipe = deux exemplaires du même bot). Une donne dupliquée est « gagnée » par le bot qui y
   marque le plus de points. À partir de toutes ces victoires, on calcule la force de chaque bot
   (modèle de Bradley-Terry), traduite en points Elo. Le bot « Règles » sert de repère et vaut
   1500. Un écart de 200 points Elo signifie que le plus fort gagne environ 76 % des donnes
   dupliquées.

2. **Avec un partenaire humain moyen** : chaque bot joue avec un partenaire « Joueur moyen »
   contre une équipe de deux « Joueurs moyens ». On mesure les points gagnés par donne par
   rapport à cette équipe de référence. C'est ce qui compte pour jouer en ligne avec des humains.

Les résultats s'accumulent dans la base `data/belota.db`. Chaque résultat est marqué de la
« version » de ses deux bots (la date des réseaux qu'ils utilisent) : quand un réseau est
réentraîné, les anciens résultats des bots qui l'utilisent sont ignorés automatiquement. Un
tournoi ne joue que ce qui manque : pour chaque paire de bots choisis, les donnes qui manquent
pour atteindre l'objectif (par exemple 200 donnes par paire). Ajouter un bot ne fait donc jouer
que ses duels.

En ligne de commande :
    python -m belote_ia.arena --deals 200 --workers 8
"""

from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from itertools import combinations

from .agents import BOTS
from .evaluation import team_duel

ANCHOR_BOT = "regles"
ANCHOR_ELO = 1500.0
#: Partenaire et adversaires de référence pour le classement « avec un partenaire humain ».
REFERENCE_PARTNER = "moyen"
REFERENCE_TEAM = ("moyen", "moyen")

MODE_ELO = "elo"
MODE_PARTNER = "partenaire"


@dataclass
class PairResult:
    """Résultat d'un duel entre deux « joueurs » de l'arène."""

    mode: str
    bot_a: str
    bot_b: str
    deals: int
    wins_a: int
    ties: int
    wins_b: int
    sum_diff: float      # somme des écarts de points (A − B)
    sum_sq: float        # somme des carrés des écarts (pour la marge d'erreur)
    version_a: str | None = None  # versions des bots au moment du duel (voir bot_version)
    version_b: str | None = None


#: Bots lents, exclus des tournois sauf demande explicite.
SLOW_BOTS = {"pimc", "pimc_croyance"}

#: À changer quand le code des bots hybrides change (leurs anciens résultats ne comptent plus).
HYBRID_CODE = "fin5"

#: Bots cochés par défaut dans le Laboratoire (un ou deux par famille).
DEFAULT_SELECTION = ["regles", "bon", "moyen", "debutant", "reseau_rl", "hybride_regles", "hybride_apprise",
                     "hybride_apprise_croyance"]


def bot_cost(bot: str) -> float:
    """Durée relative d'une donne pour ce bot (pour ordonner les duels et estimer le temps)."""
    if bot in SLOW_BOTS:
        return 10.0
    if bot == "hybride_recherche":
        return 5.0
    if bot.startswith("hybride"):
        cost = 4.0 if "m128" in bot else 2.0 if "m64" in bot else 1.0
        return cost * 1.6 if "inference" in bot else cost
    return 0.02


def bot_version(bot: str) -> str:
    """Version d'un bot : « 1 » s'il ne dépend que du code, sinon la date des fichiers de réseaux
    qu'il utilise. Quand elle change, ses anciens résultats ne comptent plus."""
    from .neural import models_dir

    if bot == "reference":
        bot = REFERENCE_PARTNER
    md = models_dir()

    def stamp(p) -> str:
        return str(int(p.stat().st_mtime)) if p.exists() else "-"

    if bot.startswith("v_"):
        return "v"  # copie datée : ne change jamais
    if bot in ("reseau", "reseau_rl"):
        return stamp(md / f"{bot}.pt")
    if bot.startswith("net_"):
        return stamp(md / f"{bot[4:]}.pt")
    if bot.startswith("hybride"):
        best = next((md / f"{n}.pt" for n in ("reseau_rl", "reseau") if (md / f"{n}.pt").exists()), md / "reseau.pt")
        parts = [HYBRID_CODE, stamp(best)]
        if "croyance" in bot:
            parts.append(stamp(md / "croyance" / "croyance.bin"))
        if "apprise" in bot:
            name = "prise_hybride.bin" if bot.endswith("_hyb") else "prise_humain.bin" if bot.endswith("_humain") else "prise.bin"
            parts.append(stamp(md / "prise" / name))
        return "-".join(parts)
    if bot == "pimc_croyance":
        return "c" + stamp(md / "croyance" / "croyance.bin")
    return "1"


def current_pairs(pairs: Iterable[PairResult]) -> list[PairResult]:
    """Les résultats encore valables (versions des bots inchangées). Les anciens résultats sans
    version comptent seulement pour les bots qui ne dépendent que du code (règles, PIMC…)."""
    cache: dict[str, str] = {}

    def ok(bot: str, ver: str | None) -> bool:
        cur = cache.setdefault(bot, bot_version(bot))
        return ver == cur or (ver is None and cur == "1")

    return [p for p in pairs if ok(p.bot_a, p.version_a) and ok(p.bot_b, p.version_b)]


def pair_key(mode: str, a: str, b: str) -> tuple:
    return (mode, a, b) if mode == MODE_PARTNER else (mode, *sorted((a, b)))


def missing_jobs(bots: list[str], target: int, existing: Iterable[PairResult], include_partner: bool = True,
                 seed: int | None = None) -> list[tuple]:
    """Les duels à jouer pour que chaque paire atteigne `target` donnes (résultats valables)."""
    have: dict[tuple, int] = {}
    for p in existing:
        k = pair_key(p.mode, p.bot_a, p.bot_b)
        have[k] = have.get(k, 0) + p.deals
    rng = random.Random(seed)
    jobs = []
    wanted = [(MODE_ELO, a, b) for a, b in combinations(bots, 2)]
    if include_partner:
        wanted += [(MODE_PARTNER, a, "reference") for a in bots]
    for mode, a, b in wanted:
        need = target - have.get(pair_key(mode, a, b), 0)
        # Chaque paire est jouée par morceaux (50 donnes, 20 avec un bot lent), enregistrés dès
        # qu'ils sont finis : une pause ne perd que les morceaux en cours.
        size = 20 if max(bot_cost(a), bot_cost(b)) >= 1.0 else 50
        while need > 0:
            n = min(size, need)
            jobs.append((mode, a, b, n, rng.getrandbits(32)))
            need -= n
    return jobs


def is_version(bot: str) -> bool:
    """Anciennes versions datées des réseaux (« v_… »), exclues des tournois sauf demande."""
    return bot.startswith("v_")


def default_bots(with_slow: bool = False, with_versions: bool = False) -> list[str]:
    return [b for b in BOTS
            if (with_slow or b not in SLOW_BOTS) and (with_versions or not is_version(b))]


#: Compteur des donnes jouées (rapides, avec un bot lent), partagé entre les processus de calcul
#: pour afficher l'avancement donne par donne.
_counter = None


def _init_counter(counter) -> None:
    global _counter
    _counter = counter


def _count(slow: bool) -> None:
    if _counter is None:
        return
    lock = getattr(_counter, "get_lock", None)
    if lock is None:
        _counter[int(slow)] += 1
    else:
        with lock():
            _counter[int(slow)] += 1


def is_slow_pair(job: tuple) -> bool:
    """Duel « lent » (avec un PIMC ou un bot hybride) : compté à part pour estimer le temps."""
    return max(bot_cost(job[1]), bot_cost(job[2])) >= 1.0


def _run_pair(job: tuple[str, str, str, int, int], should_stop: Callable[[], bool] | None = None) -> PairResult:
    """Joue un duel (fonction séparée pour pouvoir tourner dans un autre processus)."""
    mode, a, b, n, seed = job
    # Les duels tournent déjà en parallèle : chaque bot PIMC n'utilise qu'un cœur.
    os.environ["BELOTA_PIMC_THREADS"] = "1"
    slow = is_slow_pair(job)

    def tick(done: int, total: int) -> None:
        _count(slow)

    if mode == MODE_ELO:
        st = team_duel((a, a), (b, b), n, seed, progress=tick, should_stop=should_stop)
    else:
        st = team_duel((a, REFERENCE_PARTNER), REFERENCE_TEAM, n, seed, progress=tick, should_stop=should_stop)
    return PairResult(mode, a, b, st.deals, st.wins_a, st.ties, st.wins_b,
                      sum(st.diffs), sum(x * x for x in st.diffs))


def _kill_pool(pool: ProcessPoolExecutor) -> None:
    """Arrête tout de suite les processus de calcul (un duel avec le PIMC peut durer longtemps)."""
    if hasattr(pool, "kill_workers"):  # Python 3.14 et plus
        pool.kill_workers()
        return
    for p in list((getattr(pool, "_processes", None) or {}).values()):
        p.kill()


def run_tournament(
    bots: Iterable[str] | None = None,
    deals_per_pair: int = 200,
    workers: int | None = None,
    include_partner: bool = True,
    seed: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    status: Callable[[dict], None] | None = None,
    jobs: list[tuple] | None = None,
    on_result: Callable[[PairResult], None] | None = None,
) -> list[PairResult]:
    """Fait jouer toutes les paires de bots (et le classement avec partenaire).

    workers : nombre de processus en parallèle (par défaut : tous les cœurs sauf un).
    Chaque cœur du processeur joue un duel différent en même temps.
    progress(duels faits, duels en tout) ; status(dict) : avancement détaillé, donne par donne,
    avec une estimation du temps restant (environ deux fois par seconde).
    jobs : duels à jouer (par défaut toutes les paires, `deals_per_pair` donnes chacune) ;
    on_result(résultat) : appelé dès qu'un duel est fini (pour l'enregistrer aussitôt).
    """
    bots = list(bots) if bots is not None else default_bots()
    for b in bots:
        if b not in BOTS:
            raise ValueError(f"bot inconnu : {b}")
    if jobs is None:
        jobs = missing_jobs(bots, deals_per_pair, [], include_partner, seed)
    versions = {b: bot_version(b) for b in {*bots, "reference"} | {j[1] for j in jobs} | {j[2] for j in jobs}}

    def finished(r: PairResult) -> None:
        r.version_a, r.version_b = versions[r.bot_a], versions[r.bot_b]
        results.append(r)
        if on_result is not None:
            on_result(r)

    # Les duels les plus longs (PIMC, hybrides) d'abord : ils tournent en même temps dès le début,
    # au lieu de finir seuls à la fin pendant que les autres cœurs attendent.
    jobs = sorted(jobs, key=lambda j: -(bot_cost(j[1]) + bot_cost(j[2])) * j[3])
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    results: list[PairResult] = []
    total = len(jobs)
    totals = [0, 0]  # donnes à jouer : rapides, avec un bot lent
    for j in jobs:
        totals[int(is_slow_pair(j))] += j[3]
    t0 = time.time()

    def report(counter, parallel: bool = True) -> None:
        if status is None:
            return
        done = [counter[0], counter[1]]
        elapsed = time.time() - t0
        # Durée moyenne d'une donne, par catégorie (rapide / avec un bot lent). Pour une catégorie
        # pas encore commencée, on prend celle de l'autre (estimation prudente).
        per = [elapsed / d if d else None for d in done]
        if per[0] is None:
            per[0] = per[1]
        if per[1] is None:
            per[1] = per[0]
        if per[0] is None:
            eta = None
        else:
            rem = [(totals[k] - done[k]) * per[k] for k in (0, 1)]
            # en parallèle les deux catégories avancent en même temps ; en série, l'une après l'autre
            eta = max(rem) if parallel else sum(rem)
        status({"done": len(results), "total": total, "deals_done": done[0] + done[1],
                "deals_total": totals[0] + totals[1], "elapsed": round(elapsed), "eta": None if eta is None else round(eta)})

    from .evaluation import Cancelled

    stop = should_stop or (lambda: False)
    if workers <= 1:
        local = [0, 0]
        _init_counter(local)
        last = [0.0]

        def stop_and_report() -> bool:
            if time.time() - last[0] > 0.5:
                last[0] = time.time()
                report(local, parallel=False)
            return stop()

        try:
            for job in jobs:
                if stop():
                    raise Cancelled
                finished(_run_pair(job, stop_and_report))  # (l'arrêt est vérifié à chaque donne)
                if progress:
                    progress(len(results), total)
                report(local, parallel=False)
        finally:
            _init_counter(None)
        return results
    try:
        from .neural.workers import single_thread_children

        single_thread_children()  # un seul fil de calcul (numpy, PyTorch) par processus
        import multiprocessing as mp

        counter = mp.Array("i", 2)  # partagé avec les processus de calcul
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_counter, initargs=(counter,))
        try:
            pending = {pool.submit(_run_pair, j) for j in jobs}
            while pending:
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for f in done:
                    finished(f.result())
                    if progress:
                        progress(len(results), total)
                report(counter)
                if stop():
                    _kill_pool(pool)
                    raise Cancelled
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    except (OSError, RuntimeError):
        # Si les processus parallèles ne sont pas disponibles, on joue tout à la suite.
        results.clear()
        for job in jobs:
            finished(_run_pair(job))
            if progress:
                progress(len(results), total)
    return results


# ---------------------------------------------------------------------------- classements


def elo_ratings(pairs: Iterable[PairResult]) -> list[dict]:
    """Classement Elo à partir de tous les duels bot contre bot (modèle de Bradley-Terry).

    Chaque donne dupliquée compte comme une partie : victoire, défaite ou égalité (demi-victoire).
    On ajoute une égalité fictive par paire pour éviter les valeurs infinies quand un bot ne
    gagne jamais (par exemple le bot aléatoire).
    """
    wins: dict[tuple[str, str], float] = {}
    games: dict[tuple[str, str], float] = {}
    deals_played: dict[str, int] = {}
    for p in pairs:
        if p.mode != MODE_ELO:
            continue
        a, b = p.bot_a, p.bot_b
        wa = p.wins_a + 0.5 * p.ties
        wb = p.wins_b + 0.5 * p.ties
        wins[(a, b)] = wins.get((a, b), 0.0) + wa
        wins[(b, a)] = wins.get((b, a), 0.0) + wb
        games[(a, b)] = games.get((a, b), 0.0) + p.deals
        games[(b, a)] = games.get((b, a), 0.0) + p.deals
        deals_played[a] = deals_played.get(a, 0) + p.deals
        deals_played[b] = deals_played.get(b, 0) + p.deals
    names = sorted(deals_played)
    if not names:
        return []
    for a in names:
        for b in names:
            if a != b and (a, b) in games:
                wins[(a, b)] += 0.5  # égalité fictive (régularisation)
                games[(a, b)] += 1.0

    # Algorithme itératif classique (Hunter, 2004) : force_i = victoires_i / Σ_j n_ij / (force_i + force_j)
    strength = {n: 1.0 for n in names}
    for _ in range(2000):
        new = {}
        for i in names:
            w = sum(wins.get((i, j), 0.0) for j in names if j != i)
            denom = sum(games.get((i, j), 0.0) / (strength[i] + strength[j]) for j in names if j != i)
            new[i] = w / denom if denom > 0 else strength[i]
        norm = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        new = {k: v / norm for k, v in new.items()}
        delta = max(abs(math.log(new[k] / strength[k])) for k in names)
        strength = new
        if delta < 1e-10:
            break

    scale = 400 / math.log(10)
    anchor = math.log(strength[ANCHOR_BOT]) if ANCHOR_BOT in strength else sum(math.log(v) for v in strength.values()) / len(names)
    out = []
    for i in names:
        # Marge d'erreur approchée (information de Fisher), à 95 %.
        info = sum(
            games.get((i, j), 0.0) * strength[i] * strength[j] / (strength[i] + strength[j]) ** 2
            for j in names if j != i
        )
        se = 1 / math.sqrt(info) if info > 0 else float("inf")
        out.append({
            "bot": i,
            "name": BOTS[i][0] if i in BOTS else i,
            "elo": ANCHOR_ELO + scale * (math.log(strength[i]) - anchor),
            "margin": 1.96 * scale * se,
            "deals": deals_played[i],
        })
    out.sort(key=lambda r: -r["elo"])
    return out


def partner_ratings(pairs: Iterable[PairResult]) -> list[dict]:
    """Points gagnés par donne avec un partenaire « Joueur moyen » contre deux « Joueurs moyens »."""
    acc: dict[str, list[float]] = {}
    for p in pairs:
        if p.mode != MODE_PARTNER:
            continue
        a = acc.setdefault(p.bot_a, [0, 0.0, 0.0])
        a[0] += p.deals
        a[1] += p.sum_diff
        a[2] += p.sum_sq
    out = []
    for bot, (n, s, sq) in acc.items():
        mean = s / n
        var = max(0.0, (sq - n * mean * mean) / max(1, n - 1))
        out.append({
            "bot": bot,
            "name": BOTS[bot][0] if bot in BOTS else bot,
            "mean_diff": mean,
            "margin": 1.96 * math.sqrt(var / n),
            "deals": n,
        })
    out.sort(key=lambda r: -r["mean_diff"])
    return out


def _main() -> None:
    import argparse

    from .records import DEFAULT_PATH, GameRecorder

    parser = argparse.ArgumentParser(description="Tournoi entre tous les bots et classement Elo")
    parser.add_argument("--deals", type=int, default=200,
                        help="objectif de donnes dupliquées par paire (seules celles qui manquent sont jouées)")
    parser.add_argument("--workers", type=int, default=None, help="processus en parallèle")
    parser.add_argument("--bots", default=None, help="liste séparée par des virgules (par défaut : la sélection habituelle)")
    parser.add_argument("--tous", action="store_true", help="tous les bots sauf les lents")
    parser.add_argument("--avec-pimc", action="store_true", help="inclure le bot PIMC (beaucoup plus lent)")
    parser.add_argument("--avec-versions", action="store_true", help="inclure les anciennes versions des réseaux")
    parser.add_argument("--db", default=str(DEFAULT_PATH))
    parser.add_argument("--no-save", action="store_true", help="ne pas enregistrer dans la base")
    args = parser.parse_args()

    if args.bots:
        bots = args.bots.split(",")
    elif args.tous:
        bots = default_bots(args.avec_pimc, args.avec_versions)
    else:
        bots = [b for b in DEFAULT_SELECTION if b in BOTS] + (["pimc"] if args.avec_pimc else [])
    rec = None if args.no_save else GameRecorder(args.db)
    existing = current_pairs(rec.arena_pairs()) if rec else []
    jobs = missing_jobs(bots, args.deals, existing)
    run_id = rec.start_arena_run(args.deals) if rec and jobs else None

    def show(done: int, total: int) -> None:
        print(f"\r  {done}/{total} duels", end="", flush=True)

    print("Tournoi en cours…")
    results = run_tournament(bots, args.deals, args.workers, progress=show, jobs=jobs,
                             on_result=(lambda r: rec.record_arena_pair(run_id, r)) if run_id else None)
    print()
    if rec:
        results = current_pairs(rec.arena_pairs())
        print(f"Résultats ajoutés à {args.db} (classement calculé sur tous les résultats encore valables).")
    print("\nClassement Elo (Règles = 1500)")
    for k, r in enumerate(elo_ratings(results), 1):
        print(f"  {k}. {r['name']:<14} {r['elo']:7.0f} ± {r['margin']:.0f}   ({r['deals']} donnes)")
    print(f"\nAvec un partenaire « {BOTS[REFERENCE_PARTNER][0]} », contre deux « {BOTS[REFERENCE_PARTNER][0]} »")
    for r in partner_ratings(results):
        print(f"  {r['name']:<14} {r['mean_diff']:+6.1f} ± {r['margin']:.1f} points par donne")


if __name__ == "__main__":
    _main()
