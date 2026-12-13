"""Prise selon le score de la partie.

Les autres réseaux de prise ne voient que la donne en cours : ils cherchent à rapporter le plus de
points en moyenne sur cette donne. C'est presque toujours la bonne idée, sauf en fin de partie :
mené 300 à 480, mieux vaut tenter une prise risquée ; en tête 480 à 300, mieux vaut éviter de
chuter. Ce réseau voit aussi le score des deux équipes et les points en litige, et il apprend la
probabilité de **gagner la partie** selon chaque enchère.

1. **Données.** On tire un score de départ au hasard (souvent proche de la fin), puis on joue la
   partie jusqu'au bout (en 501) : le jeu de la carte par le réseau seul (rapide), les enchères
   par la prise apprise, sauf une fois sur trois au hasard (exploration). Chaque enchère est notée
   +1 si l'équipe de celui qui l'a faite gagne la partie, −1 sinon.
2. **Apprentissage.** Même réseau que pour la prise apprise, avec 5 nombres de plus en entrée :
   mon score, celui des adversaires, ce qui manque à chacun pour gagner, les points en litige.
3. **Sélection.** Des parties complètes (de 0 à 501) entre la prise selon le score et la prise
   apprise, avec les mêmes donnes des deux côtés (équipes échangées) : part de parties gagnées.

    python -m belote_ia.neural.scorebid
"""

from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .._moteur import Deal, Rules, RustNet, canonical_action
from ..agents import Agent
from . import models_dir
from .bidnet import QBidder, train

DATA_ROOT = Path("data") / "prise_score"
TARGET = 501
CONTEXT_SIZE = 5


def score_path() -> Path:
    return models_dir() / "prise" / "prise_score.pt"


def context(team: int, scores: list[int], pot: int, target: int = TARGET) -> list[float]:
    """Le score de la partie vu par une équipe : 5 nombres entre 0 et ~1."""
    me, opp = scores[team], scores[1 - team]
    return [min(me, 2 * target) / target, min(opp, 2 * target) / target,
            max(0, target - me) / target, max(0, target - opp) / target, min(pot, 400) / 162]


class MatchState:
    """Le score d'une partie (comme Match dans le moteur) : points, litige en attente, gagnant."""

    def __init__(self, scores: list[int] | None = None, pot: int = 0, dealer: int = 0, target: int = TARGET) -> None:
        self.scores = list(scores or [0, 0])
        self.pot, self.dealer, self.target = pot, dealer, target
        self.winner: int | None = None

    def record(self, out: dict) -> None:
        pts = out["points"]
        self.scores = [self.scores[0] + pts[0], self.scores[1] + pts[1]]
        if out["kind"] == "litige":
            self.pot += out.get("litige_points", 0)
        elif out["kind"] != "redistribution" and pts[0] != pts[1]:
            self.scores[0 if pts[0] > pts[1] else 1] += self.pot
            self.pot = 0
        self.dealer = (self.dealer + 1) % 4
        a, b = self.scores
        if (a >= self.target or b >= self.target) and a != b:
            self.winner = 0 if a > b else 1


class ScoreBidder(Agent):
    """Enchères selon la donne ET le score de la partie (lu dans `state`, une MatchState)."""

    def __init__(self, path: str | Path, state: MatchState) -> None:
        self.net, self.state = RustNet(str(path)), state

    def choose(self, obs: dict) -> int:
        x = list(obs["features"]) + context(obs["seat"] % 2, self.state.scores, self.state.pot, self.state.target)
        q = self.net.forward(x)[0]
        perm = obs["suit_perm"]
        return max(obs["legal_actions"], key=lambda a: q[canonical_action(a, perm)])


class MixBidder(Agent):
    """Prise apprise d'habitude, prise selon le score seulement en fin de partie (une équipe à
    `threshold` points ou plus, ou des points en litige)."""

    def __init__(self, score_path: str | Path, base_path: str | Path, state: MatchState, threshold: int = 350) -> None:
        self.score, self.base, self.state, self.threshold = ScoreBidder(score_path, state), QBidder(base_path), state, threshold

    def choose(self, obs: dict) -> int:
        late = max(self.state.scores) >= self.threshold or self.state.pot > 0
        return (self.score if late else self.base).choose(obs)


class MatchBot(Agent):
    """Enchères par `bidder`, annonces et jeu de la carte par le réseau de jeu (rapide)."""

    def __init__(self, net: str, bidder: Agent) -> None:
        from ..hybrid import RustNetAgent

        self.player, self.bidder = RustNetAgent(net), bidder

    def choose(self, obs: dict) -> int:
        if obs["phase"] == "jeu" or len(obs["legal_actions"]) == 1:
            return self.player.choose(obs)
        return self.bidder.choose(obs)


def random_start(rng: random.Random) -> tuple[list[int], int]:
    """Score de départ : parfois 0-0, souvent proche de la fin (là où le score compte)."""
    r = rng.random()
    if r < 0.1:
        scores = [0, 0]
    elif r < 0.6:
        scores = [rng.randint(250, 495), rng.randint(250, 495)]
    else:
        scores = [rng.randint(0, 495), rng.randint(0, 495)]
    pot = rng.choice([0] * 6 + [rng.randint(80, 170)])
    return scores, pot


def _work(job: tuple) -> tuple[str, int]:
    seed, n_matches, eps, net, base, path = job
    from ..heuristic import HeuristicAgent

    rng = random.Random(seed)
    rules = Rules()
    X, A, Y = [], [], []
    for _ in range(n_matches):
        scores, pot = random_start(rng)
        st = MatchState(scores, pot, rng.randrange(4))
        log: list[tuple[np.ndarray, int, int]] = []

        class Explorer(Agent):
            def __init__(self, bidder: Agent) -> None:
                self.bidder = bidder

            def choose(self, obs: dict) -> int:
                legal = obs["legal_actions"]
                a = rng.choice(legal) if rng.random() < eps else self.bidder.choose(obs)
                team = obs["seat"] % 2
                x = np.asarray(list(obs["features"]) + context(team, st.scores, st.pot), dtype=np.float16)  # noqa: B023
                log.append((x, canonical_action(a, obs["suit_perm"]), team))  # noqa: B023
                return a

        agents = []
        for _seat in range(4):
            bidder: Agent = QBidder(base) if base else HeuristicAgent("regles", rng.getrandbits(32))
            agents.append(MatchBot(net, Explorer(bidder)))
        deals = 0
        while st.winner is None and deals < 60:
            d = Deal.from_seed(rng.getrandbits(64), st.dealer, rules)
            while (p := d.current_player()) is not None:
                d.apply(agents[p].choose(d.observation(p)))
            st.record(d.outcome())
            deals += 1
        if st.winner is None:
            continue
        for x, a, team in log:
            X.append(x)
            A.append(a)
            Y.append(1.0 if team == st.winner else -1.0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=np.stack(X) if X else np.zeros((0, 0), np.float16),
                        action=np.asarray(A, dtype=np.int16), value=np.asarray(Y, dtype=np.float32),
                        deals=np.int32(n_matches))
    return path, len(A)


def generate(n_matches: int, net: str, base: str | None, out_dir: Path, workers: int, eps: float = 1 / 3,
             seed: int | None = None, progress=None, should_stop=None) -> int:
    from .workers import single_thread_children

    rng = random.Random(seed)
    per = max(5, min(200, n_matches // (workers * 20) or 5))
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%H%M%S")
    jobs, k, left = [], len(list(out_dir.glob("*.npz"))), n_matches
    while left > 0:
        n = min(per, left)
        jobs.append((rng.getrandbits(32), n, eps, net, base, str(out_dir / f"{stamp}-{k:05d}.npz")))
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


def _match_job(job: tuple) -> list[int]:
    """Parties dupliquées : pour chaque graine, deux parties (équipes échangées). Renvoie, pour
    chaque partie, 1 si la prise A a gagné, 0 sinon."""
    seed, n, net, a, b = job
    from ..heuristic import HeuristicAgent

    rules = Rules()
    out = []
    rng0 = random.Random(seed)
    for _ in range(n):
        s = rng0.getrandbits(32)
        for a_team in (0, 1):
            st = MatchState(dealer=s % 4)

            def bidder(spec):
                kind, path = spec
                if kind == "score":
                    return ScoreBidder(path, st)  # noqa: B023
                if kind == "mix":
                    return MixBidder(path[0], path[1], st, path[2])  # noqa: B023
                return QBidder(path) if kind == "prise" else HeuristicAgent("regles", s)  # noqa: B023 (utilisé tout de suite, dans le même tour de boucle)

            team_spec = {a_team: a, 1 - a_team: b}
            agents = [MatchBot(net, bidder(team_spec[p % 2])) for p in range(4)]
            rng = random.Random(s)
            deals = 0
            while st.winner is None and deals < 60:
                d = Deal.from_seed(rng.getrandbits(64), st.dealer, rules)
                while (p := d.current_player()) is not None:
                    d.apply(agents[p].choose(d.observation(p)))
                st.record(d.outcome())
                deals += 1
            out.append(1 if st.winner == a_team else 0)
    return out


def match_duel(net: str, a: tuple, b: tuple, n_pairs: int, workers: int, seed: int = 0,
               should_stop=None) -> tuple[float, float]:
    """Part de parties (de 0 à 501) gagnées par la prise `a` contre la prise `b`, et sa marge
    (95 %). a, b : ("score", fichier), ("prise", fichier) ou ("regles", None)."""
    rng = random.Random(seed)
    per = max(1, n_pairs // (workers * 4))
    jobs = []
    left = n_pairs
    while left > 0:
        jobs.append((rng.getrandbits(32), min(per, left), net, a, b))
        left -= per
    wins: list[int] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_match_job, j) for j in jobs]
        for f in as_completed(futures):
            if f.cancelled():
                continue
            wins += f.result()
            if should_stop and should_stop():
                for other in futures:
                    other.cancel()
    n = max(1, len(wins))
    p = sum(wins) / n
    return p, 1.96 * (p * (1 - p) / n) ** 0.5


def run(matches: int = 100000, epochs: int = 20, workers: int | None = None, duel_pairs: int = 2000,
        eps: float = 1 / 3, job=None, log=print) -> dict | None:
    import json
    import shutil

    from .export import bin_path, ensure_bin
    from .iterate import Step, best_network

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    net = str(ensure_bin(best_network()))
    base_pt = models_dir() / "prise" / "prise.pt"
    base = str(bin_path(base_pt)) if base_pt.exists() else None
    t0 = time.time()
    s = Step(job, "1/3 parties jouées", 0.0, 0.6)
    s.update(phase=f"{matches} parties (à partir de scores tirés au hasard)", done=0, total=1, force=True)
    out_dir = DATA_ROOT / time.strftime("%Y%m%d-%H%M%S")
    n = generate(matches, net, base, out_dir, workers, eps, should_stop=s.should_stop,
                 progress=lambda d, t, c: (s.update(phase=f"{c} enchères", done=d, total=t),
                                           s.point("Enchères enregistrées", "enchères", s.minutes(), c, fmt="int",
                                                   x_label="minutes écoulées", cumulative=True)))
    log(f"{n} enchères enregistrées ({(time.time() - t0) / 60:.0f} min)")
    if s.should_stop():
        return None
    s = Step(job, "2/3 apprentissage", 0.6, 0.85)
    cand = score_path().with_name("candidat_score.pt")
    res = train([out_dir], cand, epochs, job=s, log=log)
    if s.should_stop():
        return None
    s = Step(job, "3/3 parties de sélection", 0.85, 1.0)
    against = ("prise", base) if base else ("regles", None)
    s.update(phase=f"{2 * duel_pairs} parties contre la prise " + ("apprise" if base else "des règles"),
             done=0, total=1, force=True)
    p, margin = match_duel(net, ("score", str(bin_path(cand))), against, duel_pairs, workers, seed=1,
                           should_stop=s.should_stop)
    adopted = p - margin / 2 > 0.5
    if adopted:
        shutil.copy2(cand, score_path())
        shutil.copy2(bin_path(cand), bin_path(score_path()))
    row = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "donnees": out_dir.name, "encheres": n,
           "erreur": res["val_mse"], "reference": res["baseline_mse"], "parties_gagnees": p, "marge": margin,
           "adopte": adopted, "minutes": round((time.time() - t0) / 60, 1)}
    with open(score_path().with_name("historique_score.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    log(f"Parties gagnées contre la prise {'apprise' if base else 'des règles'} : {100 * p:.1f} % ± {100 * margin:.1f}"
        + (" → adopté" if adopted else " → pas adopté"))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Prise selon le score de la partie")
    parser.add_argument("--parties", type=int, default=100000, help="parties jouées (à partir de scores au hasard)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--duel", type=int, default=2000, help="paires de parties de la sélection")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--status", default=None)
    parser.add_argument("--stop-file", default=None)
    args = parser.parse_args()
    from .jobs import Progress

    job = Progress(args.status, args.stop_file, "scorebid")
    job.update(phase="Démarrage", done=0, total=1000, force=True)
    try:
        row = run(args.parties, args.epochs, args.workers, args.duel, job=job, log=lambda m: print(m, flush=True))
    except Exception as e:
        job.finish("error", phase=f"Erreur : {e}")
        raise
    if row is None:
        job.finish("stopped", phase="Arrêtée")
    else:
        job.finish("done", phase=f"Parties gagnées : {100 * row['parties_gagnees']:.1f} % ± {100 * row['marge']:.1f}"
                   + (" · adopté" if row["adopte"] else " · pas adopté"))


if __name__ == "__main__":
    main()
