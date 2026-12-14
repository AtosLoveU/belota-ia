"""Jouer les donnes du renforcement et des évaluations sur plusieurs cœurs.

Le renforcement alterne deux choses :
1. **jouer** des centaines de donnes (le réseau contre et avec des faux humains) : c'est le plus
   long, et ça ne demande que le processeur ;
2. **ajuster** le réseau d'après ces donnes (PPO) : rapide, sur la carte graphique.

Ce module répartit l'étape 1 entre plusieurs processus (un par cœur). Chacun reçoit une copie
des poids du réseau (fichier .npz) et joue sa part des donnes avec numpy (voir npnet.py : pas
besoin de PyTorch dans ces processus). Le processus principal rassemble les décisions, puis
fait l'ajustement.

Ce module n'importe jamais PyTorch : il est chargé par chaque processus de calcul.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .._moteur import FEATURE_SIZE, NUM_ACTIONS, Deal, action_from_canonical, canonical_action
from ..agents import Agent
from .npnet import NumpyNet, masked_log_softmax

HUMAN_LIKE = ["regles", "bon", "moyen", "debutant", "prudent", "audacieux", "distrait"]
#: Adversaires « forts » (voir le réglage strong_opponents).
STRONG = ["regles", "bon"]


# ---------------------------------------------------------------------------------- politiques

def numpy_policy(net: NumpyNet):
    """Politique du réseau qui apprend, calculée avec numpy : tire une action selon ses probabilités."""

    def policy(X: np.ndarray, M: np.ndarray, gen: np.random.Generator):
        logits, values = net.forward(X)
        logp = masked_log_softmax(logits, M)
        # Tirage selon les probabilités (astuce de Gumbel : argmax(log p + bruit) suit la loi p).
        g = -np.log(-np.log(gen.random(logp.shape) + 1e-12) + 1e-12)
        acts = np.argmax(np.where(M, logp + g, -np.inf), axis=1)
        return acts, logp[np.arange(len(acts)), acts], values

    policy.inputs = net.inputs  # taille d'entrée (484, ou 530 avec les entrées dérivées)
    return policy


class SnapshotAgent(Agent):
    """Une ancienne version figée du réseau, utilisée comme adversaire."""

    def __init__(self, net: NumpyNet, rng: random.Random) -> None:
        self.net = net
        self.rng = rng

    def choose(self, obs: dict) -> int:
        if len(obs["legal_actions"]) == 1:
            return obs["legal_actions"][0]
        logits, _ = self.net.forward(features_matrix([obs], self.net.inputs))
        return self.choose_from_logits(obs, logits[0])

    def choose_from_logits(self, obs: dict, logits: np.ndarray) -> int:
        """Choix à partir des notes déjà calculées (calcul groupé pour plusieurs donnes)."""
        legal = obs["legal_actions"]
        if len(legal) == 1:
            return legal[0]
        perm = obs["suit_perm"]
        sub = logits[[canonical_action(a, perm) for a in legal]].astype(np.float64)
        p = np.exp(sub - sub.max())
        return self.rng.choices(legal, weights=(p / p.sum()).tolist())[0]


class GreedyNumpyAgent(Agent):
    """Joue l'action la plus probable selon le réseau (comme NeuralAgent, sans PyTorch)."""

    def __init__(self, net: NumpyNet) -> None:
        self.net = net

    def choose(self, obs: dict) -> int:
        legal = obs["legal_actions"]
        if len(legal) == 1:
            return legal[0]
        perm = obs["suit_perm"]
        from ..hybrid import net_input

        x = np.asarray(net_input(obs, self.net.inputs), dtype=np.float32) if not isinstance(obs["features"], bytes) \
            else features_matrix([obs], self.net.inputs)[0]
        logits, _ = self.net.forward(x[None, :])
        sub = logits[0, [canonical_action(a, perm) for a in legal]]
        return legal[int(np.argmax(sub))]


# ---------------------------------------------------------------------------------- donnes

def features_matrix(obs_list: list[dict], size: int = FEATURE_SIZE) -> np.ndarray:
    """Entrées du réseau de plusieurs observations (reçues en octets float32) → matrice numpy.
    size : 484, ou 530 pour un réseau à entrées dérivées (les 46 sont ajoutées à la fin)."""
    from ..hybrid import net_input

    raw = np.frombuffer(b"".join(net_input(o, size) for o in obs_list), dtype=np.float32)
    return raw.reshape(len(obs_list), size).copy()  # copie modifiable (demandé par PyTorch)


def play_games(policy, snapshots: list, n_deals: int, parallel: int, human_partner_prob: float,
               rng: random.Random, gen: np.random.Generator, snapshot_prob: float = 0.4,
               strong_prob: float = 0.0) -> tuple[dict, dict]:
    """Joue `n_deals` donnes ; renvoie les décisions du réseau qui apprend et des statistiques.

    Chaque adversaire est une ancienne version du réseau (probabilité `snapshot_prob`), sinon
    un faux humain : un « fort » (Règles ou Bon joueur) avec la probabilité `strong_prob`,
    sinon un profil tiré au hasard parmi tous.

    Les donnes sont jouées `parallel` à la fois : quand plusieurs attendent une décision du
    réseau, il les calcule toutes d'un coup (beaucoup plus rapide qu'une par une)."""
    from ..agents import make_bot

    out = {"X": [], "mask": [], "action": [], "logp": [], "value": [], "ret": []}
    stats = {"reward": [], "with_human_partner": [], "taken": 0, "made": 0}
    remaining = n_deals
    while remaining > 0:
        n = min(parallel, remaining)
        remaining -= n
        games = []
        for _ in range(n):
            me = rng.randrange(2)  # l'équipe du réseau (0 = places 0 et 2, 1 = places 1 et 3)
            human_partner = rng.random() < human_partner_prob
            agents: list = [None] * 4
            learner_seats = {me}
            partner = me + 2
            if human_partner:
                agents[partner] = make_bot(rng.choice(HUMAN_LIKE), rng.getrandbits(32))
            else:
                learner_seats.add(partner)
            for opp in (1 - me, 3 - me):
                r = rng.random()
                if snapshots and r < snapshot_prob:
                    agents[opp] = SnapshotAgent(rng.choice(snapshots), random.Random(rng.getrandbits(32)))
                else:
                    # (pas de tirage en plus quand strong_prob = 0 : mêmes donnes qu'avant ce réglage)
                    strong = strong_prob > 0 and rng.random() < strong_prob
                    agents[opp] = make_bot(rng.choice(STRONG if strong else HUMAN_LIKE), rng.getrandbits(32))
            games.append({
                "deal": Deal.from_seed(rng.getrandbits(64), rng.randrange(4)),
                "agents": agents, "learner": learner_seats, "team": me, "human_partner": human_partner,
                "steps": [],
            })

        active = list(games)
        while active:
            # 1) Les faux humains jouent jusqu'à ce que ce soit à un réseau (ou fin de donne).
            waiting, snap_waiting = [], {}
            for g in active:
                d = g["deal"]
                while (seat := d.current_player()) is not None and seat not in g["learner"]:
                    agent = g["agents"][seat]
                    if isinstance(agent, SnapshotAgent):
                        snap_waiting.setdefault(id(agent.net), []).append(g)
                        break
                    # Les faux humains n'ont pas besoin de l'entrée du réseau : on ne la calcule pas.
                    d.apply(agent.choose(d.observation(seat, "none")))
                else:
                    if d.current_player() is not None:
                        waiting.append(g)
            # 2) Les anciennes versions décident toutes ensemble (un calcul groupé par version).
            for group in snap_waiting.values():
                obs_list = [g["deal"].observation(g["deal"].current_player(), "bytes") for g in group]
                agents = [g["agents"][o["seat"]] for g, o in zip(group, obs_list)]
                X = features_matrix(obs_list, agents[0].net.inputs)
                logits, _ = agents[0].net.forward(X)
                for i, (g, o, agent) in enumerate(zip(group, obs_list, agents)):
                    g["deal"].apply(agent.choose_from_logits(o, logits[i]))
            # 3) Le réseau qui apprend décide pour toutes les donnes en attente, en un seul calcul.
            if waiting:
                obs_list = [g["deal"].observation(g["deal"].current_player(), "bytes") for g in waiting]
                X = features_matrix(obs_list, getattr(policy, "inputs", FEATURE_SIZE))
                M = np.zeros((len(obs_list), NUM_ACTIONS), dtype=bool)
                for i, o in enumerate(obs_list):
                    for a in o["legal_actions"]:
                        M[i, canonical_action(a, o["suit_perm"])] = True
                acts, logps, values = policy(X, M, gen)
                for i, (g, o) in enumerate(zip(waiting, obs_list)):
                    canon = int(acts[i])
                    if len(o["legal_actions"]) > 1:
                        g["steps"].append((X[i], M[i], canon, float(logps[i]), float(values[i])))
                    g["deal"].apply(action_from_canonical(canon, o["suit_perm"]))
            active = [g for g in active if not g["deal"].is_finished()]

        for g in games:
            o = g["deal"].outcome()
            pts = o["points"]
            team = g["team"]
            reward = (pts[team] - pts[1 - team]) / 100.0
            stats["reward"].append(reward)
            stats["with_human_partner"].append(g["human_partner"])
            if o["taker_team"] == team:
                stats["taken"] += 1
                stats["made"] += int(o["contract_made"])
            for X, m, a, lp, v in g["steps"]:
                out["X"].append(X)
                out["mask"].append(m)
                out["action"].append(a)
                out["logp"].append(lp)
                out["value"].append(v)
                out["ret"].append(reward)
    batch = {
        "X": np.asarray(out["X"], dtype=np.float32).reshape(len(out["action"]), getattr(policy, "inputs", FEATURE_SIZE)),
        "mask": np.asarray(out["mask"], dtype=bool).reshape(-1, NUM_ACTIONS),
        "action": np.asarray(out["action"], dtype=np.int64),
        "logp": np.asarray(out["logp"], dtype=np.float32),
        "value": np.asarray(out["value"], dtype=np.float32),
        "ret": np.asarray(out["ret"], dtype=np.float32),
    }
    return batch, stats


def merge(parts: list[tuple[dict, dict]]) -> tuple[dict, dict]:
    """Rassemble les décisions et statistiques de plusieurs paquets de donnes."""
    batch = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    stats = {"reward": [], "with_human_partner": [], "taken": 0, "made": 0}
    for _, s in parts:
        stats["reward"] += s["reward"]
        stats["with_human_partner"] += s["with_human_partner"]
        stats["taken"] += s["taken"]
        stats["made"] += s["made"]
    return batch, stats


# ---------------------------------------------------------------------------------- évaluation

#: Les deux mesures d'une évaluation : (nom, équipe du réseau, équipe adverse).
EVAL_MATCHUPS = [
    ("vs_regles", ("net", "net"), ("regles", "regles")),
    ("avec_moyen", ("net", "moyen"), ("moyen", "moyen")),
]


def eval_deals(net: NumpyNet, items: list[tuple[int, int]]) -> dict[str, list[float]]:
    """Donnes dupliquées : chaque donne (graine, donneur) est jouée deux fois, places échangées.
    Renvoie, pour chaque mesure, l'écart de points moyen de chaque donne."""
    from ..agents import make_bot
    from ..table import play_deal

    agent = GreedyNumpyAgent(net)
    res = {}
    for label, team_a, team_b in EVAL_MATCHUPS:
        diffs = []
        for s, dealer in items:
            diff = 0.0
            for at in (0, 1):
                seats = [None] * 4
                for k in range(2):
                    seats[at + 2 * k] = agent if team_a[k] == "net" else make_bot(team_a[k], 7 + k)
                    seats[1 - at + 2 * k] = make_bot(team_b[k], 11 + k)
                o = play_deal(Deal.from_seed(s, dealer), seats)
                diff += o["points"][at] - o["points"][1 - at]
            diffs.append(diff / 2)
        res[label] = diffs
    return res


# ---------------------------------------------------------------------------------- processus

_cache: dict[str, NumpyNet] = {}


def _net(path: str) -> NumpyNet:
    if path not in _cache:
        if len(_cache) > 16:
            _cache.clear()
        _cache[path] = NumpyNet.load(path)
    return _cache[path]


def _init_worker() -> None:
    import signal

    # Ctrl+C est géré par le processus principal (il enregistre le réseau), pas par les processus de jeu.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ["BELOTA_PIMC_THREADS"] = "1"
    # (Le nombre de fils de numpy est réglé avant le démarrage : voir single_thread_children.)


def _collect_task(args: tuple) -> tuple[dict, dict]:
    learner, snapshots, n, parallel, human_partner_prob, seed, snapshot_prob, strong_prob = args
    rng = random.Random(seed)
    gen = np.random.default_rng(seed)
    return play_games(numpy_policy(_net(learner)), [_net(p) for p in snapshots], n, parallel,
                      human_partner_prob, rng, gen, snapshot_prob, strong_prob)


def _eval_task(args: tuple) -> dict[str, list[float]]:
    path, items = args
    return eval_deals(_net(path), items)


THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def single_thread_children() -> None:
    """Les processus de calcul lancés ensuite n'utiliseront qu'un fil chacun pour numpy.

    Sans ça, numpy (sa bibliothèque de calcul de matrices) lance dans CHAQUE processus autant
    de fils que le PC en a : 15 processus × 16 fils = 240 fils qui se gênent, et tout ralentit
    énormément (surtout sous Windows). Le réglage doit être fait AVANT le démarrage des
    processus : ils le reçoivent en naissant. Le processus principal, déjà démarré, n'est pas
    affecté."""
    for var in THREAD_VARS:
        os.environ[var] = "1"


def split(n: int, parts: int) -> list[int]:
    """Répartit n en `parts` morceaux presque égaux (sans morceau vide)."""
    parts = max(1, min(parts, n))
    return [n // parts + (1 if i < n % parts else 0) for i in range(parts)]


class ParallelPlay:
    """Un groupe de processus de calcul, gardé pendant tout l'entraînement."""

    def __init__(self, workers: int) -> None:
        self.workers = max(1, workers)
        single_thread_children()
        self.dir = Path(tempfile.mkdtemp(prefix="belota-rl-"))
        # « spawn » : le même mode de démarrage que sous Windows, partout.
        self.pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker)
        self._snap: list[tuple[object, str]] = []  # (réseau figé, fichier) : écrits une seule fois
        self._k = 0

    def _write(self, model, name: str) -> str:
        path = self.dir / f"{name}.npz"
        NumpyNet.save_torch(model, path)
        return str(path)

    def _snapshot_files(self, pool: list) -> list[str]:
        known = [(m, p) for m, p in self._snap if any(m is x for x in pool)]
        for m in pool:
            if not any(m is x for x, _ in known):
                self._k += 1
                known.append((m, self._write(m, f"ancien-{self._k}")))
        for m, p in self._snap:
            if not any(m is x for x, _ in known):
                Path(p).unlink(missing_ok=True)
        self._snap = known
        return [p for m in pool for x, p in known if x is m]

    def collect(self, learner, pool: list, n_deals: int, parallel: int, human_partner_prob: float,
                rng: random.Random, snapshot_prob: float = 0.4, strong_prob: float = 0.0) -> tuple[dict, dict]:
        self._k += 1
        learner_file = self._write(learner, f"reseau-{self._k}")
        snaps = self._snapshot_files(pool)
        tasks = [(learner_file, snaps, n, parallel, human_partner_prob, rng.getrandbits(63), snapshot_prob, strong_prob)
                 for n in split(n_deals, self.workers)]
        try:
            return merge(list(self.pool.map(_collect_task, tasks)))
        finally:
            Path(learner_file).unlink(missing_ok=True)

    def evaluate(self, model, items: list[tuple[int, int]]) -> dict[str, list[float]]:
        self._k += 1
        path = self._write(model, f"eval-{self._k}")
        chunks, start = [], 0
        for n in split(len(items), self.workers):
            chunks.append((path, items[start:start + n]))
            start += n
        try:
            res = {label: [] for label, _, _ in EVAL_MATCHUPS}
            for part in self.pool.map(_eval_task, chunks):  # dans l'ordre : même résultat qu'en série
                for label in res:
                    res[label] += part[label]
            return res
        finally:
            Path(path).unlink(missing_ok=True)

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)
        shutil.rmtree(self.dir, ignore_errors=True)
