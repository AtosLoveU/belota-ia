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
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .._moteur import NUM_ACTIONS, Deal, action_from_canonical, canonical_action
from ..agents import make_bot
from . import models_dir, save_version
from .model import BeloteNet, load_model, masked_logits, save_model

HUMAN_LIKE = ["regles", "bon", "moyen", "debutant", "prudent", "audacieux", "distrait"]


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
    snapshot_every: int = 10           # une ancienne version rejoint le pool tous les N tours
    eval_every: int = 10
    eval_deals: int = 200
    seed: int = 0
    device: str | None = None


@dataclass
class Batch:
    X: list = field(default_factory=list)
    mask: list = field(default_factory=list)
    action: list = field(default_factory=list)
    logp: list = field(default_factory=list)
    value: list = field(default_factory=list)
    ret: list = field(default_factory=list)


class SnapshotAgent:
    """Une ancienne version figée du réseau, utilisée comme adversaire."""

    def __init__(self, model: BeloteNet, rng: random.Random) -> None:
        self.model = model
        self.rng = rng

    @torch.no_grad()
    def choose(self, obs: dict) -> int:
        legal = obs["legal_actions"]
        if len(legal) == 1:
            return legal[0]
        perm = obs["suit_perm"]
        x = torch.tensor(obs["features"], dtype=torch.float32).unsqueeze(0)
        logits, _ = self.model(x)
        canon = [canonical_action(a, perm) for a in legal]
        sub = logits[0, canon]
        probs = torch.softmax(sub, -1).tolist()
        return self.rng.choices(legal, weights=probs)[0]


def collect(learner: BeloteNet, pool: list[BeloteNet], cfg: Config, rng: random.Random, device: str) -> tuple[Batch, dict]:
    """Joue cfg.deals_per_iter donnes et renvoie les décisions du réseau qui apprend."""
    batch = Batch()
    stats = {"reward": [], "with_human_partner": [], "taken": 0, "made": 0}
    remaining = cfg.deals_per_iter
    learner.eval()

    while remaining > 0:
        n = min(cfg.parallel, remaining)
        remaining -= n
        games = []
        for _ in range(n):
            me = rng.randrange(2)  # l'équipe du réseau (0 = places 0 et 2, 1 = places 1 et 3)
            human_partner = rng.random() < cfg.human_partner_prob
            agents: list = [None] * 4
            learner_seats = {me}
            partner = me + 2
            if human_partner:
                agents[partner] = make_bot(rng.choice(HUMAN_LIKE), rng.getrandbits(32))
            else:
                learner_seats.add(partner)
            for opp in (1 - me, 3 - me):
                r = rng.random()
                if pool and r < 0.4:
                    agents[opp] = SnapshotAgent(rng.choice(pool), random.Random(rng.getrandbits(32)))
                else:
                    agents[opp] = make_bot(rng.choice(HUMAN_LIKE), rng.getrandbits(32))
            games.append({
                "deal": Deal.from_seed(rng.getrandbits(64), rng.randrange(4)),
                "agents": agents, "learner": learner_seats, "team": me, "human_partner": human_partner,
                "steps": [],
            })

        active = list(games)
        while active:
            # 1) Les bots non-réseau jouent jusqu'à ce que ce soit au réseau (ou fin de donne).
            waiting = []
            for g in active:
                d = g["deal"]
                while (seat := d.current_player()) is not None and seat not in g["learner"]:
                    d.apply(g["agents"][seat].choose(d.observation(seat)))
                if d.current_player() is not None:
                    waiting.append(g)
            # 2) Le réseau décide pour toutes les donnes en attente, en un seul calcul groupé.
            if waiting:
                obs_list = [g["deal"].observation(g["deal"].current_player()) for g in waiting]
                x = torch.tensor(np.asarray([o["features"] for o in obs_list], dtype=np.float32), device=device)
                mask = torch.zeros(len(obs_list), NUM_ACTIONS, dtype=torch.bool, device=device)
                for i, o in enumerate(obs_list):
                    for a in o["legal_actions"]:
                        mask[i, canonical_action(a, o["suit_perm"])] = True
                with torch.no_grad():
                    logits, values = learner(x)
                    dist = torch.distributions.Categorical(logits=masked_logits(logits, mask))
                    acts = dist.sample()
                    logps = dist.log_prob(acts)
                for i, (g, o) in enumerate(zip(waiting, obs_list)):
                    canon = int(acts[i])
                    if len(o["legal_actions"]) > 1:
                        g["steps"].append((x[i].cpu().numpy(), mask[i].cpu().numpy(), canon,
                                           float(logps[i]), float(values[i]), o["seat"] % 2))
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
            for X, m, a, lp, v, _t in g["steps"]:
                batch.X.append(X)
                batch.mask.append(m)
                batch.action.append(a)
                batch.logp.append(lp)
                batch.value.append(v)
                batch.ret.append(reward)
    return batch, stats


def ppo_update(model: BeloteNet, opt: torch.optim.Optimizer, batch: Batch, cfg: Config, device: str) -> dict:
    model.train()
    X = torch.tensor(np.asarray(batch.X), dtype=torch.float32, device=device)
    M = torch.tensor(np.asarray(batch.mask), dtype=torch.bool, device=device)
    A = torch.tensor(batch.action, dtype=torch.long, device=device)
    old_lp = torch.tensor(batch.logp, dtype=torch.float32, device=device)
    old_v = torch.tensor(batch.value, dtype=torch.float32, device=device)
    R = torch.tensor(batch.ret, dtype=torch.float32, device=device)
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


def evaluate(model_path: Path, deals: int, seed: int) -> dict:
    """Duels rapides du réseau (meilleure action) contre le bot à règles, et avec un partenaire moyen."""
    from ..evaluation import mean_and_margin
    from ..table import play_deal
    from .agent import NeuralAgent

    rng = random.Random(seed)
    net = [NeuralAgent(model_path, 1), NeuralAgent(model_path, 2)]
    res = {}
    for label, team_a, team_b in [
        ("vs_regles", ("net", "net"), ("regles", "regles")),
        ("avec_moyen", ("net", "moyen"), ("moyen", "moyen")),
    ]:
        diffs = []
        for i in range(deals):
            s = rng.getrandbits(64)
            diff = 0.0
            for at in (0, 1):
                seats = [None] * 4
                for k in range(2):
                    seats[at + 2 * k] = net[k] if team_a[k] == "net" else make_bot(team_a[k], 7 + k)
                    seats[1 - at + 2 * k] = make_bot(team_b[k], 11 + k)
                o = play_deal(Deal.from_seed(s, i % 4), seats)
                diff += o["points"][at] - o["points"][1 - at]
            diffs.append(diff / 2)
        mean, margin = mean_and_margin(diffs)
        res[label] = {"mean": mean, "margin": margin}
    return res


def train(cfg: Config, start: Path | None = None, out: Path | None = None, log_path: Path | None = None,
          progress=None, keep_version: bool = True, job=None) -> Path:
    """Entraîne le réseau. Ctrl+C arrête proprement : le réseau atteint est enregistré."""
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = out or models_dir() / "reseau_rl.pt"
    log_path = log_path or out.with_name("train_log.jsonl")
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
    try:
        _loop(model, opt, pool, cfg, rng, device, out, log_path, progress, run_id, t0, job, done)
    except KeyboardInterrupt:
        print("\nArrêt demandé : enregistrement du réseau atteint…")
    save_model(model.cpu(), out, {"kind": "selfplay", "start": str(start), "run": run_id, "iterations": done[0]})
    if keep_version:
        kind = "reseau_rl" if out.stem == "reseau_rl" else out.stem
        print(f"Copie datée : {save_version(out, kind)}")
    return out


def _loop(model, opt, pool, cfg, rng, device, out, log_path, progress, run_id, t0, job=None, done=None) -> None:
    from .jobs import save_timing

    for it in range(1, cfg.iterations + 1):
        if job is not None and job.should_stop():
            print("\nArrêt demandé depuis l'interface.")
            return
        t_iter = time.time()
        batch, stats = collect(model, pool, cfg, rng, device)
        info = ppo_update(model, opt, batch, cfg, device)
        if it == 3:  # chronométrage (les premières itérations incluent des temps de démarrage)
            save_timing("selfplay_sec_per_deal", (time.time() - t_iter) / cfg.deals_per_iter)
        row = {
            "kind": "selfplay", "run": run_id, "iteration": it, "time": round(time.time() - t0, 1),
            "decisions": len(batch.action), "reward": float(np.mean(stats["reward"])),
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
            row["eval"] = evaluate(out, cfg.eval_deals, cfg.seed + it)
            if it == cfg.eval_every:
                save_timing("selfplay_sec_per_eval_deal", (time.time() - t_eval) / (cfg.eval_deals * 4))
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if done is not None:
            done[0] = it
        if job is not None:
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
    parser.add_argument("--status", default=None)
    parser.add_argument("--stop-file", default=None)
    args = parser.parse_args()
    cfg = Config(iterations=args.iterations, deals_per_iter=args.deals, device=args.device, eval_every=args.eval_every,
                 eval_deals=args.eval_deals, lr=args.lr, entropy_weight=args.entropy,
                 human_partner_prob=args.human_partner)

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
