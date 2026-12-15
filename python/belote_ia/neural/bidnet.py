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
4. **Tours.** Au tour suivant, les données sont générées en suivant la prise apprise (au lieu
   du bot à règles), toujours avec de l'exploration : la valeur d'une enchère dépend aussi de
   ce que feront ensuite les autres joueurs, donc une meilleure prise de référence donne des
   valeurs plus justes. Le nouveau réseau n'est adopté que s'il bat nettement l'ancien en duel.

Premier essai (réseau de Loris, 300 000 donnes jouées par le réseau, un million d'enchères) :
« Hybride (prise apprise) » contre « Hybride (prise Règles) » : +8,7 ± 3,8 par donne, en prenant
presque deux fois plus souvent. Le bot à règles était donc trop prudent.

    python -m belote_ia.neural.bidnet --tours 3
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
from .resume import mark_done, partial, samples_in

DATA_ROOT = Path("data") / "prise"


#: Profils des faux humains utilisés comme partenaires (et adversaires) en mode « partenaire humain »,
#: avec leur poids : surtout des joueurs moyens, un peu de tout le reste.
HUMAN_PROFILES = [("moyen", 3), ("debutant", 2), ("bon", 2), ("prudent", 1), ("audacieux", 1), ("distrait", 1)]


#: Variantes de la table pendant la génération (option --partenaire) :
#: - « bot » : quatre bots ;
#: - « humain » : chaque équipe = un bot + un faux humain (modélisation du partenaire) ;
#: - « tous » : un seul bot avec trois faux humains (partenaire et adversaires), comme dans le
#:   Conseiller ou une table entre amis. Mesuré le 14/12 : la prise apprise entre bots déduit trop
#:   de trois « passe » (ses adversaires-bots prennent souvent, donc passent seulement avec un jeu
#:   faible) ; face à des joueurs plus prudents, ses prises en dernière position sont trop risquées.
PARTNER_TAGS = {"bot": "", "humain": "humain", "tous": "humains"}


def variant_tag(play: str = "reseau", partner: str = "bot", rules: str = "projet") -> str:
    """Étiquette d'une variante : « » (réseau seul, partenaire bot), « hybride », « humain », « humains »,
    « belotecom » (règles de belote.com, voir variantes.py)…"""
    return "-".join(t for t in (PARTNER_TAGS.get(partner, ""), "hybride" if play == "hybride" else "",
                                "belotecom" if rules == "belote.com" else "") if t)


def prise_path(play: str = "reseau", partner: str = "bot", rules: str = "projet") -> Path:
    """Réseau de prise de chaque variante, chacun à part (on les compare par de vrais duels) :
    « prise.pt » (donnes jouées par le réseau seul, entre bots), « prise_hybride.pt » (jouées par
    le bot hybride), « prise_humain.pt » (chaque bot a un faux humain pour partenaire)…"""
    tag = variant_tag(play, partner, rules)
    return models_dir() / "prise" / (f"prise_{tag.replace('-', '_')}.pt" if tag else "prise.pt")


def dataset_dirs(play: str = "reseau", partner: str = "bot", rules: str = "projet") -> list[Path]:
    """Jeux de données de cette variante (dossiers data/prise/<étiquette->date>), du plus ancien au plus récent."""
    tag = variant_tag(play, partner, rules)
    prefix = f"{tag}-" if tag else ""
    out = []
    for p in sorted(DATA_ROOT.glob("*")) if DATA_ROOT.exists() else []:
        rest = p.name[len(prefix):] if p.name.startswith(prefix) else ""
        if p.is_dir() and rest[:8].isdigit() and any(p.glob("*.npz")):
            out.append(p)
    return out


def _human(rng: random.Random, seed: int) -> Agent:
    from ..heuristic import HeuristicAgent

    names, weights = zip(*HUMAN_PROFILES, strict=True)
    return HeuristicAgent(rng.choices(names, weights)[0], seed)


def take_or_pass(q, obs: dict, margin: float = 0.0) -> int:
    """L'enchère de plus grande valeur prédite (q : sortie du réseau de prise, en points ÷ 100).
    margin (en points) : prudence, une prise doit battre « passe » d'au moins ce nombre de points."""
    from .._moteur import PASS

    perm = obs["suit_perm"]
    return max(obs["legal_actions"],
               key=lambda a: 100.0 * q[canonical_action(a, perm)] - (margin if a != PASS else 0.0))


class QBidder(Agent):
    """Enchères décidées par le réseau de prise : l'enchère de plus grande valeur prédite."""

    def __init__(self, path: str | Path, margin: float = 0.0) -> None:
        from .._moteur import RustNet

        self.net = RustNet(str(path))
        self.margin = margin

    def choose(self, obs: dict) -> int:
        from ..hybrid import net_input

        return take_or_pass(self.net.forward(net_input(obs, self.net.input_size))[0], obs, self.margin)


class PriseBot(Agent):
    """Pour les duels de sélection : prise par un réseau de prise (ou par les règles si `prise`
    est None), annonces et jeu de la carte par le réseau de jeu (rapide)."""

    def __init__(self, net: str, prise: str | None, seed: int, margin: float = 0.0) -> None:
        from ..heuristic import HeuristicAgent
        from ..hybrid import RustNetAgent

        self.player = RustNetAgent(net)
        self.bidder: Agent = QBidder(prise, margin) if prise else HeuristicAgent("regles", seed)

    def choose(self, obs: dict) -> int:
        if obs["phase"] == "jeu" or len(obs["legal_actions"]) == 1:
            return self.player.choose(obs)
        return self.bidder.choose(obs)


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
    seed, n, eps, net, play, worlds, path, prise = job[:8]
    partner = job[8] if len(job) > 8 else "bot"
    from ..variantes import make_rules

    rules = make_rules(job[9] if len(job) > 9 else "projet")  # règles des donnes jouées
    os.environ["BELOTA_PIMC_THREADS"] = "1"
    from ..heuristic import HeuristicAgent
    from ..hybrid import HybridAgent, RustNetAgent

    rng = random.Random(seed)
    X, A, Y = [], [], []
    for _ in range(n):
        log: list = []
        agents = []
        # Partenaire humain : chaque équipe = un bot (qui explore et dont on note les enchères) et un
        # faux humain, à une place tirée au hasard (comme une table en ligne complétée par des bots).
        # Trois faux humains (« tous ») : un seul bot, à une place tirée au hasard.
        if partner == "tous":
            bot_seat = rng.randrange(4)
            human_seats = {s for s in range(4) if s != bot_seat}
        else:
            human_seats = {rng.choice((0, 2)), rng.choice((1, 3))} if partner == "humain" else set()
        for _seat in range(4):
            if _seat in human_seats:
                agents.append(_human(rng, rng.getrandbits(32)))
                continue
            if play == "hybride":
                player: Agent = HybridAgent(net, rng.getrandbits(32), worlds=worlds, threads=1, bidding="regles",
                                            rules=rules)
            else:
                player = RustNetAgent(net)
            bidder: Agent = QBidder(prise) if prise else HeuristicAgent("regles", rng.getrandbits(32))
            agents.append(Explorer(player, bidder, eps, rng, log))
        deal = Deal.from_seed(rng.getrandbits(64), rng.randrange(4), rules)
        while (seat := deal.current_player()) is not None:
            deal.apply(agents[seat].choose(deal.observation(seat)))
        pts = deal.outcome()["points"]
        for x, a, team in log:
            X.append(x)
            A.append(a)
            Y.append((pts[team] - pts[1 - team]) / 100.0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=np.stack(X) if X else np.zeros((0, 0), np.float16),
                        action=np.asarray(A, dtype=np.int16), value=np.asarray(Y, dtype=np.float32), deals=np.int32(n))
    return path, len(A)


def generate(n_deals: int, net: str, out_dir: Path, workers: int, play: str = "reseau", worlds: int = 16,
             eps: float = 1 / 3, seed: int | None = None, progress=None, should_stop=None,
             prise: str | None = None, partner: str = "bot", rules: str = "projet") -> int:
    """prise : réseau de prise de référence (.bin) ; None = le bot à règles."""
    from .workers import single_thread_children

    rng = random.Random(seed)
    per = max(5, min(100, n_deals // (workers * 20) or 5))
    stamp = time.strftime("%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Noms uniques : une reprise ajoute des paquets au même dossier, à la suite des anciens.
    jobs, k, left = [], len(list(out_dir.glob("*.npz"))), n_deals
    while left > 0:
        n = min(per, left)
        jobs.append((rng.getrandbits(32), n, eps, net, play, worlds, str(out_dir / f"{stamp}-{k:05d}.npz"), prise, partner,
                     rules))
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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = load(dirs)
    n = len(d["action"])
    idx = np.random.default_rng(seed).permutation(n)
    n_val = max(1, n // 20)
    val, tr = idx[:n_val], idx[n_val:]
    X = torch.from_numpy(d["X"])  # float16 : deux fois moins de mémoire, converti lot par lot
    A = torch.from_numpy(d["action"].astype(np.int64))
    Y = torch.from_numpy(d["value"])
    if device != "cpu":
        try:  # toutes les données sur la carte graphique si elles y tiennent
            X, A, Y = X.to(device), A.to(device), Y.to(device)
        except RuntimeError:
            X, A, Y = X.cpu(), A.cpu(), Y.cpu()
    # Référence : moyenne par enchère (ce que donnerait « toujours la même valeur »).
    means = torch.zeros(int(A.max()) + 1, device=A.device)
    for a in A[tr].unique():
        means[a] = Y[tr][A[tr] == a].mean()
    base = float(((means[A[val]] - Y[val]) ** 2).mean())

    # Le réseau a la même forme que le réseau de jeu (pour être calculé par le moteur Rust) :
    # sa tête « politique » donne ici la valeur de chaque action ; la tête « valeur » ne sert pas.
    model = BeloteNet(hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def mse(ix: np.ndarray, training: bool) -> float:
        model.train(training)
        tot = 0.0
        order = np.random.permutation(ix) if training else ix
        for i in range(0, len(order), batch):
            b = torch.from_numpy(order[i:i + batch]).to(A.device)
            with torch.set_grad_enabled(training):
                q = model(X[b].to(device, torch.float32))[0].gather(1, A[b][:, None]).squeeze(1)
                loss = ((q - Y[b]) ** 2).mean()
            if training:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot += float(loss.detach()) * len(b)
        return tot / len(order)

    best = float("inf")
    for ep in range(1, epochs + 1):
        tr_loss = mse(tr, True)
        sched.step()
        v = mse(val, False)
        if job is not None and hasattr(job, "point"):
            job.point("Erreur du réseau de prise (validation)", "réseau", ep, v, x_label="époque")
            job.point("Erreur du réseau de prise (validation)", "référence", ep, base, x_label="époque")
        log(f"époque {ep}/{epochs} : erreur {tr_loss:.4f} (apprentissage), {v:.4f} (validation), référence {base:.4f}")
        if v < best:
            best = v
            save_model(model.cpu(), out, {"samples": n, "val_mse": v, "baseline_mse": base})
            model.to(device)
        if job is not None:
            job.update(phase=f"Apprentissage · époque {ep}/{epochs}", done=ep, total=epochs)
            if job.should_stop():
                break
    return {"samples": n, "val_mse": best, "baseline_mse": base}


def duel_prise(net: str, a: str | None, b: str | None, deals: int, seed: int = 0, should_stop=None,
               partner: str = "bot", margin_a: float = 0.0, margin_b: float = 0.0,
               rules: str = "projet") -> tuple[float, float]:
    """Écart moyen (et marge) de la prise `a` contre la prise `b` (None = règles), même jeu de la
    carte des deux côtés (réseau de jeu), en donnes dupliquées. partner="humain" : chaque bot joue
    avec un « Joueur moyen » pour partenaire ; partner="tous" : chaque bot joue seul avec trois
    « Joueur moyen » (même donnes, mêmes faux humains). margin_a / margin_b : prudence (voir take_or_pass)."""
    from ..agents import BOTS
    from ..evaluation import mean_and_margin, team_duel
    from ..variantes import make_rules

    r = make_rules(rules)
    BOTS["_prise_a"] = ("a", lambda s: PriseBot(net, a, s or 0, margin_a))
    BOTS["_prise_b"] = ("b", lambda s: PriseBot(net, b, s or 0, margin_b))
    try:
        if partner == "tous":
            # Chaque bot seul avec trois joueurs moyens, sur les mêmes donnes et avec les mêmes
            # faux humains : on compare ce que rapporte chacun (différence donne par donne).
            sa = team_duel(("_prise_a", "moyen"), ("moyen", "moyen"), deals, seed, rules=r, should_stop=should_stop)
            sb = team_duel(("_prise_b", "moyen"), ("moyen", "moyen"), deals, seed, rules=r, should_stop=should_stop)
            return mean_and_margin([x - y for x, y in zip(sa.diffs, sb.diffs, strict=True)])
        mate_a, mate_b = ("moyen", "moyen") if partner == "humain" else ("_prise_a", "_prise_b")
        st = team_duel(("_prise_a", mate_a), ("_prise_b", mate_b), deals, seed, rules=r, should_stop=should_stop)
    finally:
        BOTS.pop("_prise_a", None)
        BOTS.pop("_prise_b", None)
    return mean_and_margin(st.diffs)


def run(rounds: int = 1, deals: int = 300000, epochs: int = 20, workers: int | None = None, window: int = 2,
        duel_deals: int = 10000, play: str = "reseau", eps: float = 1 / 3, worlds: int = 8, job=None,
        log=print, partner: str = "bot", resume: bool = False, skip: int = 0, rules: str = "projet") -> list[dict]:
    """Tours d'apprentissage de la prise (voir le début du fichier). rules : « projet » ou
    « belote.com » (donnes jouées et comptées avec ces règles, réseau à part : prise_belotecom)."""
    import json
    import shutil

    from .export import bin_path, ensure_bin
    from .iterate import Step, best_network

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    net = str(ensure_bin(best_network()))
    target = prise_path(play, partner, rules)
    folder = target.parent
    folder.mkdir(parents=True, exist_ok=True)
    history = []
    for k in range(skip + 1, rounds + 1):
        if job is not None and job.should_stop():
            break
        base, span = (k - 1 - skip) / (rounds - skip), 1 / (rounds - skip)

        def step(label: str, a: float, b: float, k=k, base=base, span=span) -> Step:
            return Step(job, f"Tour {k}/{rounds} · {label}", base + span * a, span * (b - a), tag=f"(tour {k})")

        current = bin_path(target) if target.exists() else None
        # Prise de référence pour jouer les donnes : ce réseau s'il existe, sinon (pour le réseau
        # « hybride ») la prise apprise sur le réseau seul, sinon les règles.
        reference = current or (bin_path(prise_path()) if prise_path().exists() else None)
        t0 = time.time()
        # Part de chaque étape dans la durée d'un tour (pour la barre et le temps restant) : avec le bot
        # hybride, jouer les donnes prend presque tout le temps ; avec le réseau seul, c'est rapide.
        g_end, t_end = (0.9, 0.98) if play == "hybride" else (0.3, 0.85)
        s = step("1/3 donnes jouées", 0.0, g_end)
        s.update(phase=f"{deals} donnes, prise de référence : " + ("réseau de prise" if reference else "règles"),
                 done=0, total=1, force=True)
        tag = variant_tag(play, partner, rules)
        out_dir = DATA_ROOT / ((tag + "-" if tag else "") + time.strftime("%Y%m%d-%H%M%S"))
        todo, already = deals, 0
        # Reprise après une pause : on continue la génération interrompue, dans le même dossier.
        # (Les paquets écrits avant cette version ne disent pas leur nombre de donnes : 100.)
        part = partial(dataset_dirs(play, partner, rules), legacy=100) if resume and k == skip + 1 else None
        if part:
            out_dir, already = part
            todo = max(0, deals - already)
            log(f"Tour {k} : reprise de {out_dir.name} ({already} donnes déjà jouées, encore {todo})")
            # La barre repart de là où elle en était (et le temps restant ne compte que la suite).
            s.update(phase=f"reprise : {already} donnes déjà jouées, encore {todo}", done=already, total=deals,
                     force=True)
            if job is not None and hasattr(job, "data"):
                job.offset = job.data.get("done") or 0
                job.write(force=True)  # temps restant recalculé tout de suite (sans la partie déjà faite)
        n = generate(todo, net, out_dir, workers, play, worlds, eps=eps, prise=str(reference) if reference else None,
                     partner=partner, rules=rules,
                     should_stop=s.should_stop,
                     progress=lambda d, t, c, s=s, t0=t0, a=already, td=todo: (
                         s.update(phase=f"{c} enchères", done=a + td * d / t, total=deals),
                         s.point("Donnes jouées", "donnes", s.minutes(), td * d / t, fmt="int",
                                 x_label="minutes écoulées (pauses non comprises)", cumulative=True)))
        if s.should_stop():
            break
        mark_done(out_dir, deals)
        n = samples_in(out_dir)
        log(f"Tour {k} : {n} enchères enregistrées ({(time.time() - t0) / 60:.0f} min)")
        s = step("2/3 apprentissage", g_end, t_end)
        # Seulement les données de la même variante (réseau seul ou hybride, partenaire bot ou humain).
        dirs = dataset_dirs(play, partner, rules)[-max(1, window):]
        cand = folder / "candidat.pt"
        res = train(dirs, cand, epochs, job=s, log=log)
        if s.should_stop():
            break
        s = step("3/3 duels de sélection", t_end, 1.0)
        s.update(phase=f"contre les règles ({duel_deals} donnes)", done=0, total=2, force=True)
        from ..evaluation import Cancelled

        cand_bin = str(bin_path(cand))
        try:
            vs_rules = duel_prise(net, cand_bin, None, duel_deals, seed=k, should_stop=s.should_stop, partner=partner,
                                  rules=rules)
            # Contre la prise actuelle de cette variante ; pour une nouvelle variante, contre la prise
            # de référence (celle des bots), qu'elle doit battre pour servir.
            against = current or reference
            if against:
                s.update(phase=f"contre la prise actuelle ({duel_deals} donnes)", done=1, total=2, force=True)
                vs_cur = duel_prise(net, cand_bin, str(against), duel_deals, seed=100 + k, should_stop=s.should_stop,
                                    partner=partner, rules=rules)
                adopted = vs_cur[0] > vs_cur[1] / 2
            else:
                vs_cur = None
                adopted = vs_rules[0] > 0
        except Cancelled:
            break
        if adopted:
            if current:
                vdir = folder / "versions"
                vdir.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                shutil.copy2(target, vdir / f"{target.stem}_{stamp}.pt")
            shutil.copy2(cand, target)
            shutil.copy2(bin_path(cand), bin_path(target))
        row = {"tour": k, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "donnees": out_dir.name, "encheres": n,
               "jeux_de_donnees": len(dirs), "erreur": res["val_mse"], "reference": res["baseline_mse"],
               "contre_regles": vs_rules, "contre_actuelle": vs_cur, "adopte": adopted,
               "minutes": round((time.time() - t0) / 60, 1)}
        with open(folder / "historique.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        history.append(row)
        if job is not None:
            job.point("Duels de sélection (réseau seul à la carte)", "contre les règles", k, vs_rules[0], fmt="pts", x_label="tour")
            if vs_cur:
                job.point("Duels de sélection (réseau seul à la carte)", "contre la prise actuelle", k, vs_cur[0], fmt="pts",
                          x_label="tour")
        msg = f"Tour {k} : contre les règles {vs_rules[0]:+.1f} ± {vs_rules[1]:.1f}"
        if vs_cur:
            msg += f", contre la prise actuelle {vs_cur[0]:+.1f} ± {vs_cur[1]:.1f}"
        log(msg + (" → adopté" if adopted else " → gardé l'ancien"))
        s.update(done=2, total=2, force=True)
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Réseau de prise : apprendre à prendre à partir des résultats")
    parser.add_argument("--tours", type=int, default=1)
    parser.add_argument("--donnes", type=int, default=300000, help="donnes jouées à chaque tour")
    parser.add_argument("--jeu", choices=["hybride", "reseau"], default="reseau",
                        help="qui joue la carte pendant la génération")
    parser.add_argument("--mondes", type=int, default=8, help="mondes du bot hybride (avec --jeu hybride)")
    parser.add_argument("--partenaire", choices=["bot", "humain", "tous"], default="bot",
                        help="« humain » : chaque bot a un faux humain pour partenaire (modélisation du partenaire) ; "
                             "« tous » : un bot seul avec trois faux humains")
    parser.add_argument("--regles", choices=["projet", "belote.com"], default="projet",
                        help="règles des donnes jouées (« belote.com » : annonces hors contrat ; réseau à part)")
    parser.add_argument("--exploration", type=float, default=1 / 3, help="part d'enchères choisies au hasard")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fenetre", type=int, default=2, help="nombre de derniers jeux de données utilisés")
    parser.add_argument("--duel", type=int, default=10000, help="donnes de chaque duel de sélection")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--reprendre", action="store_true", help="continuer la génération interrompue (pause)")
    parser.add_argument("--deja", type=int, default=0, help="tours déjà faits avant une pause (reprise)")
    parser.add_argument("--status", default=None)
    parser.add_argument("--stop-file", default=None)
    args = parser.parse_args()
    from .jobs import Progress

    job = Progress(args.status, args.stop_file, "bidnet")
    job.update(phase="Démarrage", done=0, total=1000, force=True)
    try:
        hist = run(args.tours, args.donnes, args.epochs, args.workers, args.fenetre, args.duel, args.jeu,
                   args.exploration, args.mondes, job=job, log=lambda m: print(m, flush=True),
                   partner=args.partenaire, resume=args.reprendre, skip=args.deja, rules=args.regles)
    except Exception as e:
        job.finish("error", phase=f"Erreur : {e}")
        raise
    adopted = sum(r["adopte"] for r in hist)
    job.finish("stopped" if job.should_stop() else "done",
               phase=f"{len(hist)} tour(s) terminé(s), {adopted} nouveau(x) réseau(x) de prise adopté(s)",
               rounds_done=args.deja + len(hist))


if __name__ == "__main__":
    main()
