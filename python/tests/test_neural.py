"""Tests du réseau de neurones (ignorés si PyTorch n'est pas installé)."""

import pytest

torch = pytest.importorskip("torch")

from belote_ia import Deal, play_deal  # noqa: E402
from belote_ia.agents import make_bot  # noqa: E402
from belote_ia.neural.agent import NeuralAgent  # noqa: E402
from belote_ia.neural.datagen import generate  # noqa: E402
from belote_ia.neural.model import BeloteNet, save_model  # noqa: E402
from belote_ia.neural.selfplay import Config, train as train_rl  # noqa: E402
from belote_ia.neural.train import train  # noqa: E402


def test_chaine_complete(tmp_path):
    data = tmp_path / "data"
    n = generate(4, data, workers=1, worlds=2, deals_per_shard=2, seed=1)
    assert n > 0
    res = train(data, tmp_path / "reseau.pt", epochs=1, batch=64, device="cpu")
    assert (tmp_path / "reseau.pt").exists()
    assert 0 <= res["history"][-1]["val_accuracy"] <= 1
    agent = NeuralAgent(tmp_path / "reseau.pt", 1)
    agents = [agent, make_bot("regles", 2), NeuralAgent(tmp_path / "reseau.pt", 3, greedy=False), make_bot("moyen", 4)]
    for seed in range(3):
        play_deal(Deal.from_seed(seed, seed % 4), agents)  # aucun coup illégal


def test_renforcement_une_iteration(tmp_path):
    save_model(BeloteNet(64), tmp_path / "depart.pt")
    cfg = Config(iterations=1, deals_per_iter=16, parallel=8, eval_every=1, eval_deals=2, device="cpu")
    out = train_rl(cfg, start=tmp_path / "depart.pt", out=tmp_path / "rl.pt", log_path=tmp_path / "log.jsonl")
    assert out.exists()
    assert "eval" in (tmp_path / "log.jsonl").read_text()


def test_versions_et_reprise(tmp_path, monkeypatch):
    monkeypatch.setenv("BELOTA_MODELS", str(tmp_path))
    from belote_ia.neural import save_version, version_label, versions_dir

    save_model(BeloteNet(64), tmp_path / "reseau.pt")
    v = save_version(tmp_path / "reseau.pt", "reseau")
    assert v.parent == versions_dir() and v.exists()
    assert version_label("reseau_rl_20261210-234012") == "Réseau RL du 10/12 23:40"
    cfg = Config(iterations=1, deals_per_iter=8, parallel=8, eval_every=100, device="cpu")
    out = train_rl(cfg)  # repart de models/reseau.pt
    assert out == tmp_path / "reseau_rl.pt" and out.exists()
    assert len(list(versions_dir().glob("reseau_rl_*.pt"))) == 1


def test_composants_et_calibration(tmp_path, monkeypatch):
    """Estimation d'après les composants, puis d'après une calibration (en tout petit)."""
    from belote_ia.neural import calibrate, hardware, jobs

    monkeypatch.setenv("BELOTA_MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(hardware, "_cpu_cache", None)
    monkeypatch.setattr(hardware, "cpu_name", lambda: "13th Gen Intel(R) Core(TM) i5-13450HX")
    cpu = hardware.cpu_info()
    assert (cpu["p_cores"], cpu["e_cores"], cpu["threads"]) == (6, 4, 16)
    assert "6 cœurs P + 4 cœurs E" in hardware.describe()
    # Les cœurs E et les seconds fils rapportent moins qu'un cœur P.
    assert hardware.capacity(6) == 6
    assert 6 < hardware.capacity(10) < 10
    assert hardware.capacity(16) - hardware.capacity(10) < 2
    assert hardware.capacity(40) == hardware.capacity(16)

    params = {"deals": 1000, "worlds": 24, "workers": 15}
    assert jobs.load_timings()["source"] == "composants"
    avant = jobs.estimate("datagen", params, False)
    assert avant > jobs.estimate("datagen", {**params, "deals": 100}, False)

    monkeypatch.setattr(calibrate, "BENCH", (7, 1, 2))
    monkeypatch.setattr(calibrate, "BENCH_REFERENCE_SEC", 0.5)
    res = calibrate.run(workers=2)
    assert res["calib_capacity"] > 0 and res["datagen_sec_per_deal_world"] > 0
    t = jobs.load_timings()
    assert t["source"] == "calibration" and t["selfplay_play_sec_per_deal"] == res["selfplay_play_sec_per_deal"]
    assert jobs.estimate("datagen", params, False) != avant


def test_renforcement_sur_plusieurs_processus(tmp_path):
    """Les donnes jouées par des processus séparés (numpy) donnent des décisions cohérentes,
    et l'évaluation répartie donne exactement le même résultat qu'en série."""
    import random

    import numpy as np

    from belote_ia.neural.npnet import NumpyNet, masked_log_softmax
    from belote_ia.neural.ppo import collect, evaluate
    from belote_ia.neural.workers import ParallelPlay

    net = BeloteNet(64)
    # Le calcul numpy est bien celui de PyTorch.
    x = torch.rand(5, net.trunk[0].in_features)
    lt, vt = net(x)
    ln, vn = NumpyNet.from_torch(net).forward(x.numpy())
    assert np.allclose(lt.detach().numpy(), ln, atol=1e-4) and np.allclose(vt.detach().numpy(), vn, atol=1e-4)
    mask = np.zeros((5, 40), bool)
    mask[:, [3, 7, 33]] = True
    lp = masked_log_softmax(ln, mask)
    assert np.allclose(np.exp(lp).sum(1), 1) and np.all(np.exp(lp)[~mask] < 1e-12)

    runner = ParallelPlay(2)
    try:
        cfg = Config(deals_per_iter=12, parallel=4, device="cpu")
        batch, stats = collect(net, [BeloteNet(64).eval()], cfg, random.Random(1), "cpu", runner)
        n = len(batch["action"])
        assert n > 0 and batch["X"].shape == (n, net.trunk[0].in_features) and len(stats["reward"]) == 12
        assert all(batch["mask"][i, a] for i, a in enumerate(batch["action"]))  # actions autorisées
        assert np.all(batch["logp"] <= 0)
        assert evaluate(net, 6, 3, runner) == evaluate(net, 6, 3)
    finally:
        runner.close()

    out = train_rl(Config(iterations=2, deals_per_iter=16, parallel=8, eval_every=2, eval_deals=2, device="cpu",
                          workers=2), out=tmp_path / "rl.pt", log_path=tmp_path / "log.jsonl")
    assert out.exists() and "eval" in (tmp_path / "log.jsonl").read_text()


def test_adversaires_forts():
    """Le réglage « adversaires forts » ne fait jouer que Règles / Bon joueur quand il vaut 1,
    et ne change rien aux donnes quand il vaut 0."""
    import random

    import numpy as np

    from belote_ia.neural import workers
    from belote_ia.neural.npnet import NumpyNet

    net = NumpyNet.from_torch(BeloteNet(64))
    import belote_ia.agents as agents_mod

    seen = []

    orig = agents_mod.make_bot

    def spy(key, seed=None):
        seen.append(key)
        return orig(key, seed)

    agents_mod.make_bot = spy
    try:
        workers.play_games(workers.numpy_policy(net), [], 6, 3, 0.0, random.Random(0), np.random.default_rng(0),
                           snapshot_prob=0.0, strong_prob=1.0)
    finally:
        agents_mod.make_bot = orig
    assert seen and set(seen) <= {"regles", "bon"}
    a, _ = workers.play_games(workers.numpy_policy(net), [], 4, 2, 0.5, random.Random(1), np.random.default_rng(1))
    b, _ = workers.play_games(workers.numpy_policy(net), [], 4, 2, 0.5, random.Random(1), np.random.default_rng(1),
                              strong_prob=0.0)
    assert np.array_equal(a["action"], b["action"])


def test_reseau_en_rust_identique_a_pytorch(tmp_path):
    """Le réseau calculé par le moteur Rust donne les mêmes nombres que PyTorch."""
    import numpy as np

    from belote_ia import Deal
    from belote_ia._moteur import RustNet
    from belote_ia.neural.model import BeliefNet, save_model

    for net in (BeloteNet(64), BeliefNet(32)):
        net.eval()
        save_model(net, tmp_path / "n.pt")
        rust = RustNet(str(tmp_path / "n.bin"))
        d = Deal.from_seed(3, 1)
        while (s := d.current_player()) is not None:
            o = d.observation(s)
            with torch.no_grad():
                ref = net(torch.tensor([o["features"]], dtype=torch.float32))
            ref = [r.numpy().ravel() for r in (ref if isinstance(ref, tuple) else (ref,))]
            got = rust.forward(o["features"])
            assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(ref, got))
            assert np.allclose(rust.forward(d.observation(s, "bytes")["features"])[0], got[0])
            d.apply(o["legal_actions"][-1])


def test_reseau_de_croyance(tmp_path, monkeypatch):
    """Données avec les vraies mains, apprentissage, et PIMC guidé par la croyance."""
    import numpy as np

    from belote_ia import Deal
    from belote_ia._moteur import DECLARE_YES, pimc_sample_worlds, pimc_scores
    from belote_ia.agents import BOTS, refresh_bots
    from belote_ia.neural.belief import _gen_task, train_belief
    from belote_ia.neural.datagen import _work

    monkeypatch.setenv("BELOTA_MODELS", str(tmp_path / "models"))
    # Les données d'imitation contiennent maintenant aussi les vraies mains.
    _work((1, 3, 2, str(tmp_path / "im" / "a.npz")))
    with np.load(tmp_path / "im" / "a.npz") as z:
        assert z["owner"].shape == (len(z["action"]), 32)
        assert set(np.unique(z["owner"])) <= {-1, 0, 1, 2}
    n = _gen_task((2, 20, str(tmp_path / "cr" / "b.npz")))
    assert n > 300
    res = train_belief([tmp_path / "cr", tmp_path / "im"], tmp_path / "models" / "croyance" / "croyance.pt",
                       epochs=1, hidden=32, device="cpu")
    belief = tmp_path / "models" / "croyance" / "croyance.bin"
    assert belief.exists() and res["history"][0]["val_accuracy"] > 0.3
    refresh_bots()
    try:
        assert "pimc_croyance" in BOTS
    finally:
        monkeypatch.undo()
        refresh_bots()

    d = Deal.from_seed(8, 0)
    while (s := d.current_player()) is not None:
        o = d.observation(s)
        if o["phase"] == "jeu" and DECLARE_YES not in o["legal_actions"] and len(o["tricks"]) == 2:
            worlds = pimc_sample_worlds(o, 20, 1, None, str(belief))
            assert len(worlds) == 20
            for w in worlds:
                assert sorted(w[s]) == sorted(o["hand"])
                assert [len(h) for h in w] == [len(d.hand(k)) for k in range(4)]
            scores = pimc_scores(o, 4, 1, 1, None, str(belief))
            assert sorted(c for c, _ in scores) == sorted(o["legal_actions"])
            break
        d.apply(o["legal_actions"][0])


def test_bot_hybride(tmp_path):
    """Le bot hybride joue des coups légaux, et le réseau calculé par Rust joue comme PyTorch."""
    from belote_ia import Deal
    from belote_ia._moteur import DECLARE_YES, hybrid_scores
    from belote_ia.hybrid import HybridAgent, RustNetAgent
    from belote_ia.neural.agent import NeuralAgent
    from belote_ia.neural.datagen import _work
    from belote_ia.neural.model import save_model
    from belote_ia.table import play_deal

    torch.manual_seed(1)
    save_model(BeloteNet(64), tmp_path / "n.pt")
    rust, torch_bot = RustNetAgent(tmp_path / "n.bin"), NeuralAgent(tmp_path / "n.pt")
    from belote_ia.agents import make_bot

    bidder = make_bot("regles", 1)
    same = total = 0
    checked = False
    for seed in range(20):  # (certaines donnes sont redistribuées : personne ne prend)
        d = Deal.from_seed(seed, 2)
        while (s := d.current_player()) is not None:
            o = d.observation(s)
            if len(o["legal_actions"]) > 1:
                total += 1
                same += rust.choose(o) == torch_bot.choose(o)
                if o["phase"] == "jeu" and DECLARE_YES not in o["legal_actions"] and not checked:
                    sc = hybrid_scores(o, str(tmp_path / "n.bin"), 4, 1, 2)
                    assert sorted(c for c, _ in sc) == sorted(o["legal_actions"])
                    checked = True
            # (la prise est faite par le bot à règles : un réseau non entraîné passe toujours)
            d.apply(bidder.choose(o) if o["phase"] != "jeu" else rust.choose(o))
        if checked:
            break
    assert checked and same == total
    # Une donne complète avec des bots hybrides (prise par le réseau, puis par les règles).
    o = play_deal(Deal.from_seed(5, 0), [HybridAgent(tmp_path / "n.bin", k, worlds=3, threads=1,
                                                      bidding="regles" if k % 2 else "reseau") for k in range(4)])
    assert o["kind"] in ("normal", "dedans", "capot", "litige", "redistribution") or o["points"]
    # Le bot hybride peut servir de professeur pour la génération de données.
    _work((3, 2, 3, str(tmp_path / "d.npz"), str(tmp_path / "n.bin"), None))
    assert (tmp_path / "d.npz").exists()


def test_hybride_precis(tmp_path):
    """Précision adaptative et égalités départagées comme un humain : donnes complètes et légales."""
    from belote_ia import Deal
    from belote_ia.hybrid import HybridAgent
    from belote_ia.table import play_deal

    torch.manual_seed(3)
    save_model(BeloteNet(64), tmp_path / "n.pt")
    agents = [HybridAgent(str(tmp_path / "n.bin"), k, worlds=4, threads=1, bidding="regles",
                          refine_gap=1000.0, refine_worlds=4, human_ties=True) for k in range(4)]
    play_deal(Deal.from_seed(5, 2), agents)


def test_bots_face_aux_humains():
    """Face à des humains, un bot qui imagine des donnes en imagine au moins 64 ; les autres ne changent pas."""
    from belote_ia.agents import HUMAN_TABLE_WORLDS, for_humans, make_bot

    class FakeSearch:
        worlds = 32

    assert for_humans(FakeSearch()).worlds == HUMAN_TABLE_WORLDS == 64
    big = FakeSearch()
    big.worlds = 128
    assert for_humans(big).worlds == 128
    regles = make_bot("regles", 1)
    assert for_humans(regles) is regles and not hasattr(regles, "worlds")


def test_encheres_par_la_recherche(tmp_path):
    """La prise par la recherche note toutes les enchères légales et joue des donnes complètes."""
    from belote_ia import Deal
    from belote_ia._moteur import hybrid_bid_scores
    from belote_ia.hybrid import HybridAgent
    from belote_ia.table import play_deal

    save_model(BeloteNet(64), tmp_path / "n.pt")
    d = Deal.from_seed(3, 0)
    o = d.observation(d.current_player())
    sc = hybrid_bid_scores(o, str(tmp_path / "n.bin"), 4, 1)
    assert sorted(a for a, _ in sc) == sorted(o["legal_actions"])
    agents = [HybridAgent(tmp_path / "n.bin", k, worlds=2, threads=1, bidding="recherche") for k in range(4)]
    for seed in range(2):
        play_deal(Deal.from_seed(seed, seed % 4), agents)  # aucun coup illégal


def test_iteration_experte(tmp_path, monkeypatch):
    """Un tour complet (génération, imitation, renforcement, duel) sur un tout petit exemple."""
    from belote_ia.neural import iterate

    monkeypatch.setenv("BELOTA_MODELS", str(tmp_path / "models"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    save_model(BeloteNet(64), tmp_path / "models" / "reseau.pt")
    hist = iterate.iterate(rounds=1, deals=4, worlds=2, epochs=1, rl_iterations=0, duel_deals=4, workers=1, log=lambda m: None)
    # Réseau neuf d'une autre taille
    hist = iterate.iterate(rounds=1, deals=4, worlds=2, epochs=1, rl_iterations=0, duel_deals=4, workers=1,
                           log=lambda m: None, size=96)
    import torch
    assert torch.load(tmp_path / "models" / "iteration" / "candidat.pt", weights_only=False)["hidden"] == 96
    assert len(hist) == 1 and hist[0]["decisions"] > 0
    assert (tmp_path / "models" / "iteration" / "historique.jsonl").exists()
    assert (tmp_path / "models" / "reseau.bin").exists()
    # Sélection par un duel des bots hybrides (chacun construit sur un réseau).
    hist = iterate.iterate(rounds=1, deals=4, worlds=2, epochs=1, duel_deals=4, workers=1,
                           log=lambda m: None, selection="hybride")
    assert hist[0]["selection"] == "hybride"


def test_fin_de_donne_calculee(tmp_path):
    """Avec la fin calculée par le solveur, le bot hybride joue des donnes complètes et légales."""
    from belote_ia import Deal
    from belote_ia.hybrid import HybridAgent
    from belote_ia.table import play_deal

    save_model(BeloteNet(64), tmp_path / "n.pt")
    for eg in (4, 8):
        agents = [HybridAgent(tmp_path / "n.bin", k, worlds=2, threads=1, bidding="regles", endgame=eg) for k in range(4)]
        for seed in range(3):
            play_deal(Deal.from_seed(seed, seed % 4), agents)


def test_reseau_de_prise(tmp_path, monkeypatch):
    """Génération, apprentissage et bot « prise apprise » sur un tout petit exemple."""
    from belote_ia import Deal
    from belote_ia.hybrid import HybridAgent
    from belote_ia.neural import bidnet
    from belote_ia.table import play_deal

    monkeypatch.chdir(tmp_path)
    save_model(BeloteNet(64), tmp_path / "n.pt")
    n = bidnet.generate(20, str(tmp_path / "n.bin"), tmp_path / "data", 1, "reseau")
    assert n > 0
    res = bidnet.train([tmp_path / "data"], tmp_path / "prise.pt", epochs=1, hidden=64, log=lambda m: None)
    assert res["samples"] == n
    agents = [HybridAgent(tmp_path / "n.bin", k, worlds=2, threads=1, bidding="apprise", bid_net=tmp_path / "prise.bin")
              for k in range(4)]
    for seed in range(2):
        play_deal(Deal.from_seed(seed, seed % 4), agents)


def test_tours_du_reseau_de_prise(tmp_path, monkeypatch):
    """Deux tours complets (génération, apprentissage, duels de sélection) en tout petit."""
    from belote_ia.neural import bidnet

    monkeypatch.setenv("BELOTA_MODELS", str(tmp_path / "models"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    save_model(BeloteNet(64), tmp_path / "models" / "reseau.pt")
    hist = bidnet.run(rounds=2, deals=20, epochs=1, workers=1, duel_deals=10, log=lambda m: None)
    assert len(hist) == 2
    assert (tmp_path / "models" / "prise" / "historique.jsonl").exists()
    # Partenaire humain : réseau de prise à part (prise_humain.pt), jeux de données à part.
    hist = bidnet.run(rounds=1, deals=6, epochs=1, workers=1, duel_deals=4, partner="humain", log=lambda m: None)
    assert hist[0]["jeux_de_donnees"] == 1 and bidnet.prise_path("reseau", "humain").name == "prise_humain.pt"
    # Un bot seul avec trois faux humains : variante à part, comparée à la prise des bots.
    hist = bidnet.run(rounds=1, deals=8, epochs=1, workers=1, duel_deals=4, partner="tous", log=lambda m: None)
    assert hist[0]["jeux_de_donnees"] == 1
    assert bidnet.prise_path("reseau", "tous").name == "prise_humains.pt"
    # Données jouées par le bot hybride : réseau de prise à part, jeux de données à part.
    hist = bidnet.run(rounds=1, deals=4, epochs=1, workers=1, duel_deals=10, play="hybride", worlds=2,
                      log=lambda m: None)
    assert hist[0]["jeux_de_donnees"] == 1


def test_reprise_de_l_imitation(tmp_path):
    """Arrêt après la 1re époque, puis reprise : l'apprentissage continue à l'époque 2."""
    from belote_ia.neural.datagen import generate
    from belote_ia.web.training import resume_params

    class Job:
        def __init__(self, stop_after):
            self.n, self.stop_after, self.data = 0, stop_after, {}

        def update(self, **kw):
            pass

        def point(self, chart, series, x, y, **kw):
            self.data.setdefault(chart, []).append((x, y))

        def should_stop(self):
            self.n += 1
            return self.stop_after is not None and len(self.data.get("Précision (validation)", [])) >= self.stop_after

    data = tmp_path / "d"
    generate(4, data, workers=1, worlds=2, deals_per_shard=2, seed=1)
    out = tmp_path / "reseau.pt"
    res = train(data, out, epochs=3, batch=64, device="cpu", job=Job(1), keep_version=False)
    assert len(res["history"]) == 1 and (tmp_path / "reprise" / "reseau.pt").exists()
    job = Job(None)
    res = train(data, out, epochs=3, batch=64, device="cpu", job=job, keep_version=False, resume=True)
    assert [r["epoch"] for r in res["history"]] == [1, 2, 3]
    assert not (tmp_path / "reprise" / "reseau.pt").exists()
    # Réglages de reprise calculés par le serveur
    assert resume_params("datagen", {"deals": 1000, "dataset": "x"}, {"state": "stopped", "done": 400})["params"]["deals"] == 600
    r = resume_params("bidnet", {"rounds": 3}, {"state": "stopped", "rounds_done": 1})["params"]
    assert r["rounds"] == 3 and r["skip"] == 1 and r["_reprise"]
    assert resume_params("bidnet", {"rounds": 3}, {"state": "done", "rounds_done": 3}) is None


def test_modele_des_humains_dans_les_donnes_imaginees(tmp_path):
    """Avec le partenaire (ou les autres) joués par le bot à règles dans les déroulés, les donnes restent légales."""
    from belote_ia import Deal
    from belote_ia.hybrid import HybridAgent
    from belote_ia.table import play_deal

    save_model(BeloteNet(64), tmp_path / "n.pt")
    for mh in ("partenaire", "autres"):
        agents = [HybridAgent(tmp_path / "n.bin", k, worlds=2, threads=1, bidding="regles", model_humans=mh) for k in range(4)]
        assert agents[1].humans_mask({"seat": 1}) == (0b1000 if mh == "partenaire" else 0b1101)
        for seed in range(2):
            play_deal(Deal.from_seed(seed, seed % 4), agents)


def test_reprise_au_milieu_d_un_tour(tmp_path, monkeypatch):
    """Pause pendant la génération d'un tour du réseau de prise, puis reprise dans le même dossier."""
    from belote_ia.neural import bidnet

    monkeypatch.setenv("BELOTA_MODELS", str(tmp_path / "models"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    save_model(BeloteNet(64), tmp_path / "models" / "reseau.pt")

    class Job:
        def __init__(self, stop):
            self.stop, self.calls = stop, 0

        def update(self, **kw):
            if kw.get("done") and kw.get("total") and kw["done"] > 0:
                self.calls += 1

        def point(self, *a, **kw):
            pass

        def should_stop(self):
            return self.stop and self.calls > 0

    hist = bidnet.run(rounds=1, deals=40, epochs=1, workers=1, duel_deals=4, job=Job(True), log=lambda m: None)
    assert hist == []
    (folder,) = bidnet.DATA_ROOT.glob("*")
    first = len(list(folder.glob("*.npz")))
    assert 0 < first < 8 and not (folder / "termine.json").exists()
    hist = bidnet.run(rounds=1, deals=40, epochs=1, workers=1, duel_deals=4, job=Job(False), log=lambda m: None,
                      resume=True)
    assert len(hist) == 1 and len(list(bidnet.DATA_ROOT.glob("*"))) == 1  # même dossier
    assert (folder / "termine.json").exists() and len(list(folder.glob("*.npz"))) == 8


def test_reprise_garde_temps_et_courbes(tmp_path, monkeypatch):
    """Après une pause, la tâche reprise continue son temps écoulé et ses courbes."""
    import json

    from belote_ia.neural.jobs import Progress

    old = {"elapsed": 600.0, "charts": {"Donnes jouées": {"fmt": "int", "x": "minutes",
                                                          "series": {"donnes (tour 2)": [[5, 100], [10, 2000]]}}}}
    (tmp_path / "old.json").write_text(json.dumps(old), encoding="utf-8")
    monkeypatch.setenv("BELOTA_REPRISE_ETAT", str(tmp_path / "old.json"))
    p = Progress(tmp_path / "status.json", None, "bidnet")
    assert p.minutes() >= 10
    p.point("Donnes jouées", "donnes (tour 2)", p.minutes(), 50, cumulative=True)
    pts = p.data["charts"]["Donnes jouées"]["series"]["donnes (tour 2)"]
    assert len(pts) == 3 and pts[-1][1] == 2050
    st = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert st["elapsed"] >= 600


def test_lignes_de_commande_des_tours(tmp_path):
    """Les commandes des cartes 5 et 6 vont jusqu'au bout et écrivent leur état final."""
    import json
    import os
    import subprocess
    import sys

    (tmp_path / "models").mkdir()
    save_model(BeloteNet(64), tmp_path / "models" / "reseau.pt")
    env = dict(os.environ, BELOTA_MODELS=str(tmp_path / "models"))
    for cmd in (["belote_ia.neural.bidnet", "--tours", "1", "--donnes", "10", "--epochs", "1", "--duel", "4"],
                ["belote_ia.neural.iterate", "--tours", "1", "--donnes", "6", "--mondes", "2", "--epochs", "1",
                 "--iterations", "0", "--duel", "4"]):
        st = tmp_path / "st.json"
        r = subprocess.run([sys.executable, "-m", *cmd, "--workers", "1", "--status", str(st)], cwd=tmp_path, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-500:]
        assert json.loads(st.read_text(encoding="utf-8"))["state"] == "done"


def test_entrees_derivees(tmp_path):
    """Réseau à entrées dérivées (6.15) : élargi sans changer son jeu, appris, utilisé partout."""
    import numpy as np

    from belote_ia._moteur import DERIVED_SIZE, FEATURE_SIZE, hybrid_scores
    from belote_ia.hybrid import HybridAgent, RustNetAgent
    from belote_ia.neural.model import WITH_DERIVED, load_model, widen
    from belote_ia.neural.npnet import NumpyNet
    from belote_ia.neural.workers import GreedyNumpyAgent

    assert WITH_DERIVED == FEATURE_SIZE + DERIVED_SIZE
    # Les entrées dérivées sont dans chaque observation (liste ou octets).
    d = Deal.from_seed(3, 0)
    o = d.observation(d.current_player())
    assert len(o["derived"]) == DERIVED_SIZE
    assert len(d.observation(d.current_player(), "bytes")["derived"]) == 4 * DERIVED_SIZE

    # Élargir un réseau ne change pas ses sorties (les nouvelles entrées partent de 0).
    torch.manual_seed(0)
    small = BeloteNet(64)
    big = widen(small)
    x = torch.rand(5, FEATURE_SIZE)
    xd = torch.cat([x, torch.rand(5, DERIVED_SIZE)], 1)
    assert torch.allclose(small(x)[0], big(xd)[0], atol=1e-6)

    # Apprentissage d'un réseau élargi, à partir de données récentes (qui ont les entrées « D »).
    data = tmp_path / "data"
    generate(4, data, workers=1, worlds=2, deals_per_shard=2, seed=1)
    save_model(small, tmp_path / "depart.pt")
    train(data, tmp_path / "large.pt", epochs=1, batch=64, device="cpu", init=tmp_path / "depart.pt", derived=True)
    model, _ = load_model(tmp_path / "large.pt")
    assert model.inputs == WITH_DERIVED
    # Le même réseau (PyTorch, numpy, Rust) choisit la même carte, et le bot hybride s'en sert.
    agents = [NeuralAgent(tmp_path / "large.pt", 1), RustNetAgent(tmp_path / "large.bin"),
              GreedyNumpyAgent(NumpyNet.from_torch(model))]
    for seed in range(6):
        d = Deal.from_seed(seed, seed % 4)
        while (s := d.current_player()) is not None:
            o = d.observation(s)
            choices = {a.choose(o) for a in agents}
            assert len(choices) == 1
            if o["phase"] == "jeu" and len(o["legal_actions"]) > 1:
                sc = hybrid_scores(o, str(tmp_path / "large.bin"), 3, 1, 2)
                assert sorted(c for c, _ in sc) == sorted(o["legal_actions"])
            d.apply(choices.pop())
    play_deal(Deal.from_seed(9, 1), [HybridAgent(tmp_path / "large.bin", k, worlds=3, threads=1) for k in range(4)])
    assert np.isfinite(NumpyNet.from_torch(model).forward(np.zeros((1, WITH_DERIVED), np.float32))[0]).all()


def test_quasi_egalite_choix_naturel(tmp_path):
    """Avec des humains, deux cartes à moins d'un point d'écart sont départagées comme un humain."""
    from belote_ia.agents import HUMAN_TIE_GAP, for_humans
    from belote_ia.hybrid import HybridAgent
    from belote_ia.neural.export import export_bin

    export_bin(BeloteNet(32), tmp_path / "n.bin")
    bot = HybridAgent(tmp_path / "n.bin", 1, worlds=2, threads=1)
    assert bot.tie_gap < 1e-6
    for_humans(bot)
    assert bot.human_ties and bot.tie_gap == HUMAN_TIE_GAP
    # Le choix fait partie des cartes à moins d'un point de la meilleure.
    for seed in range(4):
        d = Deal.from_seed(seed, 0)
        while (s := d.current_player()) is not None:
            o = d.observation(s)
            a = bot.choose(o)
            if bot.last_values and o["phase"] == "jeu":
                assert bot.last_values[a] >= max(bot.last_values.values()) - HUMAN_TIE_GAP
            d.apply(a)
