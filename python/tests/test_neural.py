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
