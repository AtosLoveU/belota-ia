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
    assert t["source"] == "calibration" and t["selfplay_sec_per_deal"] == res["selfplay_sec_per_deal"]
    assert jobs.estimate("datagen", params, False) != avant
