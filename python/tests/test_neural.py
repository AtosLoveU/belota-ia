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
