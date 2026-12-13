"""Tests de l'arène : calcul du classement Elo et tournois."""

from belote_ia.arena import (
    ANCHOR_ELO,
    MODE_ELO,
    MODE_PARTNER,
    PairResult,
    elo_ratings,
    partner_ratings,
    run_tournament,
)
from belote_ia.records import GameRecorder


def pair(a, b, wa, wb, ties=0):
    n = wa + wb + ties
    return PairResult(MODE_ELO, a, b, n, wa, ties, wb, 0.0, 0.0)


def test_elo_ordre_et_repere():
    pairs = [pair("regles", "moyen", 60, 40), pair("regles", "aleatoire", 95, 5), pair("moyen", "aleatoire", 90, 10)]
    r = {x["bot"]: x for x in elo_ratings(pairs)}
    assert r["regles"]["elo"] == ANCHOR_ELO
    assert r["regles"]["elo"] > r["moyen"]["elo"] > r["aleatoire"]["elo"]
    # 60 % de victoires ≈ 70 points Elo d'écart (ordre de grandeur)
    assert 30 < r["regles"]["elo"] - r["moyen"]["elo"] < 120
    assert all(x["margin"] > 0 for x in r.values())


def test_egalite_parfaite():
    r = {x["bot"]: x for x in elo_ratings([pair("regles", "bon", 50, 50)])}
    assert abs(r["bon"]["elo"] - 1500) < 1e-6


def test_classement_partenaire():
    pairs = [PairResult(MODE_PARTNER, "regles", "reference", 4, 0, 0, 0, 40.0, 500.0)]
    r = partner_ratings(pairs)[0]
    assert r["mean_diff"] == 10.0 and r["margin"] > 0


def test_petit_tournoi_et_enregistrement(tmp_path):
    results = run_tournament(["regles", "aleatoire", "moyen"], deals_per_pair=10, workers=1, seed=1)
    assert len([p for p in results if p.mode == MODE_ELO]) == 3
    assert len([p for p in results if p.mode == MODE_PARTNER]) == 3
    rec = GameRecorder(tmp_path / "a.db")
    rec.record_arena(results, 10)
    rec.record_arena(results, 10)
    assert len(rec.arena_pairs()) == 12
    assert rec.arena_info()["runs"] == 2
    ranking = elo_ratings(rec.arena_pairs())
    assert ranking[-1]["bot"] == "aleatoire"
    rec.clear_arena()
    assert rec.arena_pairs() == []


def test_annulation_duel_et_tournoi():
    """Un duel ou un tournoi s'arrête dès qu'on le demande, sans résultat."""
    import pytest

    from belote_ia.arena import run_tournament
    from belote_ia.evaluation import Cancelled, duel

    seen = []

    def stop_after_3() -> bool:
        return len(seen) >= 3

    with pytest.raises(Cancelled):
        duel("regles", "moyen", 1000, progress=lambda d, t: seen.append(d), should_stop=stop_after_3)
    assert len(seen) == 3
    with pytest.raises(Cancelled):
        run_tournament(["regles", "moyen", "aleatoire"], deals_per_pair=500, workers=2, should_stop=lambda: True)


def test_versions_et_duels_manquants(tmp_path, monkeypatch):
    """Un réseau réentraîné rend périmés les résultats de ses bots ; seuls les manquants sont rejoués."""
    import os
    import time

    from belote_ia import arena

    monkeypatch.setenv("BELOTA_MODELS", str(tmp_path))
    pt = tmp_path / "reseau_rl.pt"
    pt.write_bytes(b"x")
    v1 = arena.bot_version("hybride_regles")
    assert arena.bot_version("regles") == "1"
    old = arena.PairResult("elo", "regles", "hybride_regles", 10, 5, 0, 5, 0.0, 0.0, "1", v1)
    legacy = arena.PairResult("elo", "regles", "bon", 10, 5, 0, 5, 0.0, 0.0)  # sans version
    assert arena.current_pairs([old, legacy]) == [old, legacy]
    os.utime(pt, (time.time() + 100, time.time() + 100))  # « réentraîné »
    assert arena.current_pairs([old, legacy]) == [legacy]
    jobs = arena.missing_jobs(["regles", "bon", "moyen"], 30, [legacy], include_partner=False)
    assert sorted((j[1], j[2], j[3]) for j in jobs) == [("bon", "moyen", 30), ("regles", "bon", 20), ("regles", "moyen", 30)]


def test_duel_en_pause_puis_repris():
    """Pause après 5 donnes : les donnes jouées sont gardées et la reprise les ajoute au résultat."""
    from belote_ia.evaluation import Cancelled, duel

    calls = [0]

    def stop():
        calls[0] += 1
        return calls[0] > 5

    try:
        duel("regles", "aleatoire", 20, seed=1, should_stop=stop)
        raise AssertionError("le duel aurait dû s'arrêter")
    except Cancelled as c:
        partial = c.partial
    assert partial.deals == 5
    res = duel("regles", "aleatoire", 15, seed=2, before=partial)
    assert res.deals == 20
