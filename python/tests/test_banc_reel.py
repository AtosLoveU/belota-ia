"""Banc d'essai sur les vraies parties, variantes de règles, prudence à la prise."""

from belote_ia import Deal
from belote_ia.agents import make_bot
from belote_ia.banc_reel import load_deals, make_agent, positions, run
from belote_ia.variantes import RULESETS, bot_for, make_rules, variant_of, with_rules


def _file(tmp_path, seeds=(2, 5)):
    from test_import import deal_text

    texts = [deal_text(s, s % 4)[0] for s in seeds]
    f = tmp_path / "p.txt"
    f.write_text("bot: regles\nregles: belote.com\n\n" + "\n\n".join(texts), encoding="utf-8")
    return f


def test_variantes():
    assert make_rules("projet") is None and make_rules(None) is None
    r = make_rules("belote.com")
    assert r.declarations_count_for_contract is False and r.must_overtrump is True
    assert variant_of(r) == "belote.com" and variant_of(None) == "projet"
    assert variant_of({"declarations_count_for_contract": False}) == "belote.com"
    assert set(RULESETS) >= {"projet", "belote.com"}
    bot = with_rules(make_bot("regles", 1), r)  # (sans recherche : rien à régler, pas d'erreur)
    assert bot is not None
    assert bot_for("regles", "belote.com") == "regles"
    # Les règles changent le résultat : contrat jugé sans les annonces.
    d = Deal.from_seed(3, 0, r)
    assert d.rules.declarations_count_for_contract is False  # les règles suivent la donne


def test_banc_reel(tmp_path):
    f = _file(tmp_path)
    deals = load_deals([str(f), str(f)])  # le même fichier deux fois : pas de doublons
    assert len(deals) == 2 and all(rd.variant == "belote.com" for rd in deals)
    pos = positions(deals, "toutes")
    mine = positions(deals, "moi")
    assert len(pos) > len(mine) > 0 and all(p.seat == 0 for p in mine)
    assert all(p.seat == 0 for p in positions(deals, "prise"))
    r = run([str(f)], ["regles", "prudent"], runs=1, follow="regles", places="moi", log=lambda m: None)
    assert r["deals"] == 2 and r["positions"] == len(mine)
    for row in r["pairs"]:
        assert row["positions"] >= 1 and row["a"] < row["b"]
    # Options d'un bot : prudence et nombre de donnes imaginées (ignorées sans recherche → erreur claire).
    try:
        make_agent("regles+p20", 1, "projet")
        raise AssertionError("option acceptée pour un bot sans prise apprise")
    except ValueError:
        pass
