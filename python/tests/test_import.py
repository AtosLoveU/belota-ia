"""Import d'une partie jouée ailleurs (fichier texte) : rejouée, enregistrée, et relue."""

from belote_ia import Deal
from belote_ia._moteur import (
    DECLARE_NO,
    DECLARE_YES,
    PASS,
    TAKE,
    TAKE_SUIT_BASE,
    card_name,
)
from belote_ia.agents import make_bot
from belote_ia.import_partie import ImportError_, import_file, parse

PLACE = ["moi", "apres", "partenaire", "avant"]


def deal_text(seed: int, dealer: int) -> tuple[str, Deal]:
    """Joue une donne entre bots « Règles » et l'écrit comme la verrait la place 0."""
    d = Deal.from_seed(seed, dealer)
    bots = [make_bot("regles", i) for i in range(4)]
    hand5, turned = d.observation(0)["hand"], d.observation(0)["turned"]
    bids, plays, declared, before = [], [], None, None
    while (p := d.current_player()) is not None:
        o = d.observation(p)
        a = bots[p].choose(o)
        if o["phase"] != "jeu":
            bids.append("passe" if a == PASS else "prend" if a == TAKE else "prend " + "♠♥♦♣"[a - TAKE_SUIT_BASE])
            if a != PASS:
                before = set(d.observation(0)["hand"])
        elif a in (DECLARE_YES, DECLARE_NO):
            if p == 0:
                declared = a == DECLARE_YES
        else:
            plays.append(a)
        d.apply(a)
    lines = ["donne", f"premier: {PLACE[(dealer + 1) % 4]}", "main: " + " ".join(card_name(c) for c in hand5),
             f"retournee: {card_name(turned)}", "encheres: " + " ".join(bids)]
    if d.outcome()["kind"] != "redistribution":
        start = d.starting_hands()[0]
        mine = [c for c in start if c not in hand5 and not (d.taker == 0 and c == turned)]
        lines.append("recu: " + " ".join(card_name(c) for c in mine))
        if declared is not None:
            lines.append("annonce: " + ("oui" if declared else "non"))
        for s, _k, cards in d.observation(0)["revealed"]:
            if s != 0:
                lines.append(f"montre {PLACE[s]}: " + " ".join(card_name(c) for c in cards))
        lines += ["pli: " + " ".join(card_name(c) for c in plays[i:i + 4]) for i in range(0, 32, 4)]
    return "\n".join(lines), d


def test_import_d_une_partie(tmp_path):
    texts, deals = zip(*(deal_text(s, s % 4) for s in (2, 5, 9)), strict=True)
    f = tmp_path / "partie.txt"
    f.write_text("# essai\nbot: regles\n\n" + "\n\n".join(texts), encoding="utf-8")
    assert len(parse(f.read_text(encoding="utf-8"))[1]) == 3
    r = import_file(f, tmp_path / "db.sqlite", log=lambda m: None)
    assert len(r["deal_ids"]) == 3

    from belote_ia.stats import deal_review, recent_matches

    db = tmp_path / "db.sqlite"
    m = recent_matches(db)[0]
    assert m["source"] == "enregistrement" and len(m["deals"]) == 3
    for deal_id, d in zip(r["deal_ids"], deals, strict=True):
        rev = deal_review(db, deal_id)
        assert rev["outcome"]["points"] == d.outcome()["points"]
        assert rev["conseil"]["mode"] == "enregistrement"


def test_import_coup_impossible(tmp_path):
    text, _d = deal_text(2, 1)
    lines = text.splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith("pli:"))
    first, second = lines[i].split()[1:], lines[i + 1].split()[1:]
    lines[i + 1] = "pli: " + " ".join([first[0]] + second[1:])  # une carte jouée deux fois
    f = tmp_path / "faux.txt"
    f.write_text("\n".join(lines), encoding="utf-8")
    try:
        import_file(f, tmp_path / "db.sqlite", log=lambda m: None)
    except ImportError_ as e:
        assert "donne 1" in str(e)
    else:
        raise AssertionError("le coup impossible n'a pas été signalé")


def test_import_plis_par_place(tmp_path):
    """Plis écrits « place=carte » (comme on les lit sur l'écran « dernier pli ») : même résultat."""
    text, d = deal_text(9, 2)
    tricks = d.observation(0)["tricks"]
    lines = [line for line in text.splitlines() if not line.startswith("pli:")]
    for t in tricks:
        lines.append("pli: " + " ".join(f"{PLACE[s]}={card_name(c)}" for s, c in sorted(t["cards"], key=lambda x: -x[0])))
    f = tmp_path / "places.txt"
    f.write_text("\n".join(lines), encoding="utf-8")
    r = import_file(f, tmp_path / "db.sqlite", log=lambda m: None)
    from belote_ia.stats import deal_review

    assert deal_review(tmp_path / "db.sqlite", r["deal_ids"][0])["outcome"]["points"] == d.outcome()["points"]


def test_verifier_avec_les_vraies_cartes(tmp_path):
    """Revoir les parties : un choix est rejoué avec les vraies cartes, pour chaque option."""
    from belote_ia import Deal, Rules
    from belote_ia.agents import make_bot
    from belote_ia.records import GameRecorder
    from belote_ia.stats import deal_review
    from belote_ia.verification import verify_choice

    rec = GameRecorder(tmp_path / "db.sqlite")
    match = rec.start_match("arene", [{"name": f"P{i}", "kind": "bot", "bot": "regles"} for i in range(4)], Rules())
    for seed in range(20):
        d = Deal.from_seed(seed, 0)
        bots = [make_bot("regles", i) for i in range(4)]
        while (p := d.current_player()) is not None:
            d.apply(bots[p].choose(d.observation(p)))
        if d.outcome()["kind"] != "redistribution":
            break
    deal_id = rec.record_deal(match, 1, d)
    steps = deal_review(tmp_path / "db.sqlite", deal_id)["steps"]
    step = next(i for i, s in enumerate(steps) if s["phase"] == "jeu" and s["seat"] == 0)
    obs = Deal.from_seed(seed, 0)
    for s in steps[:step]:
        obs.apply(s["action"])
    options = obs.observation(0)["legal_actions"][:2]
    v = verify_choice(tmp_path / "db.sqlite", deal_id, step, options, runs=3)
    assert [o["action"] for o in v["options"]] == options and v["bot"] in ("hybride_apprise", "regles")
    for o in v["options"]:
        assert o["min"] <= o["mean"] <= o["max"]


def test_regles_belote_com(tmp_path):
    """« regles: belote.com » : les annonces ne comptent pas pour le contrat ; règles gardées."""
    import json
    import sqlite3

    from belote_ia.import_partie import parse_rules

    assert parse_rules("bot: regles\nregles: belote.com  # commentaire\n") == {
        "declarations_count_for_contract": False, "tie_nobody_scores": True}
    assert parse_rules("bot: regles\n") == {}
    text, d = deal_text(5, 1)
    f = tmp_path / "p.txt"
    f.write_text("bot: regles\nregles: belote.com\n\n" + text, encoding="utf-8")
    r = import_file(f, tmp_path / "db.sqlite", log=lambda m: None)
    db = sqlite3.connect(tmp_path / "db.sqlite")
    rules = json.loads(db.execute("SELECT rules_json FROM matches WHERE id = ?", (r["match_id"],)).fetchone()[0])
    assert rules["declarations_count_for_contract"] is False
    f.write_text("bot: regles\nregles: inconnues\n\n" + text, encoding="utf-8")
    try:
        import_file(f, tmp_path / "db2.sqlite", log=lambda m: None)
        raise AssertionError("règles inconnues acceptées")
    except ImportError_:
        pass


DONNE_ANNONCE = """donne
premier: avant
main: 10♣ 7♠ 7♣ 8♣ R♥
retournee: A♣
encheres: prend
recu: D♠ A♦ 10♠
annonces vues: {vu}
possible avant: V♣ D♣ R♣ A♣
pli: moi=8♣ apres=A♥ partenaire=7♦ avant=V♣
pli: moi=7♣ apres=V♠ partenaire=8♥ avant=9♣
pli: moi=10♣ apres=7♥ partenaire=9♦ avant=A♣
pli: moi=R♥ apres=10♥ partenaire=D♥ avant=9♥
pli: moi=7♠ apres=V♥ partenaire=V♦ avant=8♠
pli: moi=D♠ apres=A♠ partenaire=9♠ avant=10♦
pli: moi=A♦ apres=D♦ partenaire=R♦ avant=D♣
pli: moi=10♠ apres=8♦ partenaire=R♠ avant=R♣
"""


def test_annonces_vues(tmp_path):
    """« annonces vues » (message de belote.com après le 1er pli) : l'import choisit qui a annoncé.
    Partie du 16/12, 5e donne : belote.com affiche « Ils marquent 50 pts », puis 322 points."""
    import sqlite3

    for vu, want in (("ils 50", (0, 322)), ("aucune", (0, 272))):
        f = tmp_path / f"{vu[:3]}.txt"
        f.write_text("bot: regles\nregles: belote.com\n\n" + DONNE_ANNONCE.format(vu=vu), encoding="utf-8")
        db = tmp_path / f"{vu[:3]}.sqlite"
        import_file(f, db, log=lambda m: None)
        assert sqlite3.connect(db).execute("SELECT points_a, points_b FROM deals").fetchone() == want
    # Message impossible avec ces cartes (personne de notre équipe n'a d'annonce) : signalé.
    msgs = []
    f = tmp_path / "vous.txt"
    f.write_text("bot: regles\nregles: belote.com\n\n" + DONNE_ANNONCE.format(vu="vous 20"), encoding="utf-8")
    import_file(f, tmp_path / "vous.sqlite", log=msgs.append)
    assert any("aucune façon" in m for m in msgs)
