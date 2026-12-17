"""Lecture de parties de belote.com : les déductions (preneur, enchères, annonces) et le modèle."""

import pytest

cv2 = pytest.importorskip("cv2")


def _deal(tricks, premier, main, turned_scores, trump):
    import collections

    gold = collections.Counter({s: 0 for s in "♠♥♦♣"})
    for t in tricks:
        for c in t.values():
            if c[-1] == trump:
                gold[c[-1]] += 1
    hand_frames = [[{c: (2.0 if c == x else 0.0) for c in main} for x in main]]
    return {"tricks": tricks, "gold": gold,
            "bid": {"premier": collections.Counter({premier: 3}), "turned": turned_scores, "hand": hand_frames}}


def test_texte_et_import(tmp_path):
    """Une donne « lue » (plis par place, votes des enchères) devient un fichier importable."""
    from belote_ia import Deal
    from belote_ia._moteur import card_name
    from belote_ia.agents import make_bot
    from belote_ia.import_partie import import_file
    from belote_ia.scan.texte import best_declaration, deal_to_text

    place = ["moi", "apres", "partenaire", "avant"]
    for seed in range(40):
        d = Deal.from_seed(seed, 3)  # premier : moi
        bots = [make_bot("regles", i) for i in range(4)]
        hand5, turned = d.observation(0)["hand"], d.observation(0)["turned"]
        while (p := d.current_player()) is not None:
            d.apply(bots[p].choose(d.observation(p)))
        if d.outcome()["kind"] != "redistribution":
            break
    tricks = [{place[s]: card_name(c) for s, c in t["cards"]} for t in d.observation(0)["tricks"]]
    trump = "♠♥♦♣"[d.trump]
    deal = _deal(tricks, "moi", [card_name(c) for c in hand5], [{card_name(turned): 2.0}], trump)
    text, notes = deal_to_text(deal, 1)
    assert not notes
    f = tmp_path / "lue.txt"
    # Les annonces des autres sont proposées en commentaire ; ici (bots à règles), elles ont été faites.
    f.write_text("bot: regles\n\n" + text.replace("# montre", "montre"), encoding="utf-8")
    r = import_file(f, tmp_path / "db.sqlite", log=lambda m: None)
    from belote_ia.stats import deal_review

    assert deal_review(tmp_path / "db.sqlite", r["deal_ids"][0])["outcome"]["points"] == d.outcome()["points"]
    # Dernier pli non vu : reconstitué (une des répartitions que le moteur accepte), avec une remarque.
    deal7 = _deal(tricks[:7], "moi", [card_name(c) for c in hand5], [{card_name(turned): 2.0}], trump)
    text7, notes7 = deal_to_text(deal7, 1)
    assert notes7 and "pli 8 non vu" in notes7[-1]
    assert text7.count("pli:") == 8
    last = {x.split("=")[1] for x in text7.splitlines()[-1].replace("pli: ", "").split()}
    assert last == set(tricks[7].values())  # les 4 cartes jamais vues
    with pytest.raises(ValueError, match="commencée"):
        deal_to_text(_deal(tricks[3:], "moi", [card_name(c) for c in hand5], [{card_name(turned): 2.0}], trump), 1)
    assert best_declaration(["7♠", "8♠", "9♠", "A♥"]) == ["7♠", "8♠", "9♠"]
    assert sorted(best_declaration(["9♠", "9♥", "9♦", "9♣", "V♣", "D♣", "R♣"])) == sorted(["9♠", "9♥", "9♦", "9♣"])


def test_modele_et_lecteur():
    """Le modèle fourni se charge, et le lecteur accepte des images sans planter."""
    import numpy as np
    from belote_ia.scan.modele import load
    from belote_ia.scan.video import find_game, read_frames

    m = load()
    assert len(m["box"]["rank"]) >= 100 and m["badge"].shape == (60, 60)
    blank = np.full((1080, 2340, 3), (150, 140, 40), np.uint8)
    assert read_frames([blank] * 10, m) == []
    assert find_game(np.zeros((500, 800, 3), np.uint8)) is None


def _played_deal():
    from belote_ia import Deal
    from belote_ia._moteur import card_name
    from belote_ia.agents import make_bot

    place = ["moi", "apres", "partenaire", "avant"]
    for seed in range(40):
        d = Deal.from_seed(seed, 3)  # premier : moi
        bots = [make_bot("regles", i) for i in range(4)]
        hand5, turned = d.observation(0)["hand"], d.observation(0)["turned"]
        while (p := d.current_player()) is not None:
            d.apply(bots[p].choose(d.observation(p)))
        if d.outcome()["kind"] != "redistribution":
            break
    tricks = [{place[s]: card_name(c) for s, c in t["cards"]} for t in d.observation(0)["tricks"]]
    mine = [card_name(c) for c in d.starting_hands()[0]]
    return d, tricks, [card_name(c) for c in hand5], card_name(turned), place[d.taker], "♠♥♦♣"[d.trump], mine


def test_pastille_et_donne_incomplete(tmp_path):
    """Preneur et atout pris sur la pastille d'atout ; une donne lue en partie (moins de 8 plis)
    est écrite avec « arretee: oui » et importée comme inachevée."""
    import collections

    from belote_ia.import_partie import import_file
    from belote_ia.scan.texte import deal_to_text
    from belote_ia.stats import deal_review

    _d, tricks, main, turned, taker, trump, mine = _played_deal()
    # Carte retournée mal lue (une carte d'un autre joueur) : la pastille corrige le preneur.
    other = next(c for t in tricks for p, c in t.items() if p != taker and c not in main)
    deal = _deal(tricks, "moi", main, [{other: 2.0}], trump)
    deal["chip"] = collections.Counter({(taker, trump): 9})
    text, _notes = deal_to_text(deal, 1)
    assert f"preneur : {taker}" in text and f"retournee: {turned}" in text

    # Trois plis lus seulement ; mes 8 cartes lues dans ma main après la prise.
    part = _deal(tricks[:3], "moi", main, [{turned: 2.0}], trump)
    part["chip"] = collections.Counter({(taker, trump): 9})
    part["bid"]["full"] = [[{c: (2.0 if c == x else 0.0) for c in mine} for x in mine]] * 3
    text3, notes3 = deal_to_text(part, 1)
    assert "arretee: oui" in text3 and text3.count("pli:") == 3
    assert any("inachevée" in n for n in notes3)
    f = tmp_path / "lue.txt"
    f.write_text("bot: regles\n\n" + text3, encoding="utf-8")
    r = import_file(f, tmp_path / "db.sqlite", log=lambda m: None)
    rev = deal_review(tmp_path / "db.sqlite", r["deal_ids"][0])
    assert rev["outcome"]["kind"] == "inachevee"
    # Sans les 8 cartes ni la pastille : donne ignorée, comme avant.
    with pytest.raises(ValueError):
        deal_to_text(_deal(tricks[:3], "moi", main, [{turned: 2.0}], trump), 1)


def test_lecture_pastille():
    """La pastille d'atout est reconnue à sa place (image de synthèse : une pastille du modèle)."""
    import numpy as np
    from belote_ia.scan.lecteur import CHIPS, read_chip
    from belote_ia.scan.modele import load

    m = load()
    suit, img = m["chip"][0]
    fr = np.full((1080, 2340, 3), (150, 140, 40), np.uint8)
    x, y = CHIPS["avant"]
    h, w = img.shape[:2]
    fr[y - h // 2 + 3:y - h // 2 + 3 + h, x - w // 2 - 5:x - w // 2 - 5 + w] = img  # un peu décalée
    assert read_chip(fr, m) == ("avant", suit)
    assert read_chip(np.full((1080, 2340, 3), (150, 140, 40), np.uint8), m) is None


def test_fenetre_seule_hors_windows():
    """La capture d'une seule fenêtre n'existe que sous Windows : ailleurs, message clair."""
    import sys

    from belote_ia.scan.fenetre import window_grabber

    if sys.platform == "win32":
        pytest.skip("sous Windows, la capture est possible")
    with pytest.raises(RuntimeError, match="Windows"):
        window_grabber()


def test_recalage_sur_la_table():
    """Une image décalée de quelques pixels (jeu mal cadré) est recalée sur la table de référence."""
    import numpy as np
    from belote_ia.scan.lecteur import table_warp
    from belote_ia.scan.modele import load

    m = load()
    ref, _mask = m["align"]
    big = cv2.resize(ref, (2340, 1080), interpolation=cv2.INTER_LINEAR)
    fr = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    shifted = cv2.warpAffine(fr, np.float32([[1, 0, 16], [0, 1, -8]]), (2340, 1080))
    w = table_warp(shifted, m)
    assert w is not None and abs(w[0, 2] - 16) < 3 and abs(w[1, 2] + 8) < 3
    assert table_warp(np.zeros((1080, 2340, 3), np.uint8), m) is None  # pas de table : pas de recalage


def test_message_des_annonces():
    """Le message « Ils marquent… » est reconnu au centre de la table (image de synthèse)."""
    import numpy as np
    from belote_ia.scan.lecteur import MSG_ZONE, read_message
    from belote_ia.scan.modele import load

    m = load()
    fr = np.full((1080, 2340, 3), (200, 210, 120), np.uint8)
    assert read_message(fr, m) is None
    t = m["msg"]["ils"]
    x0, y0 = MSG_ZONE[0] + 180, MSG_ZONE[1] + 150
    zone = fr[y0:y0 + t.shape[0], x0:x0 + t.shape[1]]
    zone[t > 0] = (60, 70, 75)  # texte gris foncé
    assert read_message(fr, m) == ("ils", None)
