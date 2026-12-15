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
