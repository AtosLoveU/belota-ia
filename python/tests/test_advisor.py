"""Le conseiller : à partir de ce que voit le bot seulement, il reconstruit la même situation."""

import pytest
from belote_ia._moteur import DECLARE_NO, DECLARE_YES, TAKE, TAKE_SUIT_BASE

from belote_ia import Deal
from belote_ia.advisor import AdvisorError, advise
from belote_ia.agents import make_bot


def test_le_bot_voit_la_meme_chose_qu_en_vrai():
    checks = 0
    for seed in range(30):
        dealer = seed % 4
        d = Deal.from_seed(seed, dealer)
        bots = [make_bot("regles", i) for i in range(4)]
        hand5, turned = sorted(d.observation(0)["hand"]), d.observation(0)["turned"]
        actions, rest, shown = [], [], {}
        while (p := d.current_player()) is not None:
            a = bots[p].choose(d.observation(p))
            other_decl = p != 0 and a in (DECLARE_YES, DECLARE_NO)  # choix des autres : pas renseigné
            if not other_decl:
                state = {"bot": "regles", "dealer": dealer, "hand5": hand5, "turned": turned, "rest": rest,
                         "actions": actions, "shown": shown}
                r = advise(state)
                assert r["to_play"] == p or r["need_rest"]
                if p == 0 and not r["need_rest"]:
                    real = d.observation(0)
                    assert r["hand"] == sorted(real["hand"])
                    assert sorted(r["legal"]) == sorted(real["legal_actions"])
                    checks += 1
            d.apply(a)
            if not other_decl:
                actions.append((p, a))
            if a == TAKE or TAKE_SUIT_BASE <= a < TAKE_SUIT_BASE + 4:
                rest = sorted(set(d.observation(0)["hand"]) - set(hand5) - ({turned} if p == 0 else set()))
            for s, _k, cards in d.observation(0)["revealed"]:
                if s != 0:
                    shown[s] = sorted(set(shown.get(s, [])) | set(cards))
        r = advise({"bot": "regles", "dealer": dealer, "hand5": hand5, "turned": turned, "rest": rest,
                    "actions": actions, "shown": shown})
        assert r["outcome"] is not None
    assert checks > 50


def test_saisie_impossible():
    with pytest.raises(AdvisorError):
        advise({"hand5": [0, 1, 2, 3, 4], "turned": 4})  # la carte retournée est dans la main
    with pytest.raises(AdvisorError):
        advise({"hand5": [0, 1, 2], "turned": 9})
