"""Tests du pont Python ↔ Rust. Lancer avec : pytest"""

import pytest

from belote_ia import (
    DECLARE_NO,
    DECLARE_YES,
    NUM_ACTIONS,
    PASS,
    TAKE,
    TAKE_SUIT_BASE,
    Deal,
    Match,
    RandomAgent,
    Rules,
    action_name,
    card_name,
    card_points,
    parse_card,
    play_deal,
    play_match,
)


def test_cartes():
    assert card_name(parse_card("V♥")) == "V♥"
    assert card_name(parse_card("10T")) == "10♣"
    assert sum(card_points(c, 0) for c in range(32)) == 152
    with pytest.raises(ValueError):
        parse_card("Z♥")


def test_actions():
    assert NUM_ACTIONS == 40
    assert (PASS, TAKE, TAKE_SUIT_BASE, DECLARE_YES, DECLARE_NO) == (32, 33, 34, 38, 39)
    assert action_name(TAKE) == "prend"
    assert action_name(parse_card("A♠")) == "joue A♠"


def test_regles_par_defaut_et_modifiables():
    r = Rules()
    assert r.target_score == 501
    assert Rules(target_score=1000).target_score == 1000
    r.target_score = 701
    assert r.target_score == 701
    with pytest.raises(ValueError):
        Rules(option_inconnue=True)


def test_deroulement_prise():
    d = Deal.from_seed(42, dealer=3)
    assert d.phase == "prise1"
    assert d.current_player() == 0
    assert d.legal_actions() == [TAKE, PASS]
    with pytest.raises(ValueError):
        d.apply(parse_card("A♠"))  # on ne joue pas de carte pendant la prise
    d.apply(TAKE)
    assert d.phase == "jeu"
    assert d.taker == 0
    assert all(len(d.hand(s)) == 8 for s in range(4))
    assert d.turned_card in d.hand(0)


def test_observation_ne_montre_que_sa_main():
    d = Deal.from_seed(7)
    d.apply(TAKE)
    obs = d.observation(2)
    assert obs["hand"] == d.hand(2)
    assert obs["trump"] == d.trump
    assert "hands" not in obs
    assert obs["legal_actions"] == []  # ce n'est pas son tour


def test_copie_independante():
    d = Deal.from_seed(1)
    c = d.copy()
    c.apply(TAKE)
    assert d.phase == "prise1" and c.phase == "jeu"


def test_from_hands():
    hands = [list(range(i * 8, i * 8 + 8)) for i in range(4)]  # chaque joueur a une couleur entière
    d = Deal.from_hands(hands, dealer=3, taker=0, trump=0)
    assert d.phase == "jeu"
    obs = d.observation(0)
    # 8 piques : cent + tierce
    assert sum(p for _, p, _ in obs["my_declarations"]) == 120
    with pytest.raises(ValueError):
        Deal.from_hands([[0]] * 4, 0, 0, 0)


def test_donne_complete_aleatoire():
    agents = [RandomAgent(i) for i in range(4)]
    for seed in range(200):
        d = Deal.from_seed(seed, seed % 4)
        o = play_deal(d, agents)
        assert d.is_finished()
        if o["kind"] != "redistribution":
            assert sum(o["card_points"]) == 162
            assert len(d.history()) >= 32


def test_partie_complete():
    agents = [RandomAgent(i) for i in range(4)]
    m = play_match(agents, seed=3)
    assert m.is_over()
    w = m.winner
    assert m.scores[w] >= 501 > 0
    assert m.scores[w] > m.scores[1 - w]
    # Même graine, même partie.
    m2 = play_match([RandomAgent(i) for i in range(4)], seed=3)
    assert m2.scores == m.scores


def test_match_refuse_une_donne_non_terminee():
    m = Match()
    with pytest.raises(ValueError):
        m.record(Deal.from_seed(0))
