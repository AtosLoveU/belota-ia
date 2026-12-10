"""Tests du bot PIMC (côté Python)."""

from belote_ia import TAKE, Deal, play_deal, pimc_scores_available
from belote_ia.agents import BOTS, make_bot
from belote_ia.pimc import PimcAgent


def deal_en_jeu(seed):
    d = Deal.from_seed(seed, dealer=3)
    d.apply(TAKE)
    return d


def test_une_note_par_carte_jouable():
    for seed in range(5):
        d = deal_en_jeu(seed)
        seat = d.current_player()
        obs = d.observation(seat)
        if any(a >= 32 for a in obs["legal_actions"]):
            continue
        scores = PimcAgent(seed, worlds=4, threads=1).score_cards(obs)
        assert sorted(c for c, _ in scores) == sorted(obs["legal_actions"])


def test_donne_complete_avec_pimc():
    agents = [PimcAgent(i, worlds=3, threads=1) for i in range(2)] + [make_bot("regles", 9), make_bot("moyen", 8)]
    agents = [agents[0], agents[2], agents[1], agents[3]]
    for seed in range(2):
        play_deal(Deal.from_seed(seed, seed), agents)


def test_pimc_dans_le_catalogue():
    assert "pimc" in BOTS
    assert pimc_scores_available()
