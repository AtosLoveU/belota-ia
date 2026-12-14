"""Tests du bot à règles, des faux humains, des duels et de l'enregistrement des parties."""

from belote_ia import TAKE, Deal, parse_card, play_deal
from belote_ia.agents import BOTS, make_bot
from belote_ia.evaluation import duel
from belote_ia.heuristic import PROFILES, HeuristicAgent, bid_value
from belote_ia.knowledge import Knowledge
from belote_ia.records import GameRecorder, load_deal, replay
from belote_ia.web.session import BOT, SeatConfig, TableSession


def c(name):
    return parse_card(name)


def obs_avec_pli(trump, current, tricks=(), seat=0, hand=()):
    """Observation minimale pour tester les déductions."""
    return {
        "seat": seat, "trump": trump, "taker": 1, "hand": list(hand),
        "current_trick": {"leader": current[0][0] if current else 0, "cards": list(current), "winner": None},
        "tricks": [{"leader": t[0][0], "cards": list(t), "winner": None} for t in tricks],
        "revealed": [], "turned": None, "belote": None,
    }


def test_deductions_couleur_coupee_et_plus_d_atout():
    coeur = 1
    # Pli : place 1 entame A♠, place 2 (adversaire de 1... partenaire de 0) défausse 7♦ alors
    # que l'adversaire (place 1) est maître → la place 2 n'a plus de pique ni d'atout.
    pli = [(1, c("A♠")), (2, c("7♦")), (3, c("8♠"))]
    kn = Knowledge(obs_avec_pli(coeur, [], tricks=[pli + [(0, c("9♠"))]]))
    assert kn.voids[2][0]          # plus de pique
    assert kn.voids[2][coeur]      # plus d'atout
    assert not kn.voids[3][0]
    # Un joueur qui ne s'en souvient pas ne déduit rien de l'ancien pli.
    kn2 = Knowledge(obs_avec_pli(coeur, [], tricks=[pli + [(0, c("9♠"))]]), remember=False)
    assert not kn2.voids[2][0]


def test_carte_maitresse():
    kn = Knowledge(obs_avec_pli(1, [], tricks=[[(1, c("A♠")), (2, c("7♠")), (3, c("8♠")), (0, c("9♠"))]],
                                hand=[c("10♠"), c("D♠")]))
    assert kn.is_master(c("10♠"))   # l'As est tombé
    assert not kn.is_master(c("D♠"))  # le Roi est encore dehors


def test_valeur_de_prise():
    forte = {c("V♥"), c("9♥"), c("A♥"), c("A♠"), c("A♦"), c("7♣")}
    faible = {c("7♥"), c("8♠"), c("9♦"), c("10♣"), c("D♠"), c("8♣")}
    assert bid_value(forte, 1) > 60
    assert bid_value(faible, 1) < 20


def test_tous_les_bots_jouent_des_coups_legaux():
    from belote_ia.arena import SLOW_BOTS

    for key in BOTS:
        if key in SLOW_BOTS:
            continue  # bots PIMC : testés à part (test_pimc.py), beaucoup plus lents
        agents = [make_bot(key, i) for i in range(4)]
        # Les bots qui cherchent (hybrides) sont plus lents : quelques donnes suffisent.
        n = 3 if key.startswith("hybride") else 30
        for seed in range(n):
            play_deal(Deal.from_seed(seed, seed % 4), agents)  # lève une erreur si coup illégal


def test_profil_regles_deterministe():
    a, b = HeuristicAgent("regles", 1), HeuristicAgent("regles", 2)
    d = Deal.from_seed(5)
    assert a.choose(d.observation(1)) == b.choose(d.observation(1))


def test_le_bot_a_regles_bat_largement_le_hasard():
    r = duel("regles", "aleatoire", n_deals=150, seed=1)
    assert r.mean_diff - r.margin > 20


def test_profils_existent():
    for key in ("regles", "bon", "moyen", "debutant", "prudent", "audacieux", "distrait"):
        assert key in PROFILES and key in BOTS


def test_enregistrement_et_relecture(tmp_path):
    db = tmp_path / "parties.db"
    rec = GameRecorder(db)
    seats = [SeatConfig(kind=BOT, bot="regles") for _ in range(4)]
    t = TableSession(seats, target_score=200, seed=3, recorder=rec)
    while not t.match.is_over():
        if t.bot_to_play():
            t.play_bot_move()
        else:
            t.next_deal()
    n = rec.db.execute("SELECT COUNT(*) FROM deals").fetchone()[0]
    assert n == t.match.deals_played
    winner = rec.db.execute("SELECT winner FROM matches").fetchone()[0]
    assert winner == t.match.winner
    # Chaque donne rejouée donne exactement le même résultat.
    rows = rec.db.execute("SELECT id, outcome_json FROM deals").fetchall()
    import json
    for deal_id, outcome in rows:
        assert load_deal(db, deal_id).outcome() == json.loads(outcome)


def test_replay_direct():
    d = Deal.from_seed(9)
    agents = [make_bot("moyen", i) for i in range(4)]
    play_deal(d, agents)
    again = replay(d.deck, d.dealer, d.history())
    assert again.outcome() == d.outcome()


def test_prise_avec_un_tres_bon_jeu():
    # On cherche une donne où la place 0 a V + 9 de la couleur retournée : le bot doit prendre.
    for seed in range(2000):
        d = Deal.from_seed(seed, dealer=3)
        t = d.turned_card // 8
        hand = set(d.hand(0)) | {d.turned_card}
        if {t * 8 + 4, t * 8 + 2} <= hand and len([x for x in hand if x // 8 == t]) >= 3:
            assert HeuristicAgent("regles").choose(d.observation(0)) == TAKE
            return
    raise AssertionError("aucune donne trouvée")


def test_notes_du_bot_identiques_en_rust_et_en_python():
    """Le calcul des notes en Rust donne exactement les mêmes nombres que la version Python."""
    import random

    from belote_ia import Deal
    from belote_ia._moteur import heuristic_card_scores
    from belote_ia.heuristic import PROFILES, HeuristicAgent
    from belote_ia.knowledge import Knowledge

    rng = random.Random(42)
    checked = 0
    for d in range(150):
        agents = [HeuristicAgent(rng.choice(list(PROFILES)), rng.getrandbits(32)) for _ in range(4)]
        deal = Deal.from_seed(rng.getrandbits(64), d % 4)
        while (seat := deal.current_player()) is not None:
            obs = deal.observation(seat)
            legal = obs["legal_actions"]
            if obs["phase"] == "jeu" and len(legal) > 1 and max(legal) < 32:
                for remember in (True, False):
                    py = agents[seat]._score_cards(obs, Knowledge(obs, remember=remember), legal)
                    assert [py[a] for a in legal] == heuristic_card_scores(obs, remember)
                    checked += 1
            deal.apply(agents[seat].choose(obs))
    assert checked > 2000


def test_bot_de_table_avec_partenaire_humain(monkeypatch):
    """Avec un partenaire humain, la variante « partenaire humain » est utilisée si elle existe."""
    from belote_ia import agents

    monkeypatch.setitem(agents.BOTS, "hybride_apprise", ("Hybride (prise apprise)", lambda s: agents.make_bot("regles", s)))
    monkeypatch.setitem(agents.BOTS, "hybride_apprise_humain", ("variante", lambda s: agents.make_bot("bon", s)))
    a = agents.table_bot("hybride_apprise", 1, partner_is_human=True)
    b = agents.table_bot("hybride_apprise", 1, partner_is_human=False)
    assert a.name == "Hybride (prise apprise)" and type(a).__name__ == type(b).__name__
    assert agents.table_bot("regles", 1, partner_is_human=True) is not None


def test_bot_externe_belote_cli():
    """L'IA de belote-cli (si installée) joue des donnes complètes, toujours avec des coups permis."""
    import pytest

    from belote_ia import Deal, external
    from belote_ia.table import play_deal

    if not external.available():
        pytest.skip("belote-cli n'est pas installé")
    agents = [external.BeloteCliAgent(k, "medium" if k % 2 else "hard") for k in range(4)]
    for s in range(20):
        play_deal(Deal.from_seed(s, s % 4), agents)
    # Repli rare : quand son partenaire est maître, belote-cli permet de « sous-couper » ; nos
    # règles obligent à monter à l'atout, notre bot à règles joue alors à sa place.
    decisions = sum(a.decisions for a in agents)
    assert decisions > 0 and sum(a.fallbacks for a in agents) <= decisions // 100
