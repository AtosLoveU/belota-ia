"""Tests de l'interface web : la table de jeu (sans navigateur) et le serveur WebSocket."""

import pytest

pytest.importorskip("fastapi")

try:
    from fastapi.testclient import TestClient
except (ImportError, RuntimeError) as e:  # le client de test demande httpx ou httpx2 selon la version
    pytest.skip(f"client de test web indisponible ({e}) : python -m pip install httpx2", allow_module_level=True)

from belote_ia.web.server import create_app  # noqa: E402
from belote_ia.web.session import BOT, HUMAN, SeatConfig, TableSession  # noqa: E402


def bots_only():
    return [SeatConfig(kind=BOT, bot="aleatoire") for _ in range(4)]


def test_partie_complete_entre_bots():
    t = TableSession(bots_only(), target_score=501, seed=1)
    steps = 0
    while not t.match.is_over():
        if t.bot_to_play():
            t.play_bot_move()
        else:
            assert t.waiting_next
            t.next_deal()
        steps += 1
        assert steps < 100_000
    assert max(t.match.scores) >= 501
    assert len(t.results) == t.match.deals_played
    # Un spectateur d'une partie entre bots voit toutes les mains.
    assert t.state_for(None)["all_hands"] is not None


def test_humain_joue_a_son_tour_seulement():
    seats = [SeatConfig(kind=HUMAN, name="Moi")] + [SeatConfig(kind=BOT) for _ in range(3)]
    t = TableSession(seats, seed=5)
    for _ in range(2000):
        if t.match.is_over():
            break
        if t.bot_to_play():
            t.play_bot_move()
        elif t.human_to_play() == 0:
            legal = t.deal.legal_actions()
            with pytest.raises(ValueError):
                t.human_action(0, 99 if 99 not in legal else 98)
            t.human_action(0, legal[0])
        else:
            assert t.waiting_next
            if t.match.deals_played >= 3:
                break
            t.next_deal()
    state = t.state_for(0)
    assert state["you"] == 0
    assert state["all_hands"] is None  # un humain ne voit jamais les mains des autres
    # Un autre joueur ne peut pas jouer à la place de l'humain.
    with pytest.raises(ValueError):
        t.human_action(1, 0)


def test_configuration_invalide():
    with pytest.raises(ValueError):
        TableSession(bots_only()[:3])
    with pytest.raises(ValueError):
        TableSession([SeatConfig(kind=BOT, bot="inconnu")] + bots_only()[:3])


def test_serveur_websocket():
    app = create_app()
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        with client.websocket_connect("/ws") as ws:
            lobby = ws.receive_json()
            assert lobby["type"] == "lobby" and lobby["table"] is None
            seats = [{"kind": "humain", "name": "Moi"}] + [{"kind": "bot", "bot": "aleatoire"}] * 3
            ws.send_json({"type": "new_table", "seats": seats, "target_score": 501, "speed": "instantane"})
            # On joue la première action autorisée chaque fois que c'est à nous.
            played = 0
            for _ in range(3000):
                msg = ws.receive_json()
                if msg["type"] != "state":
                    continue
                assert msg["you"] == 0
                deal = msg["deal"]
                if msg["waiting_next"]:
                    break
                if deal["to_play"] == 0 and deal["legal_actions"]:
                    ws.send_json({"type": "action", "action": deal["legal_actions"][0]})
                    played += 1
            assert played > 0
            assert msg["waiting_next"] and msg["outcome"] is not None
            # Arrêter la partie : la table disparaît.
            ws.send_json({"type": "stop"})
            for _ in range(50):
                msg = ws.receive_json()
                if msg["type"] == "lobby" and msg["table"] is None:
                    break
            assert msg["type"] == "lobby" and msg["table"] is None


def test_laboratoire(tmp_path):
    import time

    from belote_ia.records import GameRecorder

    db = tmp_path / "labo.db"
    rec = GameRecorder(db)
    seats = [SeatConfig(kind=HUMAN, name="Loris"), SeatConfig(kind=BOT, bot="regles"),
             SeatConfig(kind=BOT, bot="moyen"), SeatConfig(kind=BOT, bot="regles")]
    t = TableSession(seats, target_score=300, seed=2, recorder=rec)
    while not t.match.is_over():
        if t.bot_to_play():
            t.play_bot_move()
        elif t.human_to_play() == 0:
            t.human_action(0, t.deal.legal_actions()[0])
        else:
            t.next_deal()
    rec.close()

    app = create_app(db)
    with TestClient(app) as client:
        s = client.get("/api/labo/summary").json()
        assert s["matches"] == 1 and s["deals"] == t.match.deals_played
        assert sum(o["count"] for o in s["outcomes"]) == s["deals"]
        players = client.get("/api/labo/players?humains=1").json()
        names = {p["name"] for p in players}
        assert "Loris" in names and "Bot Règles" in names
        deals = client.get("/api/labo/deals").json()
        assert len(deals) == s["deals"]
        played = next(d for d in deals if d["kind"] != "redistribution")
        review = client.get(f"/api/labo/deal/{played['id']}").json()
        assert len(review["tricks"]) == 8
        assert all(len(h) == 5 for h in review["first_hands"]) and len(review["announced"]) == 4
        for first, full in zip(review["first_hands"], review["starting_hands"], strict=True):
            assert set(first) <= set(full) and len(full) == 8
        assert len([x for x in review["steps"] if x["action"] < 32]) == 32
        assert client.get("/api/labo/deal/999999").status_code == 404
        assert client.get("/api/labo/roadmap").status_code == 200
        r = client.post("/api/conseil", json={"bot": "regles", "dealer": 3, "hand5": [0, 9, 18, 27, 31], "turned": 5})
        assert r.status_code == 200 and r.json()["to_play"] == 0 and r.json()["advice"] is not None
        assert client.post("/api/conseil", json={"hand5": [0, 1], "turned": 5}).status_code == 400
        assert all(r["items"] for r in client.get("/api/labo/roadmap").json())
        o = client.get("/api/labo/overview").json()
        assert "elo" in o and "timeline" in o and o["games"]["matches"] >= 1
        m = client.get("/api/labo/matches").json()
        assert m and sum(len(x["deals"]) for x in m) == len(client.get("/api/labo/deals?limit=500").json())
        # Duel en arrière-plan
        assert client.post("/api/labo/duels", json={"a": "regles", "b": "aleatoire", "n": 20}).status_code == 200
        for _ in range(100):
            d = client.get("/api/labo/duels").json()
            if d["running"] is None and d["history"]:
                break
            time.sleep(0.1)
        assert d["history"][0]["bot_a"] == "regles"
        assert client.post("/api/labo/duels", json={"a": "inconnu", "b": "regles", "n": 20}).status_code == 400


def test_laboratoire_sans_enregistrement():
    app = create_app(None)
    with TestClient(app) as client:
        assert client.get("/api/labo/summary").status_code == 404


def test_api_arene(tmp_path):
    import time

    app = create_app(tmp_path / "arene.db")
    with TestClient(app) as client:
        a = client.get("/api/labo/arena").json()
        assert a["elo"] == [] and a["running"] is None
        assert any(b["default"] for b in a["bots"])
        bots = ["regles", "bon", "aleatoire"]
        assert client.post("/api/labo/arena", json={"deals": 10, "bots": bots}).status_code == 200
        for _ in range(600):
            a = client.get("/api/labo/arena").json()
            if a["running"] is None and a["elo"]:
                break
            time.sleep(0.1)
        assert len(a["elo"]) == 3 and a["info"]["runs"] == 1
        # Tout est déjà joué : rien à relancer ; un bot en plus ne joue que ses duels.
        assert client.post("/api/labo/arena", json={"deals": 10, "bots": bots}).status_code == 400
        assert client.post("/api/labo/arena", json={"deals": 10, "bots": bots + ["moyen"]}).status_code == 200
        for _ in range(600):
            a = client.get("/api/labo/arena").json()
            if a["running"] is None:
                break
            time.sleep(0.1)
        assert len(a["elo"]) == 4
        # Pause d'un tournoi puis reprise : il ne reste rien en pause à la fin.
        assert client.post("/api/labo/arena", json={"deals": 200, "bots": ["regles", "bon"]}).status_code == 200
        client.post("/api/labo/arena/cancel", json={"pause": True})
        for _ in range(600):
            a = client.get("/api/labo/arena").json()
            if a["running"] is None:
                break
            time.sleep(0.1)
        if a["paused"]:  # (le tournoi a pu finir avant la pause)
            assert client.post("/api/labo/arena/resume").status_code == 200
            for _ in range(600):
                a = client.get("/api/labo/arena").json()
                if a["running"] is None:
                    break
                time.sleep(0.1)
        assert a["paused"] is None
        assert client.post("/api/labo/arena/clear").status_code == 200
        assert client.get("/api/labo/arena").json()["elo"] == []


def test_pilotage_des_entrainements(tmp_path, monkeypatch):
    """Lance depuis l'API les trois étapes (en tout petit) et vérifie leur suivi."""
    pytest.importorskip("torch")
    import time

    from belote_ia.agents import BOTS

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BELOTA_MODELS", raising=False)
    app = create_app(None)

    def wait(client):
        for _ in range(600):
            job = client.get("/api/labo/neural").json()["job"]
            if job and not job["running"]:
                if job["state"] != "done":
                    print("Journal de la tâche :\n" + job.get("log_tail", ""))
                return job
            time.sleep(0.2)
        raise AssertionError("tâche trop longue")

    with TestClient(app) as client:
        info = client.get("/api/labo/neural").json()
        assert info["job"] is None and info["datasets"] == []
        dg = {"deals": 10, "workers": 1, "worlds": 2, "dataset": "essai"}
        assert client.post("/api/labo/neural/estimate", json={"kind": "datagen", "params": dg}).json()["seconds"] > 0
        assert client.post("/api/labo/neural/start", json={"kind": "datagen", "params": {**dg, "dataset": "x y"}}).status_code == 400
        assert client.post("/api/labo/neural/start", json={"kind": "datagen", "params": dg}).status_code == 200
        job = wait(client)
        assert job["state"] == "done", job
        ds = client.get("/api/labo/neural").json()["datasets"]
        assert ds[0]["name"] == "essai" and ds[0]["decisions"] > 0

        tr = {"datasets": ["essai"], "epochs": 1, "batch": 64, "lr": 0.001, "hidden": 64, "device": "cpu", "name": "essai"}
        assert client.post("/api/labo/neural/start", json={"kind": "train", "params": tr}).status_code == 200
        job = wait(client)
        assert job["state"] == "done", job

        sp = {"start": "essai", "iterations": 2, "deals": 32, "human_partner": 0.5, "lr": 0.0003, "entropy": 0.01,
              "eval_every": 2, "eval_deals": 10, "name": "essai_rl"}
        assert client.post("/api/labo/neural/start", json={"kind": "selfplay", "params": sp}).status_code == 200
        job = wait(client)
        assert job["state"] == "done", job
        stems = {m["stem"] for m in client.get("/api/labo/neural").json()["models"]}
        assert {"essai", "essai_rl"} <= stems
        assert "net_essai_rl" in BOTS  # le nouveau réseau est devenu un bot
        assert (tmp_path / "models" / "jobs" / "timings.json").exists()

        # Suppression : un réseau (et son bot), une version, un jeu de données ; noms invalides refusés.
        info = client.get("/api/labo/neural").json()
        version = info["versions"][0]["stem"]
        assert client.post("/api/labo/neural/delete", json={"kind": "model", "name": "../essai"}).status_code == 400
        assert client.post("/api/labo/neural/delete", json={"kind": "model", "name": "essai_rl"}).status_code == 200
        assert "net_essai_rl" not in BOTS
        assert client.post("/api/labo/neural/delete", json={"kind": "model", "name": "essai_rl"}).status_code == 400
        assert client.post("/api/labo/neural/delete", json={"kind": "version", "name": version}).status_code == 200
        assert client.post("/api/labo/neural/delete", json={"kind": "dataset", "name": "essai"}).status_code == 200
        info = client.get("/api/labo/neural").json()
        assert info["datasets"] == [] and "essai_rl" not in {m["stem"] for m in info["models"]}
        assert version not in {m["stem"] for m in info["versions"]}
    from belote_ia.agents import refresh_bots

    monkeypatch.undo()
    refresh_bots()  # on remet le catalogue normal pour les autres tests


def test_conseiller_enregistre_les_donnes(tmp_path):
    """Une donne finie du Conseiller est enregistrée avec les conseils du bot, et se revoit."""
    from belote_ia import Deal
    from belote_ia._moteur import DECLARE_NO, DECLARE_YES, TAKE, TAKE_SUIT_BASE
    from belote_ia.agents import make_bot

    app = create_app(tmp_path / "conseil.db")
    with TestClient(app) as client:
        match_id = None
        for seed in (3, 8):
            d = Deal.from_seed(seed, 3)
            bots = [make_bot("regles", i) for i in range(4)]
            hand5, turned = sorted(d.observation(0)["hand"]), d.observation(0)["turned"]
            actions, rest, shown, advices = [], [], {}, {}
            while (p := d.current_player()) is not None:
                a = bots[p].choose(d.observation(p))
                if p != 0 and a in (DECLARE_YES, DECLARE_NO):
                    d.apply(a)
                    continue
                if p == 0:
                    st = {"bot": "regles", "dealer": 3, "hand5": hand5, "turned": turned, "rest": rest,
                          "actions": actions, "shown": shown}
                    adv = client.post("/api/conseil", json=st).json()["advice"]
                    if adv:
                        advices[len(actions)] = {"action": adv["action"], "values": adv["values"]}
                d.apply(a)
                actions.append((p, a))
                if a == TAKE or TAKE_SUIT_BASE <= a < TAKE_SUIT_BASE + 4:
                    rest = sorted(set(d.observation(0)["hand"]) - set(hand5) - ({turned} if p == 0 else set()))
                for s, _k, cards in d.observation(0)["revealed"]:
                    if s != 0:
                        shown[s] = sorted(set(shown.get(s, [])) | set(cards))
            st = {"bot": "regles", "dealer": 3, "hand5": hand5, "turned": turned, "rest": rest, "actions": actions,
                  "shown": shown}
            r = client.post("/api/conseil/enregistrer", json={"state": st, "advices": advices, "match_id": match_id,
                                                              "number": 1, "scores": [0, 0], "winner": None}).json()
            match_id = r["match_id"]
            # La donne est la même que la vraie (les mains, le résultat).
            review = client.get(f"/api/labo/deal/{r['deal_id']}").json()
            assert review["conseil"] and review["outcome"]["points"] == d.outcome()["points"]
            assert [sorted(h) for h in review["starting_hands"]] == [sorted(h) for h in d.starting_hands()]
            mine = [s for s in review["steps"] if s["seat"] == 0 and s.get("conseil")]
            assert mine and all(s["conseil"]["followed"] for s in mine)  # « Règles » a suivi son propre conseil
            assert all(s["advice"] is None for s in review["steps"])
        # Corriger une donne déjà enregistrée la remplace ; les deux donnes sont dans la même partie.
        again = client.post("/api/conseil/enregistrer", json={"state": st, "advices": advices, "match_id": match_id,
                                                              "deal_id": r["deal_id"], "number": 2}).json()
        matches = client.get("/api/labo/matches").json()
        assert len(matches) == 1 and matches[0]["source"] == "conseiller" and len(matches[0]["deals"]) == 2
        assert again["deal_id"] in [x["id"] for x in matches[0]["deals"]]
        # Les statistiques des joueurs ignorent le Conseiller.
        assert client.get("/api/labo/players").json() == []


def test_conseiller_enregistre_les_donnes_inachevees(tmp_path):
    """Une donne abandonnée en cours de route est enregistrée (« Inachevée ») et se revoit, avec
    seulement les cartes vues ; terminée ensuite, elle remplace la version inachevée."""
    from belote_ia import Deal
    from belote_ia._moteur import DECLARE_NO, DECLARE_YES, TAKE, TAKE_SUIT_BASE
    from belote_ia.agents import make_bot

    app = create_app(tmp_path / "conseil.db")
    with TestClient(app) as client:
        st0 = {"bot": "regles", "dealer": 3, "hand5": [], "turned": None, "rest": [], "actions": [], "shown": {}}
        d = Deal.from_seed(5, 3)
        st0["hand5"], st0["turned"] = sorted(d.observation(0)["hand"]), d.observation(0)["turned"]
        # Rien de renseigné : rien à enregistrer.
        assert client.post("/api/conseil/enregistrer", json={"state": st0, "number": 1}).status_code == 400
        bots = [make_bot("regles", i) for i in range(4)]
        actions, rest, played, deal_id, match_id = [], [], 0, None, None
        while (p := d.current_player()) is not None and played < 6:
            a = bots[p].choose(d.observation(p))
            if p != 0 and a in (DECLARE_YES, DECLARE_NO):
                d.apply(a)
                continue
            d.apply(a)
            actions.append((p, a))
            played += a < 32
            if a == TAKE or TAKE_SUIT_BASE <= a < TAKE_SUIT_BASE + 4:
                rest = sorted(set(d.observation(0)["hand"]) - set(st0["hand5"]) - ({st0["turned"]} if p == 0 else set()))
            st = {**st0, "rest": rest, "actions": actions}
            r = client.post("/api/conseil/enregistrer", json={"state": st, "match_id": match_id, "deal_id": deal_id,
                                                              "number": 1}).json()
            deal_id, match_id = r["deal_id"], r["match_id"]
        assert d.outcome() is None  # (6 cartes jouées : la donne n'est pas finie)
        matches = client.get("/api/labo/matches").json()
        assert len(matches) == 1 and [x["kind"] for x in matches[0]["deals"]] == ["inachevee"]
        assert matches[0]["winner"] is None
        review = client.get(f"/api/labo/deal/{deal_id}").json()
        assert review["outcome"]["kind"] == "inachevee" and review["outcome"]["tricks"] == 1
        assert review["conseil"]["unfinished"]
        # « Ce que le bot aurait fait à ma place » : une ligne par décision du bot conseillé.
        b = review["bilan"]
        assert b["decisions"] == len(b["rows"]) and b["followed"] + b["equal"] + b["differ"] == b["decisions"]
        assert matches[0]["bilan"]["decisions"] == b["decisions"]
        # Vérifier un choix avec les vraies cartes : rejoue la donne depuis ce coup, pour chaque choix.
        step = next(i for i, x in enumerate(review["steps"]) if x["seat"] == 0 and x["phase"] == "jeu")
        mine = review["steps"][step]["action"]
        # (donne inachevée : les cartes des autres ne sont pas connues, pas de vérification)
        v = client.post(f"/api/labo/deal/{deal_id}/verifier", json={"step": step, "options": [mine], "runs": 2})
        assert v.status_code == 400 and "inachevée" in v.json()["detail"]
        assert client.post(f"/api/labo/deal/{deal_id}/verifier", json={"step": 9999, "options": [0]}).status_code == 400
        # Les autres : seulement leurs cartes jouées (et la carte retournée pour le preneur).
        seen = {s: {c for s2, c in actions if s2 == s and c < 32} for s in range(4)}
        for s in (1, 2, 3):
            assert set(review["starting_hands"][s]) <= seen[s] | {st0["turned"]}
        assert sorted(review["starting_hands"][0]) == sorted(d.starting_hands()[0])
        # Le pli en cours est montré, sans gagnant.
        assert len(review["tricks"]) == 2 and review["tricks"][1]["winner"] is None
        assert len(review["tricks"][1]["cards"]) == 2
