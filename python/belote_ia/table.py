"""Faire jouer des agents autour d'une table : une donne, ou une partie complète."""

from __future__ import annotations

import random
from collections.abc import Sequence

from ._moteur import Deal, Match, Rules
from .agents import Agent


def play_deal(deal: Deal, agents: Sequence[Agent]) -> dict:
    """Joue une donne jusqu'au bout. agents[i] joue la place i. Renvoie le résultat."""
    if len(agents) != 4:
        raise ValueError("il faut 4 agents")
    while (seat := deal.current_player()) is not None:
        obs = deal.observation(seat)
        action = agents[seat].choose(obs)
        deal.apply(action)
    outcome = deal.outcome()
    for agent in agents:
        agent.on_deal_end(outcome)
    return outcome


def play_match(agents: Sequence[Agent], rules: Rules | None = None, seed: int | None = None) -> Match:
    """Joue une partie complète (501 points par défaut). La graine fixe tous les paquets."""
    rules = rules or Rules()
    rng = random.Random(seed)
    match = Match(rules)
    while not match.is_over():
        deal = Deal.from_seed(rng.getrandbits(64), match.dealer, rules)
        play_deal(deal, agents)
        match.record(deal)
        if match.deals_played > 10_000:
            raise RuntimeError("partie anormalement longue")
    return match
