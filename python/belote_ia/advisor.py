"""Le conseiller : un bot qui joue une vraie partie (autour d'une vraie table) à partir de ce
qu'on lui dit.

On renseigne au fur et à mesure ce que le bot voit : ses 5 premières cartes, la carte retournée,
les enchères des autres, ses cartes suivantes, les cartes jouées par les autres… Quand c'est à lui
de décider (prendre, annoncer, jouer une carte), il donne son choix.

Comment c'est fait : le moteur de règles a besoin d'une donne complète. On en fabrique une,
compatible avec tout ce qui est connu : les cartes du bot à leur place dans le paquet, la carte
retournée, et les cartes jouées (ou montrées en annonce) par chaque autre joueur dans sa main ;
les cartes inconnues sont réparties au hasard, en respectant les absences déduites du jeu (un
joueur qui n'a pas fourni n'a plus de cette couleur). On rejoue toutes les actions sur cette
donne : si une action devient impossible (une répartition au hasard malchanceuse), on en tire une
autre. Le bot ne voit de cette donne que sa propre observation, exactement comme en vrai : les
cartes inventées pour les autres ne lui sont jamais montrées.

La place 0 est toujours celle du bot ; les places suivent l'ordre du jeu (1 = le joueur qui joue
après lui, 2 = son partenaire, 3 = celui qui joue avant lui).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ._moteur import (
    DECLARE_NO,
    DECLARE_YES,
    PASS,
    TAKE,
    TAKE_SUIT_BASE,
    Deal,
    action_name,
    card_name,
)
from .agents import BOTS, for_humans, make_bot

SUIT_OF = lambda c: c // 8


class AdvisorError(ValueError):
    """Ce qui a été renseigné est impossible (ou incomplet)."""


@dataclass
class AdvisorState:
    bot: str = "hybride_apprise"
    dealer: int = 3                      # place du donneur (le premier à parler est dealer + 1)
    hand5: list[int] = field(default_factory=list)   # les 5 premières cartes du bot
    turned: int | None = None            # la carte retournée
    rest: list[int] = field(default_factory=list)    # cartes reçues après la prise (3, ou 2 si le bot prend)
    actions: list[tuple[int, int]] = field(default_factory=list)  # (place, action) dans l'ordre
    shown: dict[int, list[int]] = field(default_factory=dict)       # cartes montrées en annonce par les autres
    rules: dict = field(default_factory=dict)  # écarts aux règles du projet (ex. parties de belote.com)
    margin: float = 0.0  # prudence à la prise, en points (HybridAgent.bid_margin)

    @classmethod
    def from_json(cls, d: dict) -> AdvisorState:
        return cls(
            bot=str(d.get("bot") or "hybride_apprise"),
            dealer=int(d.get("dealer", 3)) % 4,
            hand5=[int(c) for c in d.get("hand5") or []],
            turned=None if d.get("turned") is None else int(d["turned"]),
            rest=[int(c) for c in d.get("rest") or []],
            actions=[(int(s), int(a)) for s, a in d.get("actions") or []],
            shown={int(k): [int(c) for c in v] for k, v in (d.get("shown") or {}).items()},
            rules=dict(d.get("rules") or {}),
            margin=float(d.get("margin") or 0.0),
        )


def _rules(state: AdvisorState):
    """Les règles de la donne : celles du projet, avec les écarts demandés (state.rules)."""
    from .variantes import make_rules

    return make_rules(state.rules)


def _layout(dealer: int, taker: int | None) -> tuple[list[list[int]], int, list[list[int]] | None]:
    """Places dans le paquet : 5 premières cartes de chaque joueur, carte retournée, et (si le
    preneur est connu) les cartes reçues ensuite. Trouvé en distribuant un paquet « numéroté »."""
    d = Deal.from_deck(list(range(32)), dealer)
    first = [sorted(d.observation(s)["hand"]) for s in range(4)]
    turned = d.observation(0)["turned"]
    if taker is None:
        return first, turned, None
    while d.current_player() != taker:
        d.apply(PASS)
    d.apply(TAKE)
    rest = [sorted(set(d.observation(s)["hand"]) - set(first[s])) for s in range(4)]
    return first, turned, rest


def _taker(actions: list[tuple[int, int]]) -> int | None:
    for s, a in actions:
        if a == TAKE or TAKE_SUIT_BASE <= a < TAKE_SUIT_BASE + 4:
            return s
    return None


def _trump(state: AdvisorState) -> int | None:
    for _s, a in state.actions:
        if a == TAKE:
            return SUIT_OF(state.turned)
        if TAKE_SUIT_BASE <= a < TAKE_SUIT_BASE + 4:
            return a - TAKE_SUIT_BASE
    return None


def _voids(state: AdvisorState) -> dict[int, set[int]]:
    """Couleurs que chaque joueur n'a plus : il n'a pas fourni la couleur demandée."""
    voids: dict[int, set[int]] = {s: set() for s in range(4)}
    trick: list[tuple[int, int]] = []
    for s, a in state.actions:
        if a >= 32:
            continue
        trick.append((s, a))
        led = SUIT_OF(trick[0][1])
        if SUIT_OF(a) != led:
            voids[s].add(led)
        if len(trick) == 4:
            trick = []
    return voids


def _known(state: AdvisorState) -> dict[int, set[int]]:
    """Cartes connues de chaque joueur (toutes, même déjà jouées)."""
    known = {s: set() for s in range(4)}
    known[0] = set(state.hand5) | set(state.rest)
    for s, a in state.actions:
        if a < 32:
            known[s].add(a)
    for s, cards in state.shown.items():
        known[s] |= set(cards)
    return known


def _check(state: AdvisorState) -> None:
    if len(set(state.hand5)) != 5:
        raise AdvisorError("il faut les 5 premières cartes du bot")
    if state.turned is None:
        raise AdvisorError("il faut la carte retournée")
    known = _known(state)
    seen: dict[int, int] = {}
    for s, cards in known.items():
        for c in cards:
            if c in seen and seen[c] != s:
                raise AdvisorError(f"la carte {card_name(c)} est donnée à deux joueurs")
            seen[c] = s
    # La carte retournée ne peut être dans une main qu'après la prise. Exception : les cartes
    # montrées en annonce par le futur preneur (connues dès le début dans un import).
    if state.turned in seen and _taker(state.actions) is None and seen[state.turned] == 0:
        raise AdvisorError(f"la carte retournée {card_name(state.turned)} est aussi dans une main")
    if state.bot not in BOTS:
        raise AdvisorError(f"bot inconnu : {state.bot}")


def _deck(state: AdvisorState, rng: random.Random) -> list[int] | None:
    taker = _taker(state.actions)
    first, turned_pos, rest = _layout(state.dealer, taker)
    deck: list[int | None] = [None] * 32
    deck[turned_pos] = state.turned
    slots = {s: list(first[s]) + (list(rest[s]) if rest else []) for s in range(4)}
    if rest:
        slots[taker] = [p for p in slots[taker] if p != turned_pos]
    # le bot : ses cartes à leur place exacte
    for p, c in zip(first[0], sorted(state.hand5), strict=True):
        deck[p] = c
    if rest and state.rest:
        mine = [p for p in rest[0] if p != turned_pos]
        if len(state.rest) != len(mine):
            raise AdvisorError(f"il faut {len(mine)} cartes reçues après la prise, pas {len(state.rest)}")
        for p, c in zip(mine, sorted(state.rest), strict=True):
            deck[p] = c
    used = {c for c in deck if c is not None}
    free = {s: [p for p in slots[s] if deck[p] is None] for s in range(1, 4)}
    known = _known(state)
    # les autres : leurs cartes connues dans leurs propres places
    for s in range(1, 4):
        cards = [c for c in known[s] if c not in used]
        if len(cards) > len(free[s]):
            raise AdvisorError(f"trop de cartes connues pour le joueur {s}")
        rng.shuffle(free[s])
        for c in cards:
            deck[free[s].pop()] = c
            used.add(c)
    # le reste au hasard, en respectant les couleurs manquantes
    voids = _voids(state)
    unknown = [c for c in range(32) if c not in used]
    rng.shuffle(unknown)
    holes = [p for p in range(32) if deck[p] is None]
    owner = {p: s for s in range(4) for p in slots[s]}
    rng.shuffle(holes)
    # d'abord les places des joueurs qui ont le plus de contraintes
    holes.sort(key=lambda p: -len(voids.get(owner.get(p, -1), ())))
    for p in holes:
        s = owner.get(p)
        bad = voids.get(s, set()) if s is not None else set()
        pick = next((c for c in unknown if SUIT_OF(c) not in bad), None)
        if pick is None:
            return None
        unknown.remove(pick)
        deck[p] = pick
    return deck  # type: ignore[return-value]


def _replay(state: AdvisorState, deck: list[int]) -> Deal | None:
    d = Deal.from_deck(deck, state.dealer, _rules(state))

    def settle_declarations() -> None:
        # Les autres joueurs : « annonce » seulement s'ils ont montré des cartes d'annonce.
        while (p := d.current_player()) is not None and p != 0 and DECLARE_YES in d.legal_actions():
            d.apply(DECLARE_YES if state.shown.get(p) else DECLARE_NO)

    try:
        for s, a in state.actions:
            settle_declarations()
            if d.current_player() != s:
                return None
            d.apply(a)
        settle_declarations()
    except (ValueError, RuntimeError):
        return None
    return d


def rebuild(state: AdvisorState, tries: int = 400, seed: int = 0) -> Deal:
    """Une donne complète compatible avec tout ce qui a été renseigné."""
    _check(state)
    rng = random.Random(seed)
    for _ in range(tries):
        deck = _deck(state, rng)
        if deck is None:
            continue
        d = _replay(state, deck)
        if d is not None:
            return d
    raise AdvisorError("ce qui a été renseigné est impossible (une carte jouée ne pouvait pas l'être ?) : "
                       "annulez la dernière action et vérifiez")


def advise(raw: dict) -> dict:
    """État de la donne vu par le bot, et son conseil si c'est à lui de décider."""
    state = AdvisorState.from_json(raw)
    d = rebuild(state)
    obs = d.observation(0)
    to_play = d.current_player()
    taker = obs["taker"]
    out: dict = {
        "phase": obs["phase"], "to_play": to_play, "taker": taker, "trump": obs["trump"],
        "bids": obs["bids"], "hand": sorted(obs["hand"]), "tricks": obs["tricks"],
        "current_trick": obs["current_trick"], "announced": obs["announced"], "revealed": obs["revealed"],
        "belote": obs["belote"], "need_rest": False, "advice": None, "legal": [], "outcome": None,
    }
    # Après la prise : il faut d'abord les cartes reçues par le bot.
    if taker is not None and not state.rest and to_play is not None:
        out["need_rest"] = True
        out["rest_count"] = 2 if taker == 0 else 3
        return out
    if to_play is None:
        out["outcome"] = d.outcome()
        return out
    legal = d.legal_actions()
    if to_play == 0:
        from .variantes import bot_for, variant_of, with_rules

        # (une vraie partie : 64 donnes imaginées ; règles de la donne, par exemple celles de belote.com,
        # et pour celles-ci le bot dont la prise a été apprise avec elles, s'il existe)
        rules = _rules(state)
        agent = with_rules(for_humans(make_bot(bot_for(state.bot, variant_of(rules)), 12345)), rules)
        if state.margin and hasattr(agent, "bid_margin"):
            agent.bid_margin = state.margin  # prudence à la prise choisie dans le Conseiller
        a = agent.choose(obs)
        values = getattr(agent, "last_values", None)
        out["advice"] = {"action": a, "name": action_name(a) if a >= 32 else card_name(a),
                         # Notes de chaque choix (écart de points espéré), du meilleur au moins bon.
                         "values": sorted(([int(k), round(float(v), 1)] for k, v in values.items()),
                                          key=lambda kv: -kv[1]) if values else None}
        out["legal"] = legal
    elif obs["phase"] != "jeu":
        out["legal"] = legal  # les enchères possibles sont les mêmes pour tout le monde
    return out


def bot_label(key: str) -> str:
    return BOTS[key][0] if key in BOTS else key


def deal_to_save(raw: dict) -> tuple[AdvisorState, Deal, list[list[int]] | None]:
    """La donne à enregistrer, terminée ou non (pour revoir aussi une donne abandonnée).

    Renvoie (état, donne, connues). Pour une donne inachevée, `connues` donne, pour chaque place,
    les cartes vraiment vues : celles du bot, et pour les autres leurs cartes jouées, montrées en
    annonce, et la carte retournée s'ils ont pris. Le reste de leurs mains est inventé (il faut
    une donne complète pour la rejouer) : la relecture ne le montre pas. `connues` vaut None
    pour une donne terminée (toutes les cartes ont été jouées)."""
    state = AdvisorState.from_json(raw)
    d = rebuild(state)
    if d.outcome() is not None:
        return state, d, None
    if not state.actions:
        raise AdvisorError("rien à enregistrer : aucune enchère ni carte jouée")
    known: list[set[int]] = [set(state.hand5) | set(state.rest), set(), set(), set()]
    for seat, a in state.actions:
        if a < 32:
            known[seat].add(a)
    for seat, cards in state.shown.items():
        known[seat] |= set(cards)
    if d.taker is not None and state.turned is not None:
        known[d.taker].add(state.turned)
    return state, d, [sorted(k) for k in known]


def finished_deal(raw: dict) -> tuple[AdvisorState, Deal]:
    """La donne terminée, à enregistrer : toutes les cartes ont été jouées, donc chaque main est
    connue ; seule la répartition des autres joueurs entre leurs 5 premières cartes et les
    suivantes est inconnue (elle est tirée au hasard, de façon compatible)."""
    state = AdvisorState.from_json(raw)
    d = rebuild(state)
    if d.outcome() is None:
        raise AdvisorError("la donne n'est pas terminée")
    return state, d

