"""Variantes de règles (Laboratoire, import des parties jouées ailleurs, entraînement).

Le moteur suit les règles du projet. Sur belote.com, une différence a été vue dans les scores
affichés (partie du 15/12, GUIDE 6.19) : les annonces ne comptent pas pour savoir si le contrat est
rempli. Et quand les deux équipes ont des annonces égales, aucune ne marque (message « Égalité :
aucune équipe ne remporte les annonces », partie du 16/12). Chaque variante est un petit écart aux
règles du projet, nommé :

    projet      : les règles du projet (par défaut) ;
    belote.com  : annonces hors contrat ; à égalité d'annonces, personne ne marque.

Le bot doit connaître les règles de la donne : sa recherche (les donnes imaginées jouées jusqu'au
bout) compte les points avec elles, et son réseau de prise peut avoir été appris avec elles
(`neural.bidnet --regles belote.com`, réseau models/prise/prise_belotecom.bin).
"""

from __future__ import annotations

from ._moteur import Rules

#: Le premier écart de chaque variante suffit à la reconnaître (parties enregistrées avant
#: l'ajout des écarts suivants).
RULESETS: dict[str, dict] = {"projet": {},
                             "belote.com": {"declarations_count_for_contract": False, "tie_nobody_scores": True}}


def make_rules(variant: str | dict | None) -> Rules | None:
    """Les règles d'une variante (nom ou écarts) ; None pour celles du projet."""
    changes = RULESETS.get(variant, {}) if isinstance(variant, str) else dict(variant or {})
    if not changes:
        return None
    from .records import RULE_FIELDS, rules_from_dict

    base = Rules()
    return rules_from_dict({**{k: getattr(base, k) for k in RULE_FIELDS if hasattr(base, k)}, **changes})


def variant_of(rules) -> str:
    """Nom de la variante de règles (objet Rules ou dictionnaire des règles enregistrées)."""
    if rules is None:
        return "projet"
    get = rules.get if isinstance(rules, dict) else (lambda k, d=None: getattr(rules, k, d))
    for name, changes in RULESETS.items():
        key, value = next(iter(changes.items()), (None, None))
        if key is not None and get(key) == value:
            return name
    return "projet"


def with_rules(agent, rules):
    """Donne au bot les règles de la donne (le bot hybride s'en sert dans sa recherche)."""
    if rules is not None and hasattr(agent, "rules"):
        agent.rules = rules
    return agent


def bot_for(bot: str, variant: str) -> str:
    """Le bot à utiliser pour une variante : pour belote.com, sa version dont la prise a été
    apprise avec ces règles, si elle existe (« hybride_apprise » → « hybride_apprise_belotecom »)."""
    from .agents import BOTS

    if variant == "belote.com" and bot == "hybride_apprise" and "hybride_apprise_belotecom" in BOTS:
        return "hybride_apprise_belotecom"
    return bot
