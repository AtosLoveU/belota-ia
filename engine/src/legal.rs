//! Les coups autorisés pendant le jeu de la carte.
//!
//! Règles appliquées (avec les options de `Rules`) :
//! 1. On doit fournir la couleur demandée si on en a.
//!    Si la couleur demandée est l'atout, on doit monter (jouer plus fort) si possible.
//! 2. Si on ne peut pas fournir :
//!    - partenaire maître → on joue ce qu'on veut (sauf option contraire) ;
//!    - sinon on doit couper ; si quelqu'un a déjà coupé, on doit surcouper si possible,
//!      sinon « pisser » (mettre un atout plus petit) ;
//!    - sans atout, on joue ce qu'on veut.

use crate::cards::{CardSet, Suit};
use crate::rules::Rules;
use crate::trick::{best_trump_of, team_of, winner_of, Trick};

/// Les cartes que `seat` a le droit de jouer, avec la main `hand`, dans le pli `trick`.
pub fn legal_cards(hand: CardSet, trick: &Trick, trump: Suit, seat: u8, rules: &Rules) -> CardSet {
    legal_cards_in(hand, &trick.cards, trump, seat, rules)
}

/// Même chose, à partir de la liste des cartes déjà posées dans le pli (sans allocation).
pub fn legal_cards_in(
    hand: CardSet,
    trick: &[(u8, crate::cards::Card)],
    trump: Suit,
    seat: u8,
    rules: &Rules,
) -> CardSet {
    let led = match trick.first() {
        None => return hand, // on entame : tout est permis
        Some(&(_, c)) => c.suit(),
    };
    let best_trump = best_trump_of(trick, trump);

    // 1. Fournir la couleur demandée.
    let follow = hand.of_suit(led);
    if !follow.is_empty() {
        if led == trump && rules.must_overtrump {
            if let Some(best) = best_trump {
                let higher =
                    follow.filter(|c| c.rank().trump_strength() > best.rank().trump_strength());
                if !higher.is_empty() {
                    return higher;
                }
            }
        }
        return follow;
    }

    // 2. Impossible de fournir.
    let trumps = hand.of_suit(trump);
    if trumps.is_empty() {
        return hand;
    }
    let (winner_seat, _) = winner_of(trick, trump).expect("pli non vide");
    let partner_winning = team_of(winner_seat) == team_of(seat);
    if partner_winning && !rules.must_trump_when_partner_winning {
        // On peut se défausser. Si on choisit de couper alors qu'un atout est déjà
        // posé, on doit monter si on le peut (on ne « sous-coupe » que si on ne peut pas monter).
        if let (Some(best), true) = (best_trump, rules.must_overtrump) {
            let higher =
                trumps.filter(|c| c.rank().trump_strength() > best.rank().trump_strength());
            if !higher.is_empty() {
                return hand.minus(trumps).union(higher);
            }
        }
        return hand;
    }

    // On doit couper.
    match best_trump {
        None => trumps,
        Some(best) => {
            if !rules.must_overtrump {
                return trumps;
            }
            let higher =
                trumps.filter(|c| c.rank().trump_strength() > best.rank().trump_strength());
            if !higher.is_empty() {
                higher
            } else if rules.must_undertrump {
                trumps
            } else {
                hand
            }
        }
    }
}
