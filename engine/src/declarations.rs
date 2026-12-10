//! Les annonces : tierce, cinquante, cent et carrés.
//!
//! - Suites (même couleur, hauteurs consécutives dans l'ordre 7 8 9 10 V D R A) :
//!   3 cartes = tierce (20), 4 = cinquante (50), 5 = cent (100).
//!   Une suite plus longue se découpe (ex. 8 cartes = cent + tierce).
//! - Carrés : V 200, 9 150, A/10/R/D 100. Les carrés de 8 et de 7 ne comptent pas.
//! - Une carte ne peut servir qu'à une seule annonce (la belote-rebelote est à part,
//!   voir `deal.rs`).
//!
//! Comparaison : un carré bat toute suite ; entre carrés V > 9 > A > 10 > R > D ;
//! entre suites, la plus longue, puis la plus haute, puis celle à l'atout.

use crate::cards::{Card, CardSet, Rank, Suit};
use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeclarationKind {
    Tierce,
    Cinquante,
    Cent,
    Carre(Rank),
}

impl DeclarationKind {
    pub fn points(self) -> u32 {
        match self {
            DeclarationKind::Tierce => 20,
            DeclarationKind::Cinquante => 50,
            DeclarationKind::Cent => 100,
            DeclarationKind::Carre(Rank::Jack) => 200,
            DeclarationKind::Carre(Rank::Nine) => 150,
            DeclarationKind::Carre(_) => 100,
        }
    }
}

impl fmt::Display for DeclarationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeclarationKind::Tierce => write!(f, "tierce"),
            DeclarationKind::Cinquante => write!(f, "cinquante"),
            DeclarationKind::Cent => write!(f, "cent"),
            DeclarationKind::Carre(r) => write!(f, "carré de {}", r.label()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declaration {
    pub kind: DeclarationKind,
    /// Les cartes qui forment l'annonce.
    pub cards: CardSet,
    /// Pour une suite : la plus haute carte. Pour un carré : la hauteur du carré.
    pub top: Rank,
    /// Pour une suite : sa couleur. Pour un carré : aucune.
    pub suit: Option<Suit>,
}

impl Declaration {
    pub fn points(&self) -> u32 {
        self.kind.points()
    }

    pub fn is_square(&self) -> bool {
        matches!(self.kind, DeclarationKind::Carre(_))
    }

    /// Clé de comparaison : plus la clé est grande, plus l'annonce est forte.
    /// (catégorie, longueur ou rang du carré, hauteur, bonus atout)
    pub fn strength_key(&self, trump: Suit) -> (u8, u8, u8, u8) {
        match self.kind {
            DeclarationKind::Carre(r) => (2, square_order(r), 0, 0),
            _ => {
                let len = self.cards.len() as u8;
                let is_trump = (self.suit == Some(trump)) as u8;
                (1, len, self.top.index(), is_trump)
            }
        }
    }
}

impl fmt::Display for Declaration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.kind, self.cards)
    }
}

/// Ordre des carrés : V > 9 > A > 10 > R > D (les carrés de 8 et 7 ne comptent pas).
fn square_order(r: Rank) -> u8 {
    match r {
        Rank::Jack => 6,
        Rank::Nine => 5,
        Rank::Ace => 4,
        Rank::Ten => 3,
        Rank::King => 2,
        Rank::Queen => 1,
        _ => 0,
    }
}

/// Compare deux annonces. `Equal` = égalité parfaite (même suite dans deux couleurs
/// différentes, aucune à l'atout).
pub fn compare(a: &Declaration, b: &Declaration, trump: Suit) -> Ordering {
    a.strength_key(trump).cmp(&b.strength_key(trump))
}

/// La plus forte annonce d'une liste.
pub fn strongest(decls: &[Declaration], trump: Suit) -> Option<&Declaration> {
    decls.iter().max_by(|a, b| compare(a, b, trump))
}

/// Toutes les annonces possibles dans une main (elles peuvent se chevaucher).
pub fn candidates(hand: CardSet) -> Vec<Declaration> {
    let mut out = Vec::new();
    // Carrés
    for r in [
        Rank::Jack,
        Rank::Nine,
        Rank::Ace,
        Rank::Ten,
        Rank::King,
        Rank::Queen,
    ] {
        let cards = CardSet::from_cards(Suit::ALL.iter().map(|&s| Card::new(r, s)));
        if hand.intersection(cards) == cards {
            out.push(Declaration {
                kind: DeclarationKind::Carre(r),
                cards,
                top: r,
                suit: None,
            });
        }
    }
    // Suites : toutes les sous-suites de longueur 3 à 5.
    for suit in Suit::ALL {
        for start in 0..8u8 {
            for len in 3..=5u8 {
                if start + len > 8 {
                    break;
                }
                let cards = CardSet::from_cards(
                    (start..start + len).map(|i| Card::new(Rank::from_index(i), suit)),
                );
                if hand.intersection(cards) != cards {
                    break; // si la suite de longueur len manque, les plus longues aussi
                }
                let kind = match len {
                    3 => DeclarationKind::Tierce,
                    4 => DeclarationKind::Cinquante,
                    _ => DeclarationKind::Cent,
                };
                out.push(Declaration {
                    kind,
                    cards,
                    top: Rank::from_index(start + len - 1),
                    suit: Some(suit),
                });
            }
        }
    }
    out
}

/// Le meilleur ensemble d'annonces sans carte en commun : celui qui rapporte le plus
/// de points (à égalité, celui dont la plus forte annonce est la plus forte).
/// C'est ce qu'un joueur annonce s'il décide d'annoncer.
pub fn best_declarations(hand: CardSet, trump: Suit) -> Vec<Declaration> {
    let cands = candidates(hand);
    if cands.is_empty() {
        return Vec::new();
    }
    let mut best: Vec<usize> = Vec::new();
    let mut best_score = (0u32, (0u8, 0u8, 0u8, 0u8));
    let mut current: Vec<usize> = Vec::new();
    search(
        &cands,
        0,
        CardSet::EMPTY,
        &mut current,
        &mut best,
        &mut best_score,
        trump,
    );
    best.into_iter().map(|i| cands[i].clone()).collect()
}

fn search(
    cands: &[Declaration],
    i: usize,
    used: CardSet,
    current: &mut Vec<usize>,
    best: &mut Vec<usize>,
    best_score: &mut (u32, (u8, u8, u8, u8)),
    trump: Suit,
) {
    if i == cands.len() {
        let total: u32 = current.iter().map(|&k| cands[k].points()).sum();
        let top = current
            .iter()
            .map(|&k| cands[k].strength_key(trump))
            .max()
            .unwrap_or((0, 0, 0, 0));
        if (total, top) > *best_score {
            *best_score = (total, top);
            *best = current.clone();
        }
        return;
    }
    // Option 1 : prendre l'annonce i si elle ne chevauche rien.
    if used.intersection(cands[i].cards).is_empty() {
        current.push(i);
        search(
            cands,
            i + 1,
            used.union(cands[i].cards),
            current,
            best,
            best_score,
            trump,
        );
        current.pop();
    }
    // Option 2 : ne pas la prendre.
    search(cands, i + 1, used, current, best, best_score, trump);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn best(hand: &str) -> Vec<Declaration> {
        best_declarations(CardSet::parse(hand), Suit::Clubs)
    }

    fn total(d: &[Declaration]) -> u32 {
        d.iter().map(|x| x.points()).sum()
    }

    #[test]
    fn tierce_cinquante_cent() {
        assert_eq!(total(&best("7♠ 8♠ 9♠ A♥ 10♦ R♣ 7♥ D♦")), 20);
        assert_eq!(total(&best("7♠ 8♠ 9♠ 10♠ A♥ 10♦ R♣ 7♥")), 50);
        assert_eq!(total(&best("7♠ 8♠ 9♠ 10♠ V♠ A♥ 10♦ R♣")), 100);
    }

    #[test]
    fn suite_de_huit_cartes_vaut_cent_plus_tierce() {
        let d = best("7♠ 8♠ 9♠ 10♠ V♠ D♠ R♠ A♠");
        assert_eq!(total(&d), 120);
        assert_eq!(d.len(), 2);
    }

    #[test]
    fn carres() {
        assert_eq!(total(&best("V♠ V♥ V♦ V♣ 7♠ 9♥ A♦ 8♣")), 200);
        assert_eq!(total(&best("9♠ 9♥ 9♦ 9♣ 7♠ V♥ A♦ 8♣")), 150);
        assert_eq!(total(&best("A♠ A♥ A♦ A♣ 7♠ V♥ 9♦ 8♣")), 100);
        // Les carrés de 7 et de 8 ne comptent pas.
        assert_eq!(total(&best("7♠ 7♥ 7♦ 7♣ 8♠ 8♥ 8♦ 8♣")), 0);
    }

    #[test]
    fn une_carte_ne_sert_qu_une_fois() {
        // V♥ pourrait servir au carré de valets ou à la suite V-D-R-A♥.
        // Meilleur choix : carré de V (200) + tierce D-R-A♥ (20) = 220.
        let d = best("V♠ V♥ V♦ V♣ D♥ R♥ A♥ 7♠");
        assert_eq!(total(&d), 220);
    }

    fn decl(hand: &str) -> Declaration {
        best(hand).into_iter().next().unwrap()
    }

    #[test]
    fn comparaisons() {
        let trump = Suit::Clubs;
        let carre = decl("A♠ A♥ A♦ A♣ 7♠ V♥ 9♦ 8♣");
        let cent = decl("7♥ 8♥ 9♥ 10♥ V♥ A♠ 9♦ 8♣");
        assert_eq!(compare(&carre, &cent, trump), Ordering::Greater);

        let cinquante = decl("7♥ 8♥ 9♥ 10♥ A♠ 9♦ 8♣ R♦");
        let tierce_as = decl("D♠ R♠ A♠ 7♥ 9♦ 8♣ V♦ 10♣");
        assert_eq!(compare(&cinquante, &tierce_as, trump), Ordering::Greater);

        let tierce_roi = decl("V♥ D♥ R♥ 7♠ 9♦ 8♣ 10♦ A♣");
        assert_eq!(compare(&tierce_as, &tierce_roi, trump), Ordering::Greater);

        // Même hauteur : la suite à l'atout gagne.
        let tierce_roi_atout = decl("V♣ D♣ R♣ 7♠ 9♦ 8♥ 10♦ A♥");
        assert_eq!(
            compare(&tierce_roi_atout, &tierce_roi, trump),
            Ordering::Greater
        );

        // Même hauteur, aucune à l'atout : égalité.
        let tierce_roi_carreau = decl("V♦ D♦ R♦ 7♠ 9♥ 8♣ 10♥ A♣");
        assert_eq!(
            compare(&tierce_roi_carreau, &tierce_roi, trump),
            Ordering::Equal
        );

        // La hauteur passe avant l'atout.
        let tierce_dame_atout = decl("10♣ V♣ D♣ 7♠ 9♦ 8♥ 10♦ A♥");
        assert_eq!(
            compare(&tierce_as, &tierce_dame_atout, trump),
            Ordering::Greater
        );
    }
}
