//! Les plis : qui est maître, combien de points ils valent.
//!
//! Les places sont numérotées de 0 à 3 dans l'ordre de jeu. Les équipes sont
//! {0, 2} (équipe 0) et {1, 3} (équipe 1) : les partenaires sont face à face.

use crate::cards::{Card, Suit};

/// L'équipe d'une place : 0 pour les places 0 et 2, 1 pour les places 1 et 3.
pub fn team_of(seat: u8) -> u8 {
    seat % 2
}

/// La place suivante dans l'ordre de jeu.
pub fn next_seat(seat: u8) -> u8 {
    (seat + 1) % 4
}

/// Le partenaire d'une place.
pub fn partner_of(seat: u8) -> u8 {
    (seat + 2) % 4
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trick {
    /// La place qui a entamé le pli.
    pub leader: u8,
    /// Les cartes jouées, dans l'ordre : (place, carte).
    pub cards: Vec<(u8, Card)>,
}

impl Trick {
    pub fn new(leader: u8) -> Trick {
        Trick {
            leader,
            cards: Vec::with_capacity(4),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.cards.is_empty()
    }

    pub fn is_complete(&self) -> bool {
        self.cards.len() == 4
    }

    /// La couleur demandée (celle de la première carte).
    pub fn led_suit(&self) -> Option<Suit> {
        self.cards.first().map(|(_, c)| c.suit())
    }

    /// Le plus fort atout déjà posé dans le pli.
    pub fn best_trump(&self, trump: Suit) -> Option<Card> {
        best_trump_of(&self.cards, trump)
    }

    /// La place et la carte actuellement maîtresses du pli.
    pub fn winner(&self, trump: Suit) -> Option<(u8, Card)> {
        winner_of(&self.cards, trump)
    }

    /// Total des points des cartes du pli (sans le 10 de der).
    pub fn points(&self, trump: Suit) -> u32 {
        self.cards.iter().map(|(_, c)| c.points(trump)).sum()
    }
}

/// Le plus fort atout d'une liste de cartes posées (version « tranche », sans allocation,
/// utilisée par le solveur qui doit aller très vite).
pub fn best_trump_of(cards: &[(u8, Card)], trump: Suit) -> Option<Card> {
    cards
        .iter()
        .map(|&(_, c)| c)
        .filter(|c| c.suit() == trump)
        .max_by_key(|c| c.rank().trump_strength())
}

/// La place et la carte maîtresses d'une liste de cartes posées dans l'ordre.
pub fn winner_of(cards: &[(u8, Card)], trump: Suit) -> Option<(u8, Card)> {
    let led = cards.first()?.1.suit();
    let mut best = cards[0];
    for &(seat, card) in &cards[1..] {
        if beats(card, best.1, led, trump) {
            best = (seat, card);
        }
    }
    Some(best)
}

/// Est-ce que `challenger` bat `current` (la carte maîtresse) ?
pub fn beats(challenger: Card, current: Card, led: Suit, trump: Suit) -> bool {
    let c_trump = challenger.suit() == trump;
    let b_trump = current.suit() == trump;
    match (c_trump, b_trump) {
        (true, false) => true,
        (false, true) => false,
        (true, true) => challenger.rank().trump_strength() > current.rank().trump_strength(),
        (false, false) => {
            challenger.suit() == led
                && (current.suit() != led
                    || challenger.rank().plain_strength() > current.rank().plain_strength())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trick(leader: u8, cards: &str) -> Trick {
        let mut t = Trick::new(leader);
        let mut seat = leader;
        for s in cards.split_whitespace() {
            t.cards.push((seat, Card::parse(s).unwrap()));
            seat = next_seat(seat);
        }
        t
    }

    #[test]
    fn la_plus_haute_de_la_couleur_demandee_gagne() {
        let t = trick(0, "10♠ A♠ R♠ A♥");
        assert_eq!(t.winner(Suit::Clubs).unwrap().0, 1);
    }

    #[test]
    fn un_petit_atout_bat_un_as() {
        let t = trick(0, "A♠ 7♣ 10♠ R♠");
        assert_eq!(t.winner(Suit::Clubs).unwrap().0, 1);
    }

    #[test]
    fn ordre_des_atouts() {
        let t = trick(0, "A♣ 9♣ V♣ 10♣");
        assert_eq!(t.winner(Suit::Clubs).unwrap().0, 2);
        assert_eq!(t.points(Suit::Clubs), 11 + 14 + 20 + 10);
    }
}
