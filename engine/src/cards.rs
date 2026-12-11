//! Cartes, couleurs, hauteurs et ensembles de cartes.
//!
//! Une carte est stockée dans un seul octet (un nombre de 0 à 31) :
//! `id = couleur * 8 + hauteur`. Un ensemble de cartes (une main, par exemple)
//! est stocké dans un entier de 32 bits où chaque bit dit si la carte est présente.
//! Cette représentation « bitmask » rend les opérations (ajouter, retirer, filtrer
//! une couleur) quasi instantanées, ce qui compte quand on simulera des millions de parties.

use std::fmt;

/// Les quatre couleurs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Suit {
    Spades = 0,
    Hearts = 1,
    Diamonds = 2,
    Clubs = 3,
}

impl Suit {
    pub const ALL: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs];

    pub fn from_index(i: u8) -> Suit {
        Suit::ALL[i as usize]
    }

    pub fn index(self) -> u8 {
        self as u8
    }

    pub fn symbol(self) -> char {
        match self {
            Suit::Spades => '♠',
            Suit::Hearts => '♥',
            Suit::Diamonds => '♦',
            Suit::Clubs => '♣',
        }
    }

    pub fn french_name(self) -> &'static str {
        match self {
            Suit::Spades => "pique",
            Suit::Hearts => "cœur",
            Suit::Diamonds => "carreau",
            Suit::Clubs => "trèfle",
        }
    }

    /// Lit une couleur : symbole (♠♥♦♣) ou lettre française (P = pique, C = cœur,
    /// K = carreau, T = trèfle).
    pub fn parse(c: char) -> Option<Suit> {
        match c {
            '♠' | 'P' | 'p' => Some(Suit::Spades),
            '♥' | 'C' | 'c' => Some(Suit::Hearts),
            '♦' | 'K' | 'k' => Some(Suit::Diamonds),
            '♣' | 'T' | 't' => Some(Suit::Clubs),
            _ => None,
        }
    }
}

/// Les huit hauteurs, dans l'ordre « naturel » utilisé pour les suites (annonces) :
/// 7, 8, 9, 10, Valet, Dame, Roi, As.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Rank {
    Seven = 0,
    Eight = 1,
    Nine = 2,
    Ten = 3,
    Jack = 4,
    Queen = 5,
    King = 6,
    Ace = 7,
}

impl Rank {
    pub const ALL: [Rank; 8] = [
        Rank::Seven,
        Rank::Eight,
        Rank::Nine,
        Rank::Ten,
        Rank::Jack,
        Rank::Queen,
        Rank::King,
        Rank::Ace,
    ];

    pub fn from_index(i: u8) -> Rank {
        Rank::ALL[i as usize]
    }

    pub fn index(self) -> u8 {
        self as u8
    }

    /// Notation française : 7 8 9 10 V D R A.
    pub fn label(self) -> &'static str {
        match self {
            Rank::Seven => "7",
            Rank::Eight => "8",
            Rank::Nine => "9",
            Rank::Ten => "10",
            Rank::Jack => "V",
            Rank::Queen => "D",
            Rank::King => "R",
            Rank::Ace => "A",
        }
    }

    pub fn parse(s: &str) -> Option<Rank> {
        match s {
            "7" => Some(Rank::Seven),
            "8" => Some(Rank::Eight),
            "9" => Some(Rank::Nine),
            "10" => Some(Rank::Ten),
            "V" | "J" => Some(Rank::Jack),
            "D" | "Q" => Some(Rank::Queen),
            "R" | "K" => Some(Rank::King),
            "A" | "1" => Some(Rank::Ace),
            _ => None,
        }
    }

    /// Force à l'atout : V > 9 > A > 10 > R > D > 8 > 7.
    pub fn trump_strength(self) -> u8 {
        match self {
            Rank::Jack => 7,
            Rank::Nine => 6,
            Rank::Ace => 5,
            Rank::Ten => 4,
            Rank::King => 3,
            Rank::Queen => 2,
            Rank::Eight => 1,
            Rank::Seven => 0,
        }
    }

    /// Force hors atout : A > 10 > R > D > V > 9 > 8 > 7.
    pub fn plain_strength(self) -> u8 {
        match self {
            Rank::Ace => 7,
            Rank::Ten => 6,
            Rank::King => 5,
            Rank::Queen => 4,
            Rank::Jack => 3,
            Rank::Nine => 2,
            Rank::Eight => 1,
            Rank::Seven => 0,
        }
    }

    /// Points à l'atout : V 20, 9 14, A 11, 10 10, R 4, D 3, 8 et 7 : 0.
    pub fn trump_points(self) -> u32 {
        match self {
            Rank::Jack => 20,
            Rank::Nine => 14,
            Rank::Ace => 11,
            Rank::Ten => 10,
            Rank::King => 4,
            Rank::Queen => 3,
            _ => 0,
        }
    }

    /// Points hors atout : A 11, 10 10, R 4, D 3, V 2, 9/8/7 : 0.
    pub fn plain_points(self) -> u32 {
        match self {
            Rank::Ace => 11,
            Rank::Ten => 10,
            Rank::King => 4,
            Rank::Queen => 3,
            Rank::Jack => 2,
            _ => 0,
        }
    }
}

// Tables par hauteur (7, 8, 9, 10, V, D, R, A).
const TRUMP_POINTS: [u8; 8] = [0, 0, 14, 10, 20, 3, 4, 11];
const PLAIN_POINTS: [u8; 8] = [0, 0, 0, 10, 2, 3, 4, 11];
const TRUMP_STRENGTH: [u8; 8] = [0, 1, 6, 4, 7, 2, 3, 5];
const PLAIN_STRENGTH: [u8; 8] = [0, 1, 2, 6, 3, 4, 5, 7];

/// Une carte (identifiant de 0 à 31).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Card(u8);

impl Card {
    pub fn new(rank: Rank, suit: Suit) -> Card {
        Card(suit.index() * 8 + rank.index())
    }

    pub fn from_id(id: u8) -> Card {
        assert!(id < 32, "identifiant de carte invalide : {id}");
        Card(id)
    }

    pub fn id(self) -> u8 {
        self.0
    }

    #[inline]
    pub fn suit(self) -> Suit {
        // « & 3 » : l'identifiant est toujours < 32, ce qui évite une vérification inutile.
        match self.0 >> 3 {
            0 => Suit::Spades,
            1 => Suit::Hearts,
            2 => Suit::Diamonds,
            _ => Suit::Clubs,
        }
    }

    #[inline]
    pub fn rank(self) -> Rank {
        match self.0 & 7 {
            0 => Rank::Seven,
            1 => Rank::Eight,
            2 => Rank::Nine,
            3 => Rank::Ten,
            4 => Rank::Jack,
            5 => Rank::Queen,
            6 => Rank::King,
            _ => Rank::Ace,
        }
    }

    /// Valeur en points de la carte, selon la couleur d'atout.
    #[inline]
    pub fn points(self, trump: Suit) -> u32 {
        // Tables précalculées (même contenu que trump_points / plain_points) : ces fonctions
        // sont appelées des centaines de millions de fois par le solveur.
        let r = (self.0 & 7) as usize;
        if self.0 >> 3 == trump.index() {
            TRUMP_POINTS[r] as u32
        } else {
            PLAIN_POINTS[r] as u32
        }
    }

    /// Force de la carte à l'intérieur de sa couleur (atout ou non).
    #[inline]
    pub fn strength(self, trump: Suit) -> u8 {
        let r = (self.0 & 7) as usize;
        if self.0 >> 3 == trump.index() {
            TRUMP_STRENGTH[r]
        } else {
            PLAIN_STRENGTH[r]
        }
    }

    /// Les 32 cartes, dans l'ordre des identifiants.
    pub fn all() -> impl Iterator<Item = Card> {
        (0..32u8).map(Card)
    }

    /// Lit une carte écrite comme « V♥ », « 10♠ », « AT » (As de trèfle), « 9K » (9 de carreau).
    pub fn parse(s: &str) -> Option<Card> {
        let s = s.trim();
        let mut chars: Vec<char> = s.chars().collect();
        let suit = Suit::parse(chars.pop()?)?;
        let rank_str: String = chars.into_iter().collect();
        let rank = Rank::parse(&rank_str)?;
        Some(Card::new(rank, suit))
    }
}

impl fmt::Display for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.rank().label(), self.suit().symbol())
    }
}

impl fmt::Debug for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Un ensemble de cartes, stocké dans 32 bits (bit n = carte d'identifiant n).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CardSet(u32);

impl CardSet {
    pub const EMPTY: CardSet = CardSet(0);
    pub const FULL: CardSet = CardSet(u32::MAX);

    pub fn from_bits(bits: u32) -> CardSet {
        CardSet(bits)
    }

    pub fn bits(self) -> u32 {
        self.0
    }

    pub fn from_cards<I: IntoIterator<Item = Card>>(cards: I) -> CardSet {
        let mut s = CardSet::EMPTY;
        for c in cards {
            s.insert(c);
        }
        s
    }

    pub fn contains(self, c: Card) -> bool {
        self.0 & (1 << c.0) != 0
    }

    pub fn insert(&mut self, c: Card) {
        self.0 |= 1 << c.0;
    }

    pub fn remove(&mut self, c: Card) {
        self.0 &= !(1 << c.0);
    }

    pub fn len(self) -> u32 {
        self.0.count_ones()
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Les cartes d'une couleur donnée.
    pub fn of_suit(self, suit: Suit) -> CardSet {
        CardSet(self.0 & (0xFF << (suit.index() * 8)))
    }

    pub fn union(self, other: CardSet) -> CardSet {
        CardSet(self.0 | other.0)
    }

    pub fn intersection(self, other: CardSet) -> CardSet {
        CardSet(self.0 & other.0)
    }

    pub fn minus(self, other: CardSet) -> CardSet {
        CardSet(self.0 & !other.0)
    }

    /// Garde uniquement les cartes qui vérifient la condition.
    pub fn filter<F: Fn(Card) -> bool>(self, f: F) -> CardSet {
        CardSet::from_cards(self.iter().filter(|&c| f(c)))
    }

    /// Parcourt les cartes, de l'identifiant le plus petit au plus grand.
    pub fn iter(self) -> CardSetIter {
        CardSetIter(self.0)
    }

    pub fn to_vec(self) -> Vec<Card> {
        self.iter().collect()
    }

    /// Lit une liste de cartes séparées par des espaces : « V♥ 9♥ A♠ ».
    /// Panique si une carte est invalide (pratique pour les tests).
    pub fn parse(s: &str) -> CardSet {
        CardSet::from_cards(
            s.split_whitespace()
                .map(|t| Card::parse(t).unwrap_or_else(|| panic!("carte invalide : {t}"))),
        )
    }
}

pub struct CardSetIter(u32);

impl Iterator for CardSetIter {
    type Item = Card;
    fn next(&mut self) -> Option<Card> {
        if self.0 == 0 {
            return None;
        }
        let id = self.0.trailing_zeros() as u8;
        self.0 &= self.0 - 1;
        Some(Card(id))
    }
}

impl fmt::Display for CardSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let v: Vec<String> = self.iter().map(|c| c.to_string()).collect();
        write!(f, "{}", v.join(" "))
    }
}

impl fmt::Debug for CardSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}]", self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn total_des_points_vaut_152_pour_chaque_atout() {
        for trump in Suit::ALL {
            let total: u32 = Card::all().map(|c| c.points(trump)).sum();
            assert_eq!(total, 152);
        }
    }

    #[test]
    fn lecture_et_affichage() {
        let c = Card::parse("V♥").unwrap();
        assert_eq!(c.rank(), Rank::Jack);
        assert_eq!(c.suit(), Suit::Hearts);
        assert_eq!(c.to_string(), "V♥");
        assert_eq!(Card::parse("10T").unwrap().to_string(), "10♣");
        assert_eq!(Card::parse("AK").unwrap().to_string(), "A♦");
        assert!(Card::parse("11♥").is_none());
    }

    #[test]
    fn operations_sur_les_ensembles() {
        let mut s = CardSet::parse("V♥ 9♥ A♠");
        assert_eq!(s.len(), 3);
        assert_eq!(s.of_suit(Suit::Hearts).len(), 2);
        s.remove(Card::parse("9♥").unwrap());
        assert!(!s.contains(Card::parse("9♥").unwrap()));
        assert_eq!(s.len(), 2);
    }
}

#[cfg(test)]
mod tables_tests {
    use super::*;

    #[test]
    fn les_tables_rapides_correspondent_aux_regles() {
        for c in Card::all() {
            for t in Suit::ALL {
                let trump = c.suit() == t;
                let r = c.rank();
                assert_eq!(
                    c.points(t),
                    if trump {
                        r.trump_points()
                    } else {
                        r.plain_points()
                    }
                );
                assert_eq!(
                    c.strength(t),
                    if trump {
                        r.trump_strength()
                    } else {
                        r.plain_strength()
                    }
                );
            }
        }
    }
}
