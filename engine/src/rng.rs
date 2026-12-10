//! Générateur de nombres pseudo-aléatoires, reproductible.
//!
//! « Pseudo-aléatoire » : les nombres ont l'air aléatoires mais sont calculés à partir
//! d'une « graine » (seed). Même graine = même suite de nombres = même donne.
//! C'est indispensable pour rejouer exactement une partie, ou pour les donnes dupliquées
//! (on rejoue la même donne en échangeant les équipes).
//!
//! On utilise l'algorithme xoshiro256** (rapide et de bonne qualité) plutôt qu'une
//! bibliothèque externe, pour que les résultats restent identiques quelle que soit la
//! version des dépendances.

use crate::cards::Card;

#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        // SplitMix64 sert à transformer une graine simple en état initial bien mélangé.
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Rng {
            s: [next(), next(), next(), next()],
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Entier entre 0 (inclus) et n (exclu).
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next_u64() as u128 * n as u128) >> 64) as u64
    }

    /// Nombre à virgule entre 0 et 1.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Mélange une liste (algorithme de Fisher-Yates).
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            v.swap(i, j);
        }
    }
}

/// Un paquet de 32 cartes mélangé à partir d'une graine.
pub fn shuffled_deck(seed: u64) -> Vec<Card> {
    let mut deck: Vec<Card> = Card::all().collect();
    Rng::new(seed).shuffle(&mut deck);
    deck
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meme_graine_meme_paquet() {
        assert_eq!(shuffled_deck(42), shuffled_deck(42));
        assert_ne!(shuffled_deck(42), shuffled_deck(43));
    }
}
