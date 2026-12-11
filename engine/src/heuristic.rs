//! Notes du bot à règles pour le jeu de la carte (même calcul que python/belote_ia/heuristic.py
//! et knowledge.py, en beaucoup plus rapide).
//!
//! Le bot à règles et ses profils de faux humains jouent une grande partie des donnes du
//! renforcement, des évaluations et de l'arène. Le choix final (température, distraction,
//! tirages au hasard) reste en Python : seul le calcul des notes est fait ici, et il donne
//! exactement les mêmes nombres que la version Python (vérifié par un test sur des milliers
//! de situations).
//!
//! Rappel de la note d'une carte :
//!     note = (2 × probabilité de gagner le pli − 1) × points en jeu − coût de la carte
//!            (+ habitudes d'entame si on entame)

use crate::cards::{Card, CardSet, Rank, Suit};
use crate::trick::{team_of, winner_of};

/// Importance du « coût » des cartes (même valeur que COST_WEIGHT en Python).
pub const COST_WEIGHT: f64 = 3.0;

/// Ce dont le bot a besoin (tiré de son observation).
#[derive(Clone, Debug)]
pub struct HeuristicInput {
    pub seat: u8,
    pub trump: Suit,
    pub taker: Option<u8>,
    pub hand: CardSet,
    /// Plis terminés (cartes dans l'ordre : place, carte).
    pub tricks: Vec<Vec<(u8, Card)>>,
    /// Pli en cours.
    pub current: Vec<(u8, Card)>,
    /// Annonces dévoilées : (place, cartes).
    pub revealed: Vec<(u8, CardSet)>,
    pub turned: Option<Card>,
    /// (place qui a dit belote, nombre de cartes de la belote jouées).
    pub belote: Option<(u8, u8)>,
}

/// Ce que le joueur a pu déduire (équivalent de la classe Knowledge en Python).
struct Knowledge {
    me: u8,
    trump: Suit,
    hand: CardSet,
    played: CardSet,
    voids: [[bool; 4]; 4],
    trump_cap: [u8; 4],
    known: [CardSet; 4],
    hand_size: [i32; 4],
    unknown: CardSet,
}

fn suit_cards(s: Suit) -> CardSet {
    CardSet::from_bits(0xFF << (8 * s.index() as u32))
}

impl Knowledge {
    fn new(inp: &HeuristicInput, remember: bool) -> Knowledge {
        let mut kn = Knowledge {
            me: inp.seat,
            trump: inp.trump,
            hand: inp.hand,
            played: CardSet::EMPTY,
            voids: [[false; 4]; 4],
            trump_cap: [7; 4],
            known: [CardSet::EMPTY; 4],
            hand_size: [8; 4],
            unknown: CardSet::EMPTY,
        };
        let mut played_by = [0i32; 4];
        for t in &inp.tricks {
            for &(s, _) in t {
                played_by[s as usize] += 1;
            }
        }
        for &(s, _) in &inp.current {
            played_by[s as usize] += 1;
        }
        kn.hand_size = played_by.map(|n| 8 - n);
        if remember {
            for t in &inp.tricks {
                kn.learn_from_trick(t);
            }
        }
        kn.learn_from_trick(&inp.current);

        for (s, cards) in &inp.revealed {
            if *s != kn.me {
                kn.known[*s as usize] = kn.known[*s as usize].union(cards.minus(kn.played));
            }
        }
        if let (Some(t), Some(taker)) = (inp.turned, inp.taker) {
            if taker != kn.me && !kn.played.contains(t) {
                kn.known[taker as usize].insert(t);
            }
        }
        if let Some((s, count)) = inp.belote {
            if s != kn.me && count == 1 {
                for r in [Rank::King, Rank::Queen] {
                    let c = Card::new(r, kn.trump);
                    if !kn.played.contains(c) {
                        kn.known[s as usize].insert(c);
                    }
                }
            }
        }
        let known_all = kn.known[0]
            .union(kn.known[1])
            .union(kn.known[2])
            .union(kn.known[3]);
        kn.unknown = CardSet::from_bits(u32::MAX)
            .minus(kn.played)
            .minus(kn.hand)
            .minus(known_all);
        kn
    }

    fn learn_from_trick(&mut self, cards: &[(u8, Card)]) {
        let trump = self.trump;
        let Some(&(_, first)) = cards.first() else {
            return;
        };
        let led = first.suit();
        for (i, &(s, c)) in cards.iter().enumerate() {
            self.played.insert(c);
            if i == 0 {
                continue;
            }
            let before = &cards[..i];
            if c.suit() != led {
                self.voids[s as usize][led.index() as usize] = true;
                if c.suit() != trump {
                    let (w, _) = winner_of(before, trump).expect("pli non vide");
                    if team_of(w) != team_of(s) {
                        // Adversaire maître et pas de coupe : il n'a plus d'atout.
                        self.voids[s as usize][trump.index() as usize] = true;
                    }
                }
            }
            if c.suit() == trump {
                let best = before
                    .iter()
                    .filter(|(_, x)| x.suit() == trump)
                    .map(|(_, x)| x.strength(trump) as i32)
                    .max()
                    .unwrap_or(-1);
                if best >= 0 && (c.strength(trump) as i32) < best {
                    let (w, _) = winner_of(before, trump).expect("pli non vide");
                    if led == trump || team_of(w) != team_of(s) {
                        // Obligé de monter mais a joué plus petit : aucun atout plus fort.
                        let cap = &mut self.trump_cap[s as usize];
                        *cap = (*cap).min(best as u8);
                    }
                }
            }
        }
    }

    fn can_hold(&self, seat: u8, card: Card) -> bool {
        if seat == self.me {
            return self.hand.contains(card);
        }
        if self.known[seat as usize].contains(card) {
            return true;
        }
        if !self.unknown.contains(card) {
            return false;
        }
        if self.voids[seat as usize][card.suit().index() as usize] {
            return false;
        }
        if card.suit() == self.trump && card.strength(self.trump) > self.trump_cap[seat as usize] {
            return false;
        }
        true
    }

    /// Probabilité (approchée) que ce joueur ait au moins une de ces cartes.
    fn prob_has_any(&self, seat: u8, cards: CardSet) -> f64 {
        if cards.is_empty() {
            return 0.0;
        }
        if seat == self.me {
            return if cards.intersection(self.hand).is_empty() {
                0.0
            } else {
                1.0
            };
        }
        if !cards.intersection(self.known[seat as usize]).is_empty() {
            return 1.0;
        }
        let k = cards.iter().filter(|&c| self.can_hold(seat, c)).count() as i64;
        if k == 0 {
            return 0.0;
        }
        let n = self.hand_size[seat as usize] as i64 - self.known[seat as usize].len() as i64;
        if n <= 0 {
            return 0.0;
        }
        let pool = self
            .unknown
            .iter()
            .filter(|&c| self.can_hold(seat, c))
            .count() as i64;
        let pool = pool.max(n).max(k);
        if pool - k < n {
            return 1.0;
        }
        1.0 - comb(pool - k, n) as f64 / comb(pool, n) as f64
    }

    /// Cartes plus fortes de la même couleur, ni dans ma main ni jouées.
    fn higher_outside(&self, card: Card) -> CardSet {
        let st = card.strength(self.trump);
        suit_cards(card.suit())
            .minus(self.played)
            .minus(self.hand)
            .filter(|c| c.strength(self.trump) > st)
    }

    fn is_master(&self, card: Card) -> bool {
        self.higher_outside(card).is_empty()
    }

    fn trumps_outside(&self) -> CardSet {
        suit_cards(self.trump).minus(self.played).minus(self.hand)
    }

    fn opponents_may_have_trump(&self) -> bool {
        let trumps = self.trumps_outside();
        (0..4u8)
            .filter(|&s| team_of(s) != team_of(self.me))
            .any(|s| trumps.iter().any(|c| self.can_hold(s, c)))
    }

    fn avg_unknown_points(&self) -> f64 {
        let pool = self
            .unknown
            .union(self.known[0])
            .union(self.known[1])
            .union(self.known[2])
            .union(self.known[3]);
        if pool.is_empty() {
            return 0.0;
        }
        let sum: u32 = pool.iter().map(|c| c.points(self.trump)).sum();
        sum as f64 / pool.len() as f64
    }

    fn void_probability(&self, seat: u8, s: Suit) -> f64 {
        if self.voids[seat as usize][s.index() as usize] {
            return 1.0;
        }
        let outside = suit_cards(s).minus(self.played).minus(self.hand);
        1.0 - self.prob_has_any(seat, outside)
    }

    /// Probabilité que `seat` puisse battre la carte maîtresse `best` du pli.
    fn beat_probability(&self, seat: u8, best: Card, cards: &[(u8, Card)]) -> f64 {
        let trump = self.trump;
        let led = cards[0].1.suit();
        let higher = self.higher_outside(best);
        if best.suit() == trump {
            if led == trump {
                return self.prob_has_any(seat, higher);
            }
            let p_void = self.void_probability(seat, led);
            return p_void * self.prob_has_any(seat, higher);
        }
        let p_higher = self.prob_has_any(seat, higher);
        let p_void = self.void_probability(seat, led);
        let p_trump = self.prob_has_any(seat, self.trumps_outside());
        (p_higher + p_void * p_trump).min(1.0)
    }

    /// Probabilité que `best` reste maîtresse face aux adversaires qui jouent encore.
    fn hold_probability(&self, best: Card, cards: &[(u8, Card)], after: &[u8]) -> f64 {
        let mut p = 1.0;
        for &s in after {
            if team_of(s) == team_of(self.me) {
                continue;
            }
            p *= 1.0 - self.beat_probability(s, best, cards);
        }
        p
    }

    fn card_cost(&self, c: Card) -> f64 {
        let trump = self.trump;
        let base = if c.suit() == trump {
            2.0 + 1.2 * c.strength(trump) as f64
        } else if self.is_master(c) {
            0.6 * c.points(trump) as f64 + 3.0
        } else {
            0.1 * c.points(trump) as f64
        };
        COST_WEIGHT * base
    }

    fn lead_bonus(&self, c: Card, my_team_took: bool) -> f64 {
        let trump = self.trump;
        let mut bonus = 0.0;
        if c.suit() == trump {
            if my_team_took && self.opponents_may_have_trump() {
                bonus += 8.0 + if self.is_master(c) { 4.0 } else { 0.0 };
            } else if !my_team_took {
                bonus -= 6.0;
            }
        } else {
            let partner = (self.me + 2) % 4;
            if self.voids[partner as usize][c.suit().index() as usize]
                && !self.voids[partner as usize][trump.index() as usize]
            {
                bonus += 4.0;
            }
        }
        bonus
    }
}

fn comb(n: i64, k: i64) -> u64 {
    if k < 0 || k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut r: u64 = 1;
    for i in 0..k {
        r = r * (n - i) as u64 / (i + 1) as u64;
    }
    r
}

/// Notes de chaque carte jouable (`legal`, dans cet ordre). `remember = false` : joueur
/// distrait qui ne se souvient que du pli en cours.
pub fn card_scores(inp: &HeuristicInput, legal: &[Card], remember: bool) -> Vec<f64> {
    let kn = Knowledge::new(inp, remember);
    let trump = inp.trump;
    let me = inp.seat;
    let cur = &inp.current;
    let after: Vec<u8> = (1..(4 - cur.len() as u8)).map(|k| (me + k) % 4).collect();
    let table_pts: u32 = cur.iter().map(|(_, c)| c.points(trump)).sum();
    let expected_rest = kn.avg_unknown_points() * after.len() as f64;
    let last_trick = inp.tricks.len() == 7;
    let bonus = if last_trick { 10 } else { 0 };
    let my_team_took = inp.taker.is_some_and(|t| team_of(t) == team_of(me));
    let partner = (me + 2) % 4;
    let partner_pos = after.iter().position(|&s| s == partner);

    let mut new = cur.clone();
    new.push((me, Card::from_id(0)));
    legal
        .iter()
        .map(|&c| {
            *new.last_mut().expect("carte") = (me, c);
            let (w_seat, w_card) = winner_of(&new, trump).expect("pli non vide");
            let p = if team_of(w_seat) == team_of(me) {
                kn.hold_probability(w_card, &new, &after)
            } else if let Some(pp) = partner_pos {
                0.8 * kn.beat_probability(partner, w_card, &new)
                    * kn.hold_probability(w_card, &new, &after[pp + 1..])
            } else {
                0.0
            };
            let stake = (table_pts + c.points(trump)) as f64 + expected_rest + bonus as f64;
            let mut score =
                (2.0 * p - 1.0) * stake - if last_trick { 0.0 } else { kn.card_cost(c) };
            if cur.is_empty() {
                score += kn.lead_bonus(c, my_team_took);
            }
            score
        })
        .collect()
}
