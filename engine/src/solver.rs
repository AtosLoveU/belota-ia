//! Le solveur « à cartes visibles » (en anglais : double-dummy solver).
//!
//! Il répond à la question : « si toutes les cartes étaient visibles et que les quatre joueurs
//! jouaient parfaitement, combien de points (cartes + 10 de der) l'équipe X marquerait-elle
//! d'ici la fin de la donne ? »
//!
//! Méthode :
//! - **minimax** : l'équipe X choisit les coups qui maximisent ses points, l'autre équipe ceux
//!   qui les minimisent ;
//! - **élagage alpha-bêta** : on abandonne une branche dès qu'on sait qu'elle ne peut pas être
//!   meilleure qu'une branche déjà trouvée ;
//! - **table de transposition** : on mémorise la valeur des positions déjà calculées (au début
//!   de chaque pli), car on y arrive souvent par des chemins différents ;
//! - **cartes équivalentes** : deux cartes d'une même main qui se suivent (les cartes entre elles
//!   sont déjà tombées) et valent les mêmes points donnent le même résultat : on n'en essaie
//!   qu'une ;
//! - **ordre des coups** : on essaie d'abord les coups prometteurs, pour élaguer davantage.
//!
//! Le bot PIMC (voir `pimc.rs`) appelle ce solveur des milliers de fois, d'où le soin apporté à
//! la vitesse (aucune allocation pendant la recherche).

use crate::cards::{Card, CardSet, Suit};
use crate::legal::legal_cards_in;
use crate::rules::Rules;
use crate::trick::{next_seat, team_of, winner_of};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Fonction de hachage simple et très rapide pour la table de transposition (la fonction par
/// défaut de Rust est plus sûre mais plus lente ; ici aucune donnée ne vient de l'extérieur).
#[derive(Default)]
pub struct FastHasher(u64);

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn write_u128(&mut self, x: u128) {
        self.write_u64(x as u64);
        self.write_u64((x >> 64) as u64);
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_u8(&mut self, x: u8) {
        self.write_u64(x as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

/// Une position de jeu de la carte, toutes mains visibles.
#[derive(Clone, Debug)]
pub struct Position {
    /// Les cartes restant dans chaque main.
    pub hands: [CardSet; 4],
    /// Les cartes déjà posées dans le pli en cours, dans l'ordre : (place, carte).
    pub trick: Vec<(u8, Card)>,
    /// Qui doit jouer.
    pub to_play: u8,
    pub trump: Suit,
}

impl Position {
    /// Nombre de cartes restant en main (toutes places confondues).
    pub fn cards_left(&self) -> u32 {
        self.hands.iter().map(|h| h.len()).sum()
    }
}

pub struct Solver<'r> {
    rules: &'r Rules,
    trump: Suit,
    /// L'équipe dont on calcule les points (0 ou 1).
    max_team: u8,
    tt: FastMap<(u128, u8), (i16, i16)>,
    /// Nombre de positions examinées (pour mesurer l'effort).
    pub nodes: u64,
}

impl<'r> Solver<'r> {
    pub fn new(rules: &'r Rules, trump: Suit, max_team: u8) -> Solver<'r> {
        Solver {
            rules,
            trump,
            max_team,
            tt: FastMap::with_capacity_and_hasher(1 << 12, Default::default()),
            nodes: 0,
        }
    }

    /// Points (cartes du pli en cours comprises, 10 de der compris) que `max_team` marquera
    /// d'ici la fin, avec un jeu parfait des deux côtés.
    pub fn solve(&mut self, pos: &Position) -> i32 {
        let guess = remaining_points(&pos.hands, &pos.trick, self.trump) as i32 / 2;
        self.solve_from(pos, guess)
    }

    /// Même chose, en partant d'une estimation de la valeur (méthode MTD(f)) : on resserre
    /// l'intervalle [basse, haute] par des recherches « oui/non » (la valeur dépasse-t-elle X ?),
    /// beaucoup plus rapides qu'une recherche complète. Plus l'estimation est bonne, plus c'est
    /// rapide ; le résultat est exactement le même.
    pub fn solve_from(&mut self, pos: &Position, guess: i32) -> i32 {
        let total = remaining_points(&pos.hands, &pos.trick, self.trump) as i32;
        let (mut lower, mut upper) = (0, total);
        let mut g = guess.clamp(0, total);
        while lower < upper {
            let beta = if g == lower { g + 1 } else { g };
            g = self.search_root(pos, beta - 1, beta);
            if g < beta {
                upper = g;
            } else {
                lower = g;
            }
        }
        g
    }

    fn search_root(&mut self, pos: &Position, alpha: i32, beta: i32) -> i32 {
        let mut hands = pos.hands;
        let mut trick = [(0u8, Card::from_id(0)); 4];
        for (i, &x) in pos.trick.iter().enumerate() {
            trick[i] = x;
        }
        self.search(
            &mut hands,
            &mut trick,
            pos.trick.len(),
            pos.to_play,
            alpha,
            beta,
        )
    }

    /// Recherche classique en une fois (fenêtre complète). Même résultat que `solve`, plus lent ;
    /// gardée pour les tests.
    pub fn solve_full(&mut self, pos: &Position) -> i32 {
        let mut hands = pos.hands;
        let mut trick = [(0u8, Card::from_id(0)); 4];
        for (i, &x) in pos.trick.iter().enumerate() {
            trick[i] = x;
        }
        let total = remaining_points(&hands, &pos.trick, self.trump) as i32;
        self.search(
            &mut hands,
            &mut trick,
            pos.trick.len(),
            pos.to_play,
            0,
            total + 1,
        )
    }

    /// Évalue chaque coup possible du joueur qui doit jouer : renvoie (carte, points de
    /// `max_team` si on joue cette carte puis que tout le monde joue parfaitement).
    pub fn evaluate_moves(&mut self, pos: &Position) -> Vec<(Card, i32)> {
        let seat = pos.to_play;
        let legal = legal_cards_in(
            pos.hands[seat as usize],
            &pos.trick,
            self.trump,
            seat,
            self.rules,
        );
        let mut out = Vec::with_capacity(legal.len() as usize);
        let mut guess = None;
        for c in legal.iter() {
            let mut p = pos.clone();
            p.hands[seat as usize].remove(c);
            p.trick.push((seat, c));
            let v = if p.trick.len() == 4 {
                let (w, _) = winner_of(&p.trick, self.trump).expect("pli complet");
                let pts = p
                    .trick
                    .iter()
                    .map(|(_, x)| x.points(self.trump))
                    .sum::<u32>() as i32;
                let last = p.hands.iter().all(|h| h.is_empty());
                let gained = if team_of(w) == self.max_team {
                    pts + if last { 10 } else { 0 }
                } else {
                    0
                };
                p.trick.clear();
                p.to_play = w;
                gained
                    + if last {
                        0
                    } else {
                        match guess {
                            Some(g) => self.solve_from(&p, g - gained),
                            None => self.solve(&p),
                        }
                    }
            } else {
                p.to_play = next_seat(seat);
                match guess {
                    Some(g) => self.solve_from(&p, g),
                    None => self.solve(&p),
                }
            };
            guess = Some(v);
            out.push((c, v));
        }
        out
    }

    fn search(
        &mut self,
        hands: &mut [CardSet; 4],
        trick: &mut [(u8, Card); 4],
        n: usize,
        to_play: u8,
        mut alpha: i32,
        mut beta: i32,
    ) -> i32 {
        self.nodes += 1;
        let trump = self.trump;

        // Pli complet : on le ramasse et on continue.
        if n == 4 {
            let (w, _) = winner_of(&trick[..4], trump).expect("pli complet");
            let pts = trick.iter().map(|(_, c)| c.points(trump)).sum::<u32>() as i32;
            let last = hands.iter().all(|h| h.is_empty());
            let gained = if team_of(w) == self.max_team {
                pts + if last { 10 } else { 0 }
            } else {
                0
            };
            if last {
                return gained;
            }
            // Nouveau pli dans un tableau séparé : le pli qu'on vient de finir doit rester
            // intact pour les autres coups essayés au niveau au-dessus.
            let mut next_trick = [(0u8, Card::from_id(0)); 4];
            let rest = self.search(hands, &mut next_trick, 0, w, alpha - gained, beta - gained);
            return gained + rest;
        }

        // Dernier pli, chacun n'a plus qu'une carte : tout est forcé, on calcule directement.
        if n == 0 && hands.iter().all(|h| h.len() == 1) {
            let mut seat = to_play;
            for slot in trick.iter_mut() {
                let c = hands[seat as usize].iter().next().expect("une carte");
                *slot = (seat, c);
                seat = next_seat(seat);
            }
            self.nodes += 4;
            let (w, _) = winner_of(&trick[..4], trump).expect("pli complet");
            let pts = trick.iter().map(|(_, c)| c.points(trump)).sum::<u32>() as i32;
            return if team_of(w) == self.max_team {
                pts + 10
            } else {
                0
            };
        }

        // Début de pli : table de transposition.
        let key = (pack(hands), to_play);
        if n == 0 {
            if let Some(&(lo, hi)) = self.tt.get(&key) {
                let (lo, hi) = (lo as i32, hi as i32);
                if lo == hi || lo >= beta {
                    return lo;
                }
                if hi <= alpha {
                    return hi;
                }
                alpha = alpha.max(lo);
                beta = beta.min(hi);
            }
        }
        // Bornes évidentes : l'équipe marquera entre 0 et tous les points encore en jeu.
        let rem = self.live_points(hands, &trick[..n]);
        if rem <= alpha {
            return rem;
        }
        if beta > rem {
            beta = rem;
        }
        // Fenêtre réellement utilisée (pour savoir si le résultat est exact ou une borne).
        let (alpha0, beta0) = (alpha, beta);

        let seat = to_play;
        let hand = hands[seat as usize];
        let legal = legal_cards_in(hand, &trick[..n], trump, seat, self.rules);
        let moves = self.order_moves(legal, hands, &trick[..n], seat);
        let maximizing = team_of(seat) == self.max_team;
        let mut best = if maximizing { i32::MIN } else { i32::MAX };

        for &c in moves.iter().take(moves_len(&moves)) {
            hands[seat as usize].remove(c);
            trick[n] = (seat, c);
            let v = self.search(hands, trick, n + 1, next_seat(seat), alpha, beta);
            hands[seat as usize].insert(c);
            if maximizing {
                if v > best {
                    best = v;
                }
                if best > alpha {
                    alpha = best;
                }
            } else {
                if v < best {
                    best = v;
                }
                if best < beta {
                    beta = best;
                }
            }
            if alpha >= beta {
                break;
            }
        }

        if n == 0 {
            let entry = self.tt.entry(key).or_insert((0, i16::MAX));
            let (mut lo, mut hi) = (entry.0 as i32, entry.1 as i32);
            if best <= alpha0 {
                hi = hi.min(best);
            } else if best >= beta0 {
                lo = lo.max(best);
            } else {
                lo = best;
                hi = best;
            }
            *entry = (lo as i16, hi as i16);
        }
        best
    }

    /// Points encore en jeu (cartes en main, cartes du pli en cours, 10 de der).
    #[inline]
    fn live_points(&self, hands: &[CardSet; 4], trick: &[(u8, Card)]) -> i32 {
        let all = hands[0]
            .union(hands[1])
            .union(hands[2])
            .union(hands[3])
            .bits();
        let t = self.trump.index() as u32;
        let mut p = 10;
        for s in 0..4u32 {
            let m = ((all >> (8 * s)) & 0xFF) as usize;
            p += if s == t {
                TRUMP_MASK_POINTS[m]
            } else {
                PLAIN_MASK_POINTS[m]
            } as i32;
        }
        for &(_, c) in trick {
            p += c.points(self.trump) as i32;
        }
        p
    }

    /// Ordre des coups : d'abord les cartes qui prennent la main (les plus chères d'abord),
    /// puis les autres (les moins chères d'abord). Les cartes équivalentes sont retirées.
    fn order_moves(
        &self,
        legal: CardSet,
        hands: &[CardSet; 4],
        trick: &[(u8, Card)],
        seat: u8,
    ) -> [Card; 9] {
        let trump = self.trump;
        // Cartes « encore en jeu » : dans une main ou dans le pli en cours.
        let mut live = hands[0].union(hands[1]).union(hands[2]).union(hands[3]);
        for &(_, c) in trick {
            live.insert(c);
        }
        // Carte maîtresse du pli (calculée une seule fois).
        let current = winner_of(trick, trump);
        let led = trick.first().map(|t| t.1.suit());
        let partner_winning = current.is_some_and(|(w, _)| team_of(w) == team_of(seat));
        let mut cands: [(i32, Card); 8] = [(0, Card::from_id(0)); 8];
        let mut k = 0;
        for c in legal.iter() {
            if is_redundant(c, legal, live, trump) {
                continue;
            }
            let wins = match current {
                None => true,
                Some((_, best)) => {
                    strength_key(c, led.unwrap_or(trump), trump)
                        > strength_key(best, led.unwrap_or(trump), trump)
                }
            };
            let pts = c.points(trump) as i32;
            let score = if wins && !partner_winning {
                1000 + pts * 10 + c.strength(trump) as i32
            } else if partner_winning {
                500 + pts * 10 // on charge le partenaire
            } else {
                -(pts * 10) - c.strength(trump) as i32
            };
            cands[k] = (score, c);
            k += 1;
        }
        cands[..k].sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
        let mut out = [Card::from_id(0); 9];
        for i in 0..k {
            out[i] = cands[i].1;
        }
        // La 9e case sert à mémoriser le nombre de coups.
        out[8] = Card::from_id(k as u8);
        out
    }
}

/// Clé de comparaison dans un pli : un atout bat tout le reste, une carte de la couleur
/// demandée bat les autres couleurs ; à clé égale de catégorie, la plus forte l'emporte.
/// (Même résultat que `trick::beats`, en plus rapide.)
#[inline]
fn strength_key(c: Card, led: Suit, trump: Suit) -> u8 {
    let s = c.suit();
    if s == trump {
        16 + c.strength(trump)
    } else if s == led {
        8 + c.strength(trump)
    } else {
        0
    }
}

/// Points d'un ensemble de cartes d'une même couleur (8 bits, un par hauteur), atout ou non.
const fn mask_points(table: [u16; 8]) -> [u16; 256] {
    let mut out = [0u16; 256];
    let mut m = 0;
    while m < 256 {
        let mut r = 0;
        while r < 8 {
            if m & (1 << r) != 0 {
                out[m] += table[r];
            }
            r += 1;
        }
        m += 1;
    }
    out
}
const TRUMP_MASK_POINTS: [u16; 256] = mask_points([0, 0, 14, 10, 20, 3, 4, 11]);
const PLAIN_MASK_POINTS: [u16; 256] = mask_points([0, 0, 0, 10, 2, 3, 4, 11]);

fn moves_len(moves: &[Card; 9]) -> usize {
    moves[8].id() as usize
}

/// Hauteurs (7, 8, 9, 10, V, D, R, A) rangées de la plus faible à la plus forte.
const ORDER_TRUMP: [u8; 8] = [0, 1, 5, 6, 3, 7, 2, 4]; // 7 8 D R 10 A 9 V
const ORDER_PLAIN: [u8; 8] = [0, 1, 2, 4, 5, 6, 3, 7]; // 7 8 9 V D R 10 A

/// Une carte est « redondante » si une carte de la même main, de la même couleur, qui vaut les
/// mêmes points, est juste au-dessus d'elle (toutes les cartes entre les deux sont tombées) :
/// jouer l'une ou l'autre revient au même.
#[inline]
fn is_redundant(c: Card, legal: CardSet, live: CardSet, trump: Suit) -> bool {
    let s = c.suit();
    let ranks = (live.bits() >> (8 * s.index() as u32)) as u8; // cartes de la couleur encore en jeu
    let order = if s == trump {
        &ORDER_TRUMP
    } else {
        &ORDER_PLAIN
    };
    let r = c.id() & 7;
    let pos = order.iter().position(|&x| x == r).expect("hauteur");
    // Carte suivante en force dans la couleur, encore en jeu.
    for &x in &order[pos + 1..] {
        if ranks & (1 << x) != 0 {
            let n = Card::from_id(s.index() * 8 + x);
            return legal.contains(n) && n.points(trump) == c.points(trump);
        }
    }
    false
}

fn pack(hands: &[CardSet; 4]) -> u128 {
    (hands[0].bits() as u128)
        | (hands[1].bits() as u128) << 32
        | (hands[2].bits() as u128) << 64
        | (hands[3].bits() as u128) << 96
}

/// Total des points restant à gagner (cartes en main + cartes du pli + 10 de der).
pub fn remaining_points(hands: &[CardSet; 4], trick: &[(u8, Card)], trump: Suit) -> u32 {
    let in_hands: u32 = hands
        .iter()
        .flat_map(|h| h.iter())
        .map(|c| c.points(trump))
        .sum();
    let in_trick: u32 = trick.iter().map(|(_, c)| c.points(trump)).sum();
    in_hands + in_trick + 10
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Recherche minimax « naïve » (sans élagage ni mémoire) pour vérifier le solveur.
    fn brute(
        rules: &Rules,
        trump: Suit,
        team: u8,
        hands: [CardSet; 4],
        trick: Vec<(u8, Card)>,
        to_play: u8,
    ) -> i32 {
        if trick.len() == 4 {
            let (w, _) = winner_of(&trick, trump).unwrap();
            let pts = trick.iter().map(|(_, c)| c.points(trump)).sum::<u32>() as i32;
            let last = hands.iter().all(|h| h.is_empty());
            let g = if team_of(w) == team {
                pts + if last { 10 } else { 0 }
            } else {
                0
            };
            return if last {
                g
            } else {
                g + brute(rules, trump, team, hands, vec![], w)
            };
        }
        let legal = legal_cards_in(hands[to_play as usize], &trick, trump, to_play, rules);
        let vals = legal.iter().map(|c| {
            let mut h = hands;
            h[to_play as usize].remove(c);
            let mut t = trick.clone();
            t.push((to_play, c));
            brute(rules, trump, team, h, t, next_seat(to_play))
        });
        if team_of(to_play) == team {
            vals.max().unwrap()
        } else {
            vals.min().unwrap()
        }
    }

    fn random_position(seed: u64, cards_each: usize) -> Position {
        let mut rng = Rng::new(seed);
        let mut deck: Vec<Card> = Card::all().collect();
        rng.shuffle(&mut deck);
        let mut hands = [CardSet::EMPTY; 4];
        for s in 0..4 {
            for c in &deck[s * cards_each..(s + 1) * cards_each] {
                hands[s].insert(*c);
            }
        }
        Position {
            hands,
            trick: vec![],
            to_play: (seed % 4) as u8,
            trump: Suit::from_index((seed % 4) as u8),
        }
    }

    #[test]
    fn le_solveur_trouve_la_meme_valeur_que_la_recherche_naive() {
        let rules = Rules::default();
        for seed in 0..40 {
            let pos = random_position(seed, 3); // 3 plis restants : la recherche naïve reste rapide
            for team in 0..2 {
                let mut s = Solver::new(&rules, pos.trump, team);
                let v = s.solve(&pos);
                let b = brute(&rules, pos.trump, team, pos.hands, vec![], pos.to_play);
                assert_eq!(v, b, "graine {seed}, équipe {team}");
            }
        }
    }

    #[test]
    fn les_deux_equipes_se_partagent_tous_les_points() {
        let rules = Rules::default();
        for seed in 0..10 {
            let pos = random_position(seed + 100, 5);
            let total = remaining_points(&pos.hands, &pos.trick, pos.trump) as i32;
            let a = Solver::new(&rules, pos.trump, 0).solve(&pos);
            let b = Solver::new(&rules, pos.trump, 1).solve(&pos);
            assert_eq!(a + b, total);
        }
    }

    #[test]
    fn mtdf_et_recherche_classique_donnent_la_meme_valeur() {
        let rules = Rules::default();
        for seed in 0..30 {
            let pos = random_position(seed + 500, 5);
            for team in 0..2 {
                let a = Solver::new(&rules, pos.trump, team).solve(&pos);
                let b = Solver::new(&rules, pos.trump, team).solve_full(&pos);
                assert_eq!(a, b, "graine {seed}");
                // Quelle que soit l'estimation de départ, même résultat.
                for guess in [0, 37, 200] {
                    assert_eq!(
                        Solver::new(&rules, pos.trump, team).solve_from(&pos, guess),
                        b
                    );
                }
            }
        }
    }

    #[test]
    fn evaluation_des_coups_coherente() {
        let rules = Rules::default();
        let pos = random_position(7, 4);
        let team = team_of(pos.to_play);
        let mut s = Solver::new(&rules, pos.trump, team);
        let best = s.solve(&pos);
        let moves = s.evaluate_moves(&pos);
        assert_eq!(moves.iter().map(|m| m.1).max().unwrap(), best);
    }
}
