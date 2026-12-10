//! Mesure la vitesse du solveur à cartes visibles sur des donnes complètes (8 plis).
//! Lancer avec : cargo run --release --example bench_solveur

use belote_engine::rng::Rng;
use belote_engine::solver::{Position, Solver};
use belote_engine::{Card, CardSet, Rules, Suit};
use std::time::Instant;

fn main() {
    let rules = Rules::default();
    for cards_each in [4usize, 5, 6, 7, 8] {
        let n = 20;
        let start = Instant::now();
        let mut nodes = 0u64;
        for seed in 0..n {
            let mut rng = Rng::new(seed);
            let mut deck: Vec<Card> = Card::all().collect();
            rng.shuffle(&mut deck);
            let mut hands = [CardSet::EMPTY; 4];
            for s in 0..4 {
                for c in &deck[s * cards_each..(s + 1) * cards_each] {
                    hands[s].insert(*c);
                }
            }
            let pos = Position {
                hands,
                trick: vec![],
                to_play: 0,
                trump: Suit::from_index((seed % 4) as u8),
            };
            let mut solver = Solver::new(&rules, pos.trump, 0);
            if std::env::args().any(|a| a == "--coups") {
                solver.evaluate_moves(&pos);
            } else {
                solver.solve(&pos);
            }
            nodes += solver.nodes;
        }
        let ms = start.elapsed().as_secs_f64() * 1000.0 / n as f64;
        println!("{cards_each} plis restants : {ms:8.2} ms par position, {} positions examinées en moyenne", nodes / n);
    }
}
