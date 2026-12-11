//! Vérification du solveur : calcule la note de chaque coup sur un grand nombre de positions
//! (début de donne, milieu, plis entamés…) et écrit les résultats dans un fichier.
//!
//! Sert à vérifier qu'une version plus rapide du solveur donne EXACTEMENT les mêmes résultats :
//!   cargo run --release --example verif_solveur -- ecrire reference.txt
//!   (modification du solveur)
//!   cargo run --release --example verif_solveur -- comparer reference.txt

use belote_engine::legal::legal_cards_in;
use belote_engine::rng::Rng;
use belote_engine::solver::{Position, Solver};
use belote_engine::trick::winner_of;
use belote_engine::{next_seat, Card, CardSet, Rules, Suit};
use std::time::Instant;

/// Position tirée au hasard : donne distribuée puis `played` cartes jouées au hasard (coups légaux).
fn position(seed: u64, played: usize, rules: &Rules) -> Position {
    let mut rng = Rng::new(seed);
    let mut deck: Vec<Card> = Card::all().collect();
    rng.shuffle(&mut deck);
    let mut hands = [CardSet::EMPTY; 4];
    for s in 0..4 {
        for c in &deck[s * 8..(s + 1) * 8] {
            hands[s].insert(*c);
        }
    }
    let trump = Suit::from_index((seed % 4) as u8);
    let mut trick: Vec<(u8, Card)> = vec![];
    let mut to_play = ((seed / 4) % 4) as u8;
    for _ in 0..played {
        let legal = legal_cards_in(hands[to_play as usize], &trick, trump, to_play, rules).to_vec();
        let c = legal[(rng.next_u64() % legal.len() as u64) as usize];
        hands[to_play as usize].remove(c);
        trick.push((to_play, c));
        if trick.len() == 4 {
            to_play = winner_of(&trick, trump).unwrap().0;
            trick.clear();
        } else {
            to_play = next_seat(to_play);
        }
    }
    Position {
        hands,
        trick,
        to_play,
        trump,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("ecrire");
    let file = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "reference_solveur.txt".into());
    let n: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(600);
    let rules = Rules::default();
    let mut lines = Vec::new();
    let start = Instant::now();
    let mut nodes = 0u64;
    for seed in 0..n {
        // Surtout des positions du début de donne (les plus coûteuses, et les plus fréquentes en temps).
        let played = [0, 0, 1, 2, 3, 4, 5, 6, 7, 9, 13, 18, 22, 27][(seed % 14) as usize];
        let pos = position(seed, played, &rules);
        for team in 0..2u8 {
            let mut s = Solver::new(&rules, pos.trump, team);
            let mut moves = s.evaluate_moves(&pos);
            nodes += s.nodes;
            moves.sort_by_key(|m| m.0.id());
            let txt: Vec<String> = moves
                .iter()
                .map(|(c, v)| format!("{}:{v}", c.id()))
                .collect();
            lines.push(format!("{seed} {team} {}", txt.join(",")));
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "{} positions × 2 équipes en {secs:.2} s ({} nœuds)",
        n, nodes
    );
    if mode == "ecrire" {
        std::fs::write(&file, lines.join("\n")).unwrap();
        println!("écrit dans {file}");
    } else {
        let reference = std::fs::read_to_string(&file).unwrap();
        let mut diff = 0;
        for (a, b) in reference.lines().zip(lines.iter()) {
            if a != b {
                diff += 1;
                if diff <= 5 {
                    println!("DIFFÉRENCE\n  avant : {a}\n  après : {b}");
                }
            }
        }
        assert_eq!(reference.lines().count(), lines.len());
        if diff == 0 {
            println!("OK : résultats identiques sur les {} lignes", lines.len());
        } else {
            println!("ÉCHEC : {diff} lignes différentes");
            std::process::exit(1);
        }
    }
}
