//! Mesure la vitesse du moteur et affiche quelques statistiques, avec 4 bots aléatoires.
//!
//! Lancer avec : cargo run --release --example bench_aleatoire
//! (`--release` active les optimisations : c'est beaucoup plus rapide.)

use belote_engine::scoring::OutcomeKind;
use belote_engine::{play_deal, Agent, Deal, RandomAgent, Rules};
use std::time::Instant;

fn main() {
    let n: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000);
    let mut agents: Vec<Box<dyn Agent>> = (0..4)
        .map(|i| Box::new(RandomAgent::new(i)) as Box<dyn Agent>)
        .collect();

    let (mut redeal, mut made, mut dedans, mut litige, mut capot) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let start = Instant::now();
    for i in 0..n {
        let mut d = Deal::from_seed(Rules::default(), (i % 4) as u8, i);
        let o = play_deal(&mut d, &mut agents);
        match o.kind {
            OutcomeKind::Redeal => redeal += 1,
            OutcomeKind::Made => made += 1,
            OutcomeKind::Dedans => dedans += 1,
            OutcomeKind::Litige => litige += 1,
            OutcomeKind::Capot { .. } => capot += 1,
        }
    }
    let secs = start.elapsed().as_secs_f64();
    let played = (n - redeal) as f64;
    println!(
        "{n} donnes en {secs:.2} s  →  {:.0} donnes/seconde",
        n as f64 / secs
    );
    println!("(bots aléatoires : ces chiffres servent à vérifier le moteur, pas à juger le jeu)");
    println!(
        "  redistribuées : {:5.1} %",
        100.0 * redeal as f64 / n as f64
    );
    println!("  réussies      : {:5.1} %", 100.0 * made as f64 / played);
    println!("  dedans        : {:5.1} %", 100.0 * dedans as f64 / played);
    println!("  litiges       : {:5.1} %", 100.0 * litige as f64 / played);
    println!("  capots        : {:5.1} %", 100.0 * capot as f64 / played);
}
