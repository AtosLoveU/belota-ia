//! Vitesse du réseau de neurones calculé par le moteur.
//!   cargo run --release --example bench_reseau -- models/reseau_rl.bin
use belote_engine::deal::Deal;
use belote_engine::features::encode;
use belote_engine::nn::Mlp;
use belote_engine::rng::Rng;
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).expect("chemin du fichier .bin");
    let net = Mlp::load(std::path::Path::new(&path)).expect("réseau");
    // Entrées réalistes : toutes les positions de quelques donnes jouées au hasard.
    let mut inputs = Vec::new();
    let mut rng = Rng::new(1);
    for seed in 0..20 {
        let mut d = Deal::from_seed(Default::default(), (seed % 4) as u8, seed);
        while let Some(seat) = d.current_player() {
            inputs.push(encode(&d.observation(seat)).0);
            let legal = d.legal_actions();
            let a = legal[(rng.next_u64() % legal.len() as u64) as usize];
            d.apply(a).expect("coup légal");
        }
    }
    let n = 20_000;
    let t = Instant::now();
    let mut sink = 0.0f32;
    for i in 0..n {
        sink += net.forward(&inputs[i % inputs.len()])[0][0];
    }
    let dt = t.elapsed().as_secs_f64() / n as f64;
    println!(
        "{} positions différentes, {:.1} µs par appel ({sink:.1})",
        inputs.len(),
        dt * 1e6
    );
}
