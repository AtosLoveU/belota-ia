//! Test « de robustesse » : des milliers de donnes jouées au hasard, en vérifiant à
//! chaque fois des propriétés qui doivent TOUJOURS être vraies (des « invariants »).

use belote_engine::scoring::OutcomeKind;
use belote_engine::{play_match, Action, Agent, CardSet, Deal, Phase, RandomAgent, Rng, Rules};

#[test]
fn invariants_sur_5000_donnes_aleatoires() {
    let mut rng = Rng::new(2026);
    for i in 0..5000u64 {
        let mut d = Deal::from_seed(Rules::default(), (i % 4) as u8, i);
        let mut played = CardSet::EMPTY;
        let mut plays = 0;
        while let Some(seat) = d.current_player() {
            let actions = d.legal_actions();
            assert!(!actions.is_empty(), "aucune action possible");
            // Toutes les actions proposées sont acceptées par le moteur.
            for &a in &actions {
                assert!(d.is_legal(a));
            }
            if d.phase() == Phase::Playing {
                // Le nombre total de cartes en main + jouées vaut toujours 32.
                let in_hands: u32 = (0..4).map(|s| d.hand(s).len()).sum();
                assert_eq!(in_hands + played.len(), 32);
            }
            let a = actions[rng.below(actions.len() as u64) as usize];
            if let Action::Play(c) = a {
                assert!(d.hand(seat).contains(c), "carte absente de la main");
                assert!(!played.contains(c), "carte jouée deux fois");
                played.insert(c);
                plays += 1;
            }
            d.apply(a).unwrap();
        }
        let o = d.outcome().unwrap().clone();
        if o.kind == OutcomeKind::Redeal {
            continue;
        }
        assert_eq!(plays, 32);
        assert_eq!(played, CardSet::FULL);
        assert_eq!(d.tricks().len(), 8);
        assert_eq!(o.card_points[0] + o.card_points[1], 162);
        assert_eq!(d.tricks_won()[0] + d.tricks_won()[1], 8);
        for s in 0..4 {
            assert!(d.hand(s).is_empty());
        }
        // Une seule équipe au plus a des annonces valides.
        assert!(o.declaration_points[0] == 0 || o.declaration_points[1] == 0);
    }
}

#[test]
fn parties_completes_jusqu_au_score_vise() {
    for seed in 0..50 {
        let mut agents: Vec<Box<dyn Agent>> = (0..4)
            .map(|i| Box::new(RandomAgent::new(seed * 10 + i)) as Box<dyn Agent>)
            .collect();
        let m = play_match(Rules::default(), &mut agents, seed);
        let w = m.winner().unwrap() as usize;
        assert!(m.scores()[w] >= Rules::default().target_score);
        assert!(m.scores()[w] > m.scores()[1 - w]);
    }
}

#[test]
fn meme_graine_meme_partie() {
    let run = || {
        let mut agents: Vec<Box<dyn Agent>> = (0..4)
            .map(|i| Box::new(RandomAgent::new(i)) as Box<dyn Agent>)
            .collect();
        play_match(Rules::default(), &mut agents, 99).scores()
    };
    assert_eq!(run(), run());
}
