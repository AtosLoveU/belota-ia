//! L'interface commune à tous les joueurs (humains, bots, IA).
//!
//! Un `Agent` reçoit une `Observation` (ce que son joueur voit) et renvoie une action
//! autorisée. Tous les bots du projet respecteront ce contrat, ce qui permet de les
//! mélanger librement autour d'une table.

use crate::deal::{Action, Deal};
use crate::game::Match;
use crate::observation::Observation;
use crate::rng::Rng;
use crate::rules::Rules;
use crate::scoring::DealOutcome;

pub trait Agent {
    /// Choisit une action parmi `obs.legal_actions`.
    fn choose(&mut self, obs: &Observation) -> Action;

    fn name(&self) -> String {
        "agent".to_string()
    }
}

/// Le bot le plus simple : il joue une action autorisée au hasard.
/// Il sert de point de comparaison et à tester le moteur.
pub struct RandomAgent {
    rng: Rng,
}

impl RandomAgent {
    pub fn new(seed: u64) -> RandomAgent {
        RandomAgent {
            rng: Rng::new(seed),
        }
    }
}

impl Agent for RandomAgent {
    fn choose(&mut self, obs: &Observation) -> Action {
        let n = obs.legal_actions.len() as u64;
        obs.legal_actions[self.rng.below(n) as usize]
    }

    fn name(&self) -> String {
        "aléatoire".to_string()
    }
}

/// Joue une donne jusqu'au bout avec 4 agents (un par place).
pub fn play_deal(deal: &mut Deal, agents: &mut [Box<dyn Agent>]) -> DealOutcome {
    assert_eq!(agents.len(), 4, "il faut 4 joueurs");
    while let Some(seat) = deal.current_player() {
        let obs = deal.observation(seat);
        let action = agents[seat as usize].choose(&obs);
        deal.apply(action).unwrap_or_else(|e| {
            panic!(
                "action illégale de {} : {e:?}",
                agents[seat as usize].name()
            )
        });
    }
    deal.outcome().expect("donne terminée").clone()
}

/// Joue une partie complète (jusqu'à 501 points par défaut).
/// La graine `seed` détermine tous les paquets successifs.
pub fn play_match(rules: Rules, agents: &mut [Box<dyn Agent>], seed: u64) -> Match {
    let mut m = Match::new(rules.clone(), 0);
    let mut rng = Rng::new(seed);
    while !m.is_over() {
        let mut deal = Deal::from_seed(rules.clone(), m.dealer(), rng.next_u64());
        let outcome = play_deal(&mut deal, agents);
        m.record(&outcome);
        assert!(m.deals().len() < 10_000, "partie anormalement longue");
    }
    m
}
