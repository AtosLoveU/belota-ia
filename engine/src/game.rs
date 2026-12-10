//! Une partie : une suite de donnes jusqu'à ce qu'une équipe atteigne le score visé.

use crate::rules::Rules;
use crate::scoring::{DealOutcome, OutcomeKind};
use crate::trick::next_seat;

#[derive(Clone, Debug)]
pub struct Match {
    rules: Rules,
    scores: [u32; 2],
    dealer: u8,
    /// Points en attente à cause d'un litige.
    litige_pot: u32,
    deals: Vec<DealOutcome>,
    winner: Option<u8>,
}

impl Match {
    pub fn new(rules: Rules, first_dealer: u8) -> Match {
        Match {
            rules,
            scores: [0, 0],
            dealer: first_dealer,
            litige_pot: 0,
            deals: Vec::new(),
            winner: None,
        }
    }

    pub fn scores(&self) -> [u32; 2] {
        self.scores
    }
    /// Le donneur de la prochaine donne.
    pub fn dealer(&self) -> u8 {
        self.dealer
    }
    pub fn litige_pot(&self) -> u32 {
        self.litige_pot
    }
    pub fn deals(&self) -> &[DealOutcome] {
        &self.deals
    }
    pub fn winner(&self) -> Option<u8> {
        self.winner
    }
    pub fn is_over(&self) -> bool {
        self.winner.is_some()
    }

    /// Enregistre le résultat d'une donne et passe la main au donneur suivant.
    pub fn record(&mut self, outcome: &DealOutcome) {
        assert!(!self.is_over(), "la partie est terminée");
        self.scores[0] += outcome.points[0];
        self.scores[1] += outcome.points[1];
        match outcome.kind {
            OutcomeKind::Redeal => {}
            OutcomeKind::Litige => self.litige_pot += outcome.litige_points,
            _ => {
                if let Some(w) = outcome.winning_team() {
                    self.scores[w as usize] += self.litige_pot;
                    self.litige_pot = 0;
                }
            }
        }
        self.deals.push(outcome.clone());
        self.dealer = next_seat(self.dealer);

        let target = self.rules.target_score;
        let [a, b] = self.scores;
        if (a >= target || b >= target) && a != b {
            self.winner = Some(if a > b { 0 } else { 1 });
        }
    }
}
