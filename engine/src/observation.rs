//! Ce qu'un joueur voit de la donne.
//!
//! C'est la seule chose que reçoit un bot pour décider : sa main et les informations
//! publiques. Il ne voit jamais les mains des autres, ce qui l'empêche de tricher,
//! même par erreur de programmation.

use crate::cards::{Card, CardSet, Suit};
use crate::deal::{Action, Deal, Phase};
use crate::declarations::{Declaration, DeclarationKind};
use crate::trick::{team_of, Trick};

#[derive(Clone, Debug)]
pub struct Observation {
    /// Ma place (0 à 3).
    pub seat: u8,
    pub dealer: u8,
    pub phase: Phase,
    /// Qui doit jouer.
    pub to_play: Option<u8>,
    /// Ma main.
    pub hand: CardSet,
    /// La carte retournée (visible de tous).
    pub turned: Option<Card>,
    /// Les décisions de prise, dans l'ordre : (place, action).
    pub bids: Vec<(u8, Action)>,
    pub taker: Option<u8>,
    pub trump: Option<Suit>,
    /// Les plis terminés.
    pub tricks: Vec<Trick>,
    /// Le pli en cours.
    pub current_trick: Trick,
    /// Ce que chaque joueur a annoncé (le type seulement, ex. « tierce »).
    pub announced: [Vec<DeclarationKind>; 4],
    /// Les annonces dévoilées après le 1er pli (celles de l'équipe gagnante).
    pub revealed: Vec<(u8, Declaration)>,
    /// La place qui a dit « belote », et le nombre de cartes de la belote jouées.
    pub belote: Option<(u8, u8)>,
    /// Mes annonces possibles.
    pub my_declarations: Vec<Declaration>,
    /// Les actions que je peux faire (vide si ce n'est pas mon tour).
    pub legal_actions: Vec<Action>,
}

impl Deal {
    /// Ce que voit le joueur `seat`.
    pub fn observation(&self, seat: u8) -> Observation {
        let bids = self
            .history()
            .iter()
            .filter(|(_, a)| matches!(a, Action::Pass | Action::Take | Action::TakeSuit(_)))
            .copied()
            .collect();

        let mut announced: [Vec<DeclarationKind>; 4] = Default::default();
        for s in 0..4u8 {
            if self.announce_choice(s) == Some(true) {
                announced[s as usize] = self.declarations_of(s).iter().map(|d| d.kind).collect();
            }
        }

        let mut revealed = Vec::new();
        if let Some(team) = self.declaration_team() {
            for s in 0..4u8 {
                if team_of(s) == team && self.announce_choice(s) == Some(true) {
                    for d in self.declarations_of(s) {
                        revealed.push((s, d.clone()));
                    }
                }
            }
        }

        let belote = match (self.belote_holder(), self.belote_played()) {
            (Some(h), n) if n > 0 => Some((h, n)),
            _ => None,
        };

        let my_turn = self.current_player() == Some(seat);
        Observation {
            seat,
            dealer: self.dealer(),
            phase: self.phase(),
            to_play: self.current_player(),
            hand: self.hand(seat),
            turned: self.turned_card(),
            bids,
            taker: self.taker(),
            trump: self.trump(),
            tricks: self.tricks().to_vec(),
            current_trick: self.current_trick().clone(),
            announced,
            revealed,
            belote,
            my_declarations: if self.phase() == Phase::Playing || self.phase() == Phase::Finished {
                self.declarations_of(seat).to_vec()
            } else {
                Vec::new()
            },
            legal_actions: if my_turn {
                self.legal_actions()
            } else {
                Vec::new()
            },
        }
    }
}
