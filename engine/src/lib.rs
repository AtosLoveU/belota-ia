//! # belote_engine
//!
//! Moteur de règles de la belote classique avec annonces.
//!
//! Le moteur ne « réfléchit » pas : il arbitre. Il distribue, dit quelles actions
//! sont autorisées, fait avancer la donne et compte les points. Les bots (IA) sont
//! construits au-dessus, via l'interface [`Agent`].
//!
//! Organisation :
//! - [`cards`] : cartes, couleurs, hauteurs, ensembles de cartes ;
//! - [`rules`] : options de règles ;
//! - [`trick`] : plis (qui est maître, points) ;
//! - [`legal`] : coups autorisés ;
//! - [`declarations`] : annonces ;
//! - [`scoring`] : comptage d'une donne ;
//! - [`deal`] : une donne complète (machine à états) ;
//! - [`observation`] : ce que voit un joueur ;
//! - [`game`] : une partie jusqu'au score visé (501 par défaut) ;
//! - [`agent`] : interface des joueurs et bot aléatoire ;
//! - [`rng`] : hasard reproductible.

pub mod agent;
pub mod cards;
pub mod deal;
pub mod declarations;
pub mod features;
pub mod game;
pub mod heuristic;
pub mod hybrid;
pub mod legal;
pub mod nn;
pub mod observation;
pub mod pimc;
pub mod rng;
pub mod rules;
pub mod scoring;
pub mod solver;
pub mod trick;

pub use agent::{play_deal, play_match, Agent, RandomAgent};
pub use cards::{Card, CardSet, Rank, Suit};
pub use deal::{Action, ActionError, Deal, Phase, NUM_ACTIONS};
pub use declarations::{Declaration, DeclarationKind};
pub use game::Match;
pub use observation::Observation;
pub use rng::Rng;
pub use rules::{Rules, SequenceTie};
pub use scoring::{DealOutcome, OutcomeKind};
pub use trick::{next_seat, partner_of, team_of, Trick};
