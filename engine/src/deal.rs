//! Une donne complète : distribution, prise, annonces, jeu des 8 plis, comptage.
//!
//! La donne est une « machine à états » : à chaque instant elle est dans une phase
//! (prise 1er tour, prise 2e tour, jeu, terminée), elle sait qui doit jouer et quelles
//! actions sont autorisées. On la fait avancer avec `apply(action)`.
//!
//! Déroulement (belote classique) :
//! 1. Le donneur distribue 3 puis 2 cartes à chacun, en commençant par le joueur
//!    suivant, puis retourne la carte suivante.
//! 2. 1er tour : chacun, à partir du joueur suivant le donneur, prend la couleur de la
//!    carte retournée ou passe.
//! 3. 2e tour (si tout le monde a passé) : chacun peut choisir une autre couleur ou
//!    passer. Si tout le monde passe encore : on redistribue.
//! 4. Le preneur reçoit la carte retournée + 2 cartes, les autres 3 cartes.
//! 5. Le joueur suivant le donneur entame. Pendant le 1er pli, chaque joueur qui a des
//!    annonces décide de les annoncer ou non avant de poser sa carte. Les annonces sont
//!    comparées à la fin du 1er pli.
//! 6. La belote-rebelote est annoncée automatiquement quand on joue le roi et la dame
//!    d'atout.

use crate::cards::{Card, CardSet, Rank, Suit};
use crate::declarations::{self, Declaration};
use crate::legal::legal_cards;
use crate::rng::shuffled_deck;
use crate::rules::{Rules, SequenceTie};
use crate::scoring::{score_deal, DealOutcome, ScoreInput};
use crate::trick::{next_seat, team_of, Trick};
use std::cmp::Ordering;
use std::fmt;

/// Une action d'un joueur.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    /// Passer (pendant la prise).
    Pass,
    /// 1er tour : prendre à la couleur de la carte retournée.
    Take,
    /// 2e tour : prendre en choisissant une autre couleur.
    TakeSuit(Suit),
    /// Pendant le 1er pli : annoncer (true) ou garder secrètes (false) ses annonces.
    Declare(bool),
    /// Jouer une carte.
    Play(Card),
}

/// Nombre total d'actions possibles (pour les réseaux de neurones : une sortie par action).
pub const NUM_ACTIONS: usize = 40;

impl Action {
    /// Numéro unique de l'action, de 0 à 39 :
    /// 0–31 = jouer la carte de cet identifiant, 32 = passer, 33 = prendre,
    /// 34–37 = prendre à la couleur 0–3, 38 = annoncer, 39 = ne pas annoncer.
    pub fn to_id(self) -> u8 {
        match self {
            Action::Play(c) => c.id(),
            Action::Pass => 32,
            Action::Take => 33,
            Action::TakeSuit(s) => 34 + s.index(),
            Action::Declare(true) => 38,
            Action::Declare(false) => 39,
        }
    }

    /// L'action correspondant à un numéro (None si le numéro est invalide).
    pub fn from_id(id: u8) -> Option<Action> {
        Some(match id {
            0..=31 => Action::Play(Card::from_id(id)),
            32 => Action::Pass,
            33 => Action::Take,
            34..=37 => Action::TakeSuit(Suit::from_index(id - 34)),
            38 => Action::Declare(true),
            39 => Action::Declare(false),
            _ => return None,
        })
    }
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Action::Pass => write!(f, "passe"),
            Action::Take => write!(f, "prend"),
            Action::TakeSuit(s) => write!(f, "prend à {}", s.french_name()),
            Action::Declare(true) => write!(f, "annonce"),
            Action::Declare(false) => write!(f, "n'annonce pas"),
            Action::Play(c) => write!(f, "joue {c}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Prise, tour 1 ou 2.
    Bidding { round: u8 },
    /// Jeu de la carte.
    Playing,
    /// Donne terminée (voir `outcome()`).
    Finished,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActionError {
    /// La donne est terminée.
    DealFinished,
    /// Cette action n'est pas autorisée maintenant.
    Illegal(Action),
}

#[derive(Clone, Debug)]
pub struct Deal {
    rules: Rules,
    dealer: u8,
    deck: Vec<Card>,
    hands: [CardSet; 4],
    starting_hands: [CardSet; 4],
    stock: Vec<Card>,
    turned: Option<Card>,
    phase: Phase,
    to_play: u8,
    passes: u8,
    taker: Option<u8>,
    trump: Option<Suit>,
    tricks: Vec<Trick>,
    current: Trick,
    declarations: [Vec<Declaration>; 4],
    announce: [Option<bool>; 4],
    declaration_team: Option<u8>,
    valid_declaration_points: [u32; 2],
    announced_declaration_points: [u32; 2],
    belote_holder: Option<u8>,
    belote_played: u8,
    card_points: [u32; 2],
    tricks_won: [u8; 2],
    history: Vec<(u8, Action)>,
    outcome: Option<DealOutcome>,
}

impl Deal {
    /// Nouvelle donne à partir d'un paquet dans un ordre donné.
    pub fn new(rules: Rules, dealer: u8, deck: Vec<Card>) -> Deal {
        assert!(dealer < 4);
        assert_eq!(deck.len(), 32, "le paquet doit contenir 32 cartes");
        assert_eq!(
            CardSet::from_cards(deck.iter().copied()),
            CardSet::FULL,
            "cartes en double"
        );

        let mut hands = [CardSet::EMPTY; 4];
        let mut idx = 0;
        // 3 cartes puis 2 cartes à chacun, en commençant après le donneur.
        for n in [3, 2] {
            let mut seat = next_seat(dealer);
            for _ in 0..4 {
                for _ in 0..n {
                    hands[seat as usize].insert(deck[idx]);
                    idx += 1;
                }
                seat = next_seat(seat);
            }
        }
        let turned = deck[idx];
        let stock = deck[idx + 1..].to_vec();

        Deal {
            rules,
            dealer,
            deck,
            hands,
            starting_hands: [CardSet::EMPTY; 4],
            stock,
            turned: Some(turned),
            phase: Phase::Bidding { round: 1 },
            to_play: next_seat(dealer),
            passes: 0,
            taker: None,
            trump: None,
            tricks: Vec::with_capacity(8),
            current: Trick::new(next_seat(dealer)),
            declarations: Default::default(),
            announce: [None; 4],
            declaration_team: None,
            valid_declaration_points: [0, 0],
            announced_declaration_points: [0, 0],
            belote_holder: None,
            belote_played: 0,
            card_points: [0, 0],
            tricks_won: [0, 0],
            history: Vec::new(),
            outcome: None,
        }
    }

    /// Nouvelle donne avec un paquet mélangé à partir d'une graine.
    pub fn from_seed(rules: Rules, dealer: u8, seed: u64) -> Deal {
        Deal::new(rules, dealer, shuffled_deck(seed))
    }

    /// Donne qui commence directement au jeu de la carte, avec des mains choisies.
    /// Sert aux tests, et plus tard aux IA qui simulent des répartitions possibles.
    pub fn from_hands(
        rules: Rules,
        dealer: u8,
        hands: [CardSet; 4],
        taker: u8,
        trump: Suit,
    ) -> Deal {
        let all = hands.iter().fold(CardSet::EMPTY, |a, &h| a.union(h));
        assert_eq!(
            all,
            CardSet::FULL,
            "les mains doivent contenir les 32 cartes"
        );
        assert!(
            hands.iter().all(|h| h.len() == 8),
            "chaque main doit avoir 8 cartes"
        );
        let mut d = Deal::new(rules, dealer, Card::all().collect());
        d.deck = Vec::new();
        d.hands = hands;
        d.stock.clear();
        d.turned = None;
        d.taker = Some(taker);
        d.trump = Some(trump);
        d.start_play();
        d
    }

    /// Une donne « imaginée » au début du jeu de la carte, avec les informations publiques de la
    /// vraie donne (carte retournée, enchères) : utilisée par la recherche (hybrid.rs) pour
    /// rejouer la partie dans un monde imaginé, avec les mêmes observations que la vraie.
    pub fn from_public_start(
        rules: Rules,
        dealer: u8,
        hands: [CardSet; 4],
        turned: Option<Card>,
        bids: &[(u8, Action)],
        taker: u8,
        trump: Suit,
    ) -> Deal {
        let mut d = Deal::from_hands(rules, dealer, hands, taker, trump);
        d.turned = turned;
        d.history = bids.to_vec();
        d
    }

    // ------------------------------------------------------------------ lecture

    pub fn rules(&self) -> &Rules {
        &self.rules
    }
    pub fn dealer(&self) -> u8 {
        self.dealer
    }
    pub fn deck(&self) -> &[Card] {
        &self.deck
    }
    pub fn phase(&self) -> Phase {
        self.phase
    }
    pub fn is_finished(&self) -> bool {
        self.phase == Phase::Finished
    }
    /// La place qui doit jouer (aucune si la donne est terminée).
    pub fn current_player(&self) -> Option<u8> {
        (self.phase != Phase::Finished).then_some(self.to_play)
    }
    pub fn hand(&self, seat: u8) -> CardSet {
        self.hands[seat as usize]
    }
    /// Les mains au début du jeu de la carte (après la distribution complète).
    pub fn starting_hands(&self) -> [CardSet; 4] {
        self.starting_hands
    }
    pub fn turned_card(&self) -> Option<Card> {
        self.turned
    }
    pub fn taker(&self) -> Option<u8> {
        self.taker
    }
    pub fn trump(&self) -> Option<Suit> {
        self.trump
    }
    pub fn tricks(&self) -> &[Trick] {
        &self.tricks
    }
    pub fn current_trick(&self) -> &Trick {
        &self.current
    }
    pub fn history(&self) -> &[(u8, Action)] {
        &self.history
    }
    pub fn outcome(&self) -> Option<&DealOutcome> {
        self.outcome.as_ref()
    }
    /// Les annonces qu'un joueur peut faire (vide s'il n'en a pas).
    pub fn declarations_of(&self, seat: u8) -> &[Declaration] {
        &self.declarations[seat as usize]
    }
    /// Le choix d'annonce d'un joueur (None = pas encore décidé ou rien à annoncer).
    pub fn announce_choice(&self, seat: u8) -> Option<bool> {
        self.announce[seat as usize]
    }
    /// L'équipe dont les annonces sont valides (connue après le 1er pli).
    pub fn declaration_team(&self) -> Option<u8> {
        self.declaration_team
    }
    pub fn belote_holder(&self) -> Option<u8> {
        self.belote_holder
    }
    /// Nombre de cartes de la belote déjà jouées (1 = « belote », 2 = « rebelote »).
    pub fn belote_played(&self) -> u8 {
        self.belote_played
    }
    pub fn card_points(&self) -> [u32; 2] {
        self.card_points
    }
    pub fn tricks_won(&self) -> [u8; 2] {
        self.tricks_won
    }

    /// Le joueur `seat` doit-il d'abord décider s'il annonce ?
    fn needs_declaration_choice(&self, seat: u8) -> bool {
        self.phase == Phase::Playing
            && self.tricks.is_empty()
            && self.announce[seat as usize].is_none()
            && !self.declarations[seat as usize].is_empty()
    }

    /// Les actions autorisées pour le joueur qui doit jouer.
    pub fn legal_actions(&self) -> Vec<Action> {
        match self.phase {
            Phase::Finished => Vec::new(),
            Phase::Bidding { round: 1 } => vec![Action::Take, Action::Pass],
            Phase::Bidding { .. } => {
                let turned_suit = self.turned.expect("carte retournée").suit();
                let mut v: Vec<Action> = Suit::ALL
                    .iter()
                    .filter(|&&s| s != turned_suit)
                    .map(|&s| Action::TakeSuit(s))
                    .collect();
                v.push(Action::Pass);
                v
            }
            Phase::Playing => {
                if self.needs_declaration_choice(self.to_play) {
                    vec![Action::Declare(true), Action::Declare(false)]
                } else {
                    self.legal_cards().iter().map(Action::Play).collect()
                }
            }
        }
    }

    /// Les cartes jouables par le joueur qui doit jouer.
    pub fn legal_cards(&self) -> CardSet {
        if self.phase != Phase::Playing {
            return CardSet::EMPTY;
        }
        legal_cards(
            self.hands[self.to_play as usize],
            &self.current,
            self.trump.expect("atout"),
            self.to_play,
            &self.rules,
        )
    }

    pub fn is_legal(&self, action: Action) -> bool {
        match (self.phase, action) {
            (Phase::Playing, Action::Play(c)) => {
                !self.needs_declaration_choice(self.to_play) && self.legal_cards().contains(c)
            }
            _ => self.legal_actions().contains(&action),
        }
    }

    // --------------------------------------------------------------- évolution

    /// Applique l'action du joueur qui doit jouer.
    pub fn apply(&mut self, action: Action) -> Result<(), ActionError> {
        if self.phase == Phase::Finished {
            return Err(ActionError::DealFinished);
        }
        if !self.is_legal(action) {
            return Err(ActionError::Illegal(action));
        }
        let seat = self.to_play;
        self.history.push((seat, action));
        match action {
            Action::Pass => {
                self.passes += 1;
                self.to_play = next_seat(seat);
                if self.passes == 4 {
                    self.passes = 0;
                    if self.phase == (Phase::Bidding { round: 1 }) {
                        self.phase = Phase::Bidding { round: 2 };
                    } else {
                        self.phase = Phase::Finished;
                        self.outcome = Some(DealOutcome::redeal());
                    }
                }
            }
            Action::Take => {
                let suit = self.turned.expect("carte retournée").suit();
                self.take(seat, suit);
            }
            Action::TakeSuit(suit) => self.take(seat, suit),
            Action::Declare(yes) => {
                self.announce[seat as usize] = Some(yes);
            }
            Action::Play(card) => self.play_card(seat, card),
        }
        Ok(())
    }

    fn take(&mut self, seat: u8, suit: Suit) {
        self.taker = Some(seat);
        self.trump = Some(suit);
        // Le preneur reçoit la carte retournée puis 2 cartes ; les autres 3 cartes.
        self.hands[seat as usize].insert(self.turned.expect("carte retournée"));
        let mut idx = 0;
        let mut s = next_seat(self.dealer);
        for _ in 0..4 {
            let n = if s == seat { 2 } else { 3 };
            for _ in 0..n {
                self.hands[s as usize].insert(self.stock[idx]);
                idx += 1;
            }
            s = next_seat(s);
        }
        self.stock.clear();
        self.start_play();
    }

    fn start_play(&mut self) {
        let trump = self.trump.expect("atout");
        self.phase = Phase::Playing;
        self.to_play = next_seat(self.dealer);
        self.current = Trick::new(self.to_play);
        self.starting_hands = self.hands;
        for seat in 0..4 {
            self.declarations[seat] = if self.rules.declarations_enabled {
                declarations::best_declarations(self.hands[seat], trump)
            } else {
                Vec::new()
            };
        }
        let king = Card::new(Rank::King, trump);
        let queen = Card::new(Rank::Queen, trump);
        self.belote_holder = (0..4u8).find(|&s| {
            self.hands[s as usize].contains(king) && self.hands[s as usize].contains(queen)
        });
    }

    fn play_card(&mut self, seat: u8, card: Card) {
        let trump = self.trump.expect("atout");
        self.hands[seat as usize].remove(card);
        if Some(seat) == self.belote_holder
            && card.suit() == trump
            && matches!(card.rank(), Rank::King | Rank::Queen)
        {
            self.belote_played += 1;
        }
        self.current.cards.push((seat, card));

        if !self.current.is_complete() {
            self.to_play = next_seat(seat);
            return;
        }

        // Pli terminé
        let (winner, _) = self.current.winner(trump).expect("pli complet");
        let team = team_of(winner) as usize;
        self.card_points[team] += self.current.points(trump);
        self.tricks_won[team] += 1;
        let done = std::mem::replace(&mut self.current, Trick::new(winner));
        self.tricks.push(done);

        if self.tricks.len() == 1 {
            self.resolve_declarations();
        }
        if self.tricks.len() == 8 {
            self.card_points[team] += 10; // 10 de der
            self.finish();
        } else {
            self.to_play = winner;
        }
    }

    /// Compare les annonces à la fin du 1er pli.
    fn resolve_declarations(&mut self) {
        let trump = self.trump.expect("atout");
        let mut best: Option<(u8, Declaration)> = None;
        let mut tie_between_teams = false;
        // Ordre de jeu à partir du joueur qui suit le donneur.
        for k in 1..=4u8 {
            let seat = (self.dealer + k) % 4;
            if self.announce[seat as usize] != Some(true) {
                continue;
            }
            let decls = &self.declarations[seat as usize];
            self.announced_declaration_points[team_of(seat) as usize] +=
                decls.iter().map(|d| d.points()).sum::<u32>();
            let Some(strongest) = declarations::strongest(decls, trump) else {
                continue;
            };
            match &best {
                None => best = Some((seat, strongest.clone())),
                Some((bseat, bdecl)) => match declarations::compare(strongest, bdecl, trump) {
                    Ordering::Greater => {
                        best = Some((seat, strongest.clone()));
                        tie_between_teams = false;
                    }
                    Ordering::Equal if team_of(seat) != team_of(*bseat) => {
                        tie_between_teams = true; // le premier dans l'ordre reste devant
                    }
                    _ => {}
                },
            }
        }
        let Some((seat, _)) = best else { return };
        if tie_between_teams && self.rules.sequence_tie == SequenceTie::NobodyScores {
            return;
        }
        let team = team_of(seat);
        self.declaration_team = Some(team);
        self.valid_declaration_points[team as usize] =
            self.announced_declaration_points[team as usize];
    }

    fn finish(&mut self) {
        let mut belote = [0u32; 2];
        if let Some(h) = self.belote_holder {
            belote[team_of(h) as usize] = 20;
        }
        let input = ScoreInput {
            taker_team: team_of(self.taker.expect("preneur")),
            card_points: self.card_points,
            tricks_won: self.tricks_won,
            valid_declarations: self.valid_declaration_points,
            announced_declarations: self.announced_declaration_points,
            belote,
        };
        self.outcome = Some(score_deal(&self.rules, &input));
        self.phase = Phase::Finished;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeros_d_actions_aller_retour() {
        for id in 0..NUM_ACTIONS as u8 {
            assert_eq!(Action::from_id(id).unwrap().to_id(), id);
        }
        assert!(Action::from_id(40).is_none());
    }
}
