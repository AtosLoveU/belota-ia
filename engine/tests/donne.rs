//! Tests d'une donne complète : distribution, prise, annonces, belote, partie.

use belote_engine::scoring::OutcomeKind;
use belote_engine::{
    play_deal, Action, ActionError, Agent, Card, CardSet, Deal, Match, Phase, RandomAgent, Rules,
    Suit,
};

fn c(s: &str) -> Card {
    Card::parse(s).unwrap()
}

/// Joue la première action autorisée jusqu'à la fin, en annonçant toujours.
fn play_out_first_legal(d: &mut Deal) {
    while !d.is_finished() {
        let actions = d.legal_actions();
        let a = if actions.contains(&Action::Declare(true)) {
            Action::Declare(true)
        } else {
            actions[0]
        };
        d.apply(a).unwrap();
    }
}

#[test]
fn distribution_et_prise_au_premier_tour() {
    // Paquet non mélangé : identifiants 0..31. Donneur : place 3.
    let deck: Vec<Card> = Card::all().collect();
    let mut d = Deal::new(Rules::default(), 3, deck.clone());
    // 3 cartes puis 2 cartes à chacun, en commençant par la place 0.
    assert_eq!(
        d.hand(0),
        CardSet::from_cards([deck[0], deck[1], deck[2], deck[12], deck[13]])
    );
    assert_eq!(d.hand(3).len(), 5);
    let turned = d.turned_card().unwrap();
    assert_eq!(turned, deck[20]);
    assert_eq!(d.current_player(), Some(0));

    d.apply(Action::Pass).unwrap();
    d.apply(Action::Take).unwrap(); // la place 1 prend
    assert_eq!(d.taker(), Some(1));
    assert_eq!(d.trump(), Some(turned.suit()));
    assert_eq!(d.phase(), Phase::Playing);
    for s in 0..4 {
        assert_eq!(d.hand(s).len(), 8, "place {s}");
    }
    assert!(d.hand(1).contains(turned));
    // Le preneur reçoit 2 cartes du talon, les autres 3 (en commençant par la place 0).
    assert!(d.hand(0).contains(deck[21]) && d.hand(0).contains(deck[23]));
    assert!(d.hand(1).contains(deck[24]) && d.hand(1).contains(deck[25]));
    assert!(d.hand(3).contains(deck[31]));
    // La place qui suit le donneur entame toujours.
    assert_eq!(d.current_player(), Some(0));
}

#[test]
fn deuxieme_tour_et_redistribution() {
    let mut d = Deal::from_seed(Rules::default(), 0, 7);
    let turned_suit = d.turned_card().unwrap().suit();
    for _ in 0..4 {
        d.apply(Action::Pass).unwrap();
    }
    assert_eq!(d.phase(), Phase::Bidding { round: 2 });
    // Impossible de choisir la couleur retournée au 2e tour.
    assert_eq!(
        d.apply(Action::TakeSuit(turned_suit)),
        Err(ActionError::Illegal(Action::TakeSuit(turned_suit)))
    );
    for _ in 0..4 {
        d.apply(Action::Pass).unwrap();
    }
    assert!(d.is_finished());
    assert_eq!(d.outcome().unwrap().kind, OutcomeKind::Redeal);
}

/// Mains construites pour tester les annonces (atout ♣, donneur 3, preneur 0) :
/// - place 1 : tierce 9-10-V♠ ;
/// - place 2 : tierce D-R-A♠ (la plus haute) ;
/// - place 3 : tierce 10-V-D♣ (à l'atout mais moins haute).
fn mains_annonces() -> [CardSet; 4] {
    [
        CardSet::parse("7♠ 8♠ 10♦ D♦ 7♣ 9♣ 8♥ 10♥"),
        CardSet::parse("9♠ 10♠ V♠ A♦ 8♦ R♣ 7♥ D♥"),
        CardSet::parse("D♠ R♠ A♠ 7♦ 9♦ 9♥ V♥ 8♣"),
        CardSet::parse("V♦ R♦ R♥ A♥ 10♣ V♣ D♣ A♣"),
    ]
}

#[test]
fn la_plus_haute_annonce_l_emporte() {
    let mut d = Deal::from_hands(Rules::default(), 3, mains_annonces(), 0, Suit::Clubs);
    assert!(d.declarations_of(0).is_empty());
    assert_eq!(d.declarations_of(3).len(), 1);
    // La place 0 n'a rien à annoncer : elle joue directement.
    assert!(matches!(d.legal_actions()[0], Action::Play(_)));
    // Premier pli : tout le monde annonce.
    for _ in 0..4 {
        let actions = d.legal_actions();
        if actions.contains(&Action::Declare(true)) {
            d.apply(Action::Declare(true)).unwrap();
        }
        let a = d.legal_actions()[0];
        d.apply(a).unwrap();
    }
    assert_eq!(d.tricks().len(), 1);
    // La tierce à l'As de la place 2 bat la tierce à l'atout (moins haute) de la place 3.
    assert_eq!(d.declaration_team(), Some(0));
    let obs = d.observation(1);
    assert_eq!(obs.revealed.len(), 1);
    assert_eq!(obs.revealed[0].0, 2);

    play_out_first_legal(&mut d);
    let o = d.outcome().unwrap();
    assert_eq!(o.declaration_points, [20, 0]);
    assert_eq!(o.card_points[0] + o.card_points[1], 162);
}

#[test]
fn ne_pas_annoncer_ne_rapporte_rien() {
    let mut d = Deal::from_hands(Rules::default(), 3, mains_annonces(), 0, Suit::Clubs);
    while !d.is_finished() {
        let actions = d.legal_actions();
        let a = if actions.contains(&Action::Declare(false)) {
            Action::Declare(false)
        } else {
            actions[0]
        };
        d.apply(a).unwrap();
    }
    assert_eq!(d.declaration_team(), None);
    assert_eq!(d.outcome().unwrap().declaration_points, [0, 0]);
}

#[test]
fn belote_rebelote() {
    // La place 1 a R♣ et D♣ (atout ♣).
    let hands = [
        CardSet::parse("7♠ 8♠ 10♦ D♦ 7♣ 9♣ 8♥ 10♥"),
        CardSet::parse("9♠ 10♠ V♠ A♦ 8♦ R♣ D♣ D♥"),
        CardSet::parse("D♠ R♠ A♠ 7♦ 9♦ 9♥ V♥ 8♣"),
        CardSet::parse("V♦ R♦ R♥ A♥ 10♣ V♣ 7♥ A♣"),
    ];
    let mut d = Deal::from_hands(Rules::default(), 3, hands, 0, Suit::Clubs);
    assert_eq!(d.belote_holder(), Some(1));
    play_out_first_legal(&mut d);
    assert_eq!(d.belote_played(), 2);
    assert_eq!(d.outcome().unwrap().belote_points, [0, 20]);
}

#[test]
fn une_action_illegale_est_refusee() {
    let mut d = Deal::from_hands(Rules::default(), 3, mains_annonces(), 0, Suit::Clubs);
    // La place 0 ne possède pas l'As de pique.
    assert_eq!(
        d.apply(Action::Play(c("A♠"))),
        Err(ActionError::Illegal(Action::Play(c("A♠"))))
    );
    assert_eq!(
        d.apply(Action::Pass),
        Err(ActionError::Illegal(Action::Pass))
    );
}

#[test]
fn le_litige_va_au_gagnant_de_la_donne_suivante() {
    use belote_engine::scoring::{score_deal, ScoreInput};
    let r = Rules::default();
    let litige = score_deal(
        &r,
        &ScoreInput {
            taker_team: 0,
            card_points: [81, 81],
            tricks_won: [4, 4],
            valid_declarations: [0, 0],
            announced_declarations: [0, 0],
            belote: [0, 0],
        },
    );
    let made = score_deal(
        &r,
        &ScoreInput {
            taker_team: 1,
            card_points: [60, 102],
            tricks_won: [3, 5],
            valid_declarations: [0, 0],
            announced_declarations: [0, 0],
            belote: [0, 0],
        },
    );
    let mut m = Match::new(r, 0);
    m.record(&litige);
    assert_eq!(m.scores(), [0, 81]);
    assert_eq!(m.litige_pot(), 81);
    m.record(&made);
    assert_eq!(m.scores(), [60, 81 + 102 + 81]);
    assert_eq!(m.litige_pot(), 0);
    assert_eq!(m.dealer(), 2);
}

#[test]
fn un_bot_ne_voit_pas_les_mains_des_autres() {
    let d = Deal::from_hands(Rules::default(), 3, mains_annonces(), 0, Suit::Clubs);
    let obs = d.observation(1);
    assert_eq!(obs.hand, d.hand(1));
    assert!(obs.legal_actions.is_empty()); // ce n'est pas son tour
}

#[test]
fn partie_complete_entre_bots_aleatoires() {
    let mut agents: Vec<Box<dyn Agent>> = (0..4)
        .map(|i| Box::new(RandomAgent::new(i)) as Box<dyn Agent>)
        .collect();
    let mut deal = Deal::from_seed(Rules::default(), 0, 1);
    let o = play_deal(&mut deal, &mut agents);
    assert!(deal.is_finished());
    let _ = o;
}
