//! Tests des coups autorisés (atout : ♥ ; la place 0 joue ; son partenaire est la place 2).

use belote_engine::legal::legal_cards;
use belote_engine::{next_seat, Card, CardSet, Rules, Suit, Trick};

const TRUMP: Suit = Suit::Hearts;

/// Construit un pli entamé par `leader` avec les cartes données, dans l'ordre de jeu.
fn trick(leader: u8, cards: &str) -> Trick {
    let mut t = Trick::new(leader);
    let mut seat = leader;
    for s in cards.split_whitespace() {
        t.cards.push((seat, Card::parse(s).unwrap()));
        seat = next_seat(seat);
    }
    t
}

fn legal(hand: &str, t: &Trick, rules: &Rules) -> CardSet {
    legal_cards(CardSet::parse(hand), t, TRUMP, 0, rules)
}

#[test]
fn on_entame_avec_n_importe_quelle_carte() {
    let r = Rules::default();
    let t = Trick::new(0);
    assert_eq!(legal("7♠ A♥ 10♦", &t, &r), CardSet::parse("7♠ A♥ 10♦"));
}

#[test]
fn on_doit_fournir() {
    let r = Rules::default();
    let t = trick(1, "R♠ 7♠ 8♠"); // places 1, 2, 3 ; c'est à la place 0
    assert_eq!(legal("A♠ 7♣ V♥", &t, &r), CardSet::parse("A♠"));
}

#[test]
fn atout_demande_il_faut_monter() {
    let r = Rules::default();
    let t = trick(3, "9♥"); // place 3 entame atout, c'est à la place 0
    assert_eq!(legal("V♥ 8♥ A♠", &t, &r), CardSet::parse("V♥"));
    // Impossible de monter : n'importe quel atout.
    assert_eq!(legal("D♥ 8♥ A♠", &t, &r), CardSet::parse("D♥ 8♥"));
}

#[test]
fn adversaire_maitre_il_faut_couper() {
    let r = Rules::default();
    let t = trick(3, "A♠"); // adversaire maître
    assert_eq!(legal("7♥ 10♦", &t, &r), CardSet::parse("7♥"));
}

#[test]
fn sans_atout_on_se_defausse() {
    let r = Rules::default();
    let t = trick(3, "A♠");
    assert_eq!(legal("7♣ 10♦", &t, &r), CardSet::parse("7♣ 10♦"));
}

#[test]
fn partenaire_maitre_on_n_est_pas_oblige_de_couper() {
    let r = Rules::default();
    let t = trick(2, "A♠ 7♠"); // partenaire (2) maître, adversaire (3) a fourni
    assert_eq!(legal("7♥ 10♦", &t, &r), CardSet::parse("7♥ 10♦"));
}

#[test]
fn variante_obligation_de_couper_partenaire_maitre() {
    let r = Rules {
        must_trump_when_partner_winning: true,
        ..Rules::default()
    };
    let t = trick(2, "A♠ 7♠");
    assert_eq!(legal("7♥ 10♦", &t, &r), CardSet::parse("7♥"));
}

#[test]
fn coupe_adverse_il_faut_surcouper() {
    let r = Rules::default();
    let t = trick(2, "7♠ 9♥"); // partenaire entame, l'adversaire coupe du 9
    assert_eq!(legal("V♥ 8♥ 10♦", &t, &r), CardSet::parse("V♥"));
}

#[test]
fn coupe_adverse_impossible_de_surcouper_il_faut_pisser() {
    let r = Rules::default();
    let t = trick(2, "7♠ 9♥");
    assert_eq!(legal("8♥ D♥ 10♦", &t, &r), CardSet::parse("8♥ D♥"));
    // Variante sans obligation de pisser : on peut aussi se défausser.
    let r2 = Rules {
        must_undertrump: false,
        ..Rules::default()
    };
    assert_eq!(legal("8♥ D♥ 10♦", &t, &r2), CardSet::parse("8♥ D♥ 10♦"));
}

#[test]
fn partenaire_a_coupe_et_est_maitre() {
    let r = Rules::default();
    // Places 1, 2, 3 : 7♠, le partenaire coupe 9♥, l'adversaire fournit 8♠.
    let t = trick(1, "7♠ 9♥ 8♠");
    // On peut se défausser, ou couper en montant (V♥). Sous-couper le partenaire (8♥)
    // n'est pas permis puisqu'on peut monter.
    assert_eq!(legal("V♥ 8♥ 10♦", &t, &r), CardSet::parse("V♥ 10♦"));
    // Sans atout plus fort, on peut se défausser ou sous-couper.
    assert_eq!(legal("8♥ 10♦", &t, &r), CardSet::parse("8♥ 10♦"));
}
