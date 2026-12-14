//! Transformer une observation en une liste de nombres, l'entrée du réseau de neurones.
//!
//! Un réseau de neurones ne comprend que des nombres. On décrit donc ce que voit le joueur
//! par un vecteur de `FEATURE_SIZE` nombres (souvent 0 ou 1 : « cette carte est dans ma main »,
//! « ce joueur a coupé à pique »…).
//!
//! Deux astuces pour faciliter l'apprentissage :
//! - **places relatives** : les joueurs sont décrits par rapport à moi (moi, à ma droite, mon
//!   partenaire, à ma gauche), pas par leur numéro de place ;
//! - **couleurs canoniques** : la couleur d'atout (ou la couleur retournée pendant la prise)
//!   devient toujours la couleur n° 0, les autres gardent leur ordre. Ainsi, « jouer le valet
//!   d'atout » est le même apprentissage que l'atout soit cœur ou pique. Les actions sont
//!   traduites de la même façon (voir `canonical_action`).

use crate::cards::{Card, CardSet, Rank, Suit};
use crate::deal::{Action, Phase};
use crate::declarations::DeclarationKind;
use crate::observation::Observation;
use crate::pimc::{infer, PimcInput};
use crate::rules::Rules;
use crate::trick::team_of;

pub const FEATURE_SIZE: usize = 484;

/// Entrées « dérivées » (46 nombres), ajoutées après les 484 pour les réseaux qui les
/// utilisent (voir `encode_derived`). Le réseau pourrait les calculer lui-même, mais on les lui
/// donne toutes prêtes : cela l'aide à apprendre (GUIDE 6.11 et 6.15).
pub const DERIVED_SIZE: usize = 46;

/// perm[couleur réelle] = couleur canonique.
pub type SuitPerm = [u8; 4];

/// La couleur qui devient la couleur n° 0 : l'atout, ou la couleur retournée pendant la prise.
pub fn suit_perm(obs: &Observation) -> SuitPerm {
    let first = obs
        .trump
        .or(obs.turned.map(|c| c.suit()))
        .unwrap_or(Suit::Spades);
    let mut perm = [0u8; 4];
    let mut next = 1;
    for s in Suit::ALL {
        if s == first {
            perm[s.index() as usize] = 0;
        } else {
            perm[s.index() as usize] = next;
            next += 1;
        }
    }
    perm
}

pub fn canonical_card(c: Card, perm: &SuitPerm) -> usize {
    perm[c.suit().index() as usize] as usize * 8 + c.rank().index() as usize
}

/// Numéro d'action « canonique » (couleurs renumérotées).
pub fn canonical_action(a: Action, perm: &SuitPerm) -> u8 {
    match a {
        Action::Play(c) => canonical_card(c, perm) as u8,
        Action::TakeSuit(s) => 34 + perm[s.index() as usize],
        other => other.to_id(),
    }
}

/// Inverse de `canonical_action`.
pub fn action_from_canonical(id: u8, perm: &SuitPerm) -> Option<Action> {
    let real_suit = |canon: u8| {
        Suit::ALL
            .into_iter()
            .find(|s| perm[s.index() as usize] == canon)
    };
    Some(match id {
        0..=31 => Action::Play(Card::new(Rank::from_index(id % 8), real_suit(id / 8)?)),
        34..=37 => Action::TakeSuit(real_suit(id - 34)?),
        _ => Action::from_id(id)?,
    })
}

struct Writer {
    v: Vec<f32>,
}

impl Writer {
    fn block(&mut self, n: usize) -> usize {
        let start = self.v.len();
        self.v.resize(start + n, 0.0);
        start
    }
}

/// Encode l'observation. Renvoie le vecteur et la permutation de couleurs utilisée.
pub fn encode(obs: &Observation) -> (Vec<f32>, SuitPerm) {
    let perm = suit_perm(obs);
    let me = obs.seat;
    let rel = |s: u8| ((s + 4 - me) % 4) as usize;
    let cc = |c: Card| canonical_card(c, &perm);
    let mut w = Writer {
        v: Vec::with_capacity(FEATURE_SIZE),
    };

    // A. Ma main (32)
    let a = w.block(32);
    for c in obs.hand.iter() {
        w.v[a + cc(c)] = 1.0;
    }
    // B. Cartes jouées dans les plis terminés, par joueur relatif (4 × 32)
    let b = w.block(128);
    let mut played = CardSet::EMPTY;
    for t in &obs.tricks {
        for &(s, c) in &t.cards {
            w.v[b + rel(s) * 32 + cc(c)] = 1.0;
            played.insert(c);
        }
    }
    // C. Pli en cours, par joueur relatif (4 × 32)
    let cblk = w.block(128);
    for &(s, c) in &obs.current_trick.cards {
        w.v[cblk + rel(s) * 32 + cc(c)] = 1.0;
        played.insert(c);
    }
    // D. Cartes connues chez les autres (3 × 32) : annonces dévoilées, carte retournée, belote
    let d = w.block(96);
    let mut known = [CardSet::EMPTY; 4];
    for (s, decl) in &obs.revealed {
        if *s != me {
            known[*s as usize] = known[*s as usize].union(decl.cards.minus(played));
        }
    }
    if let (Some(t), Some(taker)) = (obs.turned, obs.taker) {
        if taker != me && !played.contains(t) {
            known[taker as usize].insert(t);
        }
    }
    if let (Some((s, 1)), Some(trump)) = (obs.belote, obs.trump) {
        if s != me {
            for r in [Rank::King, Rank::Queen] {
                let c = Card::new(r, trump);
                if !played.contains(c) {
                    known[s as usize].insert(c);
                }
            }
        }
    }
    for s in 0..4u8 {
        if s != me {
            for c in known[s as usize].iter() {
                w.v[d + (rel(s) - 1) * 32 + cc(c)] = 1.0;
            }
        }
    }
    // E. Carte retournée (32)
    let e = w.block(32);
    if let Some(t) = obs.turned {
        w.v[e + cc(t)] = 1.0;
    }
    // F. Phase (3)
    let f = w.block(3);
    match obs.phase {
        Phase::Bidding { round: 1 } => w.v[f] = 1.0,
        Phase::Bidding { .. } => w.v[f + 1] = 1.0,
        _ => w.v[f + 2] = 1.0,
    }
    // G. Donneur, preneur, joueur qui a entamé le pli en cours (3 × 4)
    let g = w.block(12);
    w.v[g + rel(obs.dealer)] = 1.0;
    if let Some(t) = obs.taker {
        w.v[g + 4 + rel(t)] = 1.0;
    }
    w.v[g + 8 + rel(obs.current_trick.leader)] = 1.0;
    // H. Passes au 1er et au 2e tour de prise (2 × 4)
    let h = w.block(8);
    for (i, &(s, a)) in obs.bids.iter().enumerate() {
        if a == Action::Pass {
            w.v[h + if i < 4 { 0 } else { 4 } + rel(s)] = 1.0;
        }
    }
    // I. Annonces faites, par joueur relatif et par type (4 × 4)
    let ib = w.block(16);
    for s in 0..4u8 {
        for k in &obs.announced[s as usize] {
            let kind = match k {
                DeclarationKind::Tierce => 0,
                DeclarationKind::Cinquante => 1,
                DeclarationKind::Cent => 2,
                DeclarationKind::Carre(_) => 3,
            };
            w.v[ib + rel(s) * 4 + kind] += 1.0;
        }
    }
    // J. Belote annoncée (4 + 1)
    let j = w.block(5);
    if let Some((s, n)) = obs.belote {
        w.v[j + rel(s)] = 1.0;
        w.v[j + 4] = n as f32 / 2.0;
    }
    // K. Mes annonces (2)
    let k = w.block(2);
    let my_pts: u32 = obs.my_declarations.iter().map(|d| d.points()).sum();
    w.v[k] = my_pts as f32 / 100.0;
    w.v[k + 1] = (my_pts > 0) as u8 as f32;
    // L. Avancement : numéro du pli, points et plis gagnés par équipe (5)
    let l = w.block(5);
    w.v[l] = obs.tricks.len() as f32 / 8.0;
    if let Some(trump) = obs.trump {
        let mut pts = [0u32; 2];
        let mut won = [0u32; 2];
        for t in &obs.tricks {
            if let Some((winner, _)) = t.winner(trump) {
                let team = (team_of(winner) != team_of(me)) as usize; // 0 = mon équipe
                pts[team] += t.points(trump);
                won[team] += 1;
            }
        }
        w.v[l + 1] = pts[0] as f32 / 162.0;
        w.v[l + 2] = pts[1] as f32 / 162.0;
        w.v[l + 3] = won[0] as f32 / 8.0;
        w.v[l + 4] = won[1] as f32 / 8.0;
    }
    // M. Atout connu (1)
    let m = w.block(1);
    w.v[m] = obs.trump.is_some() as u8 as f32;
    // N. Couleurs coupées déduites, par joueur relatif et couleur canonique (4 × 4)
    let n = w.block(16);
    if let (Some(trump), Some(taker)) = (obs.trump, obs.taker) {
        let input = PimcInput {
            seat: me,
            taker,
            trump,
            hand: obs.hand,
            tricks: obs.tricks.clone(),
            current: obs.current_trick.cards.clone(),
            known,
            valid_declarations: [0; 2],
            announced_declarations: [0; 2],
            belote: [0; 2],
        };
        let inf = infer(&input, &Rules::default());
        for s in 0..4u8 {
            for suit in Suit::ALL {
                if inf.voids[s as usize][suit.index() as usize] {
                    w.v[n + rel(s) * 4 + perm[suit.index() as usize] as usize] = 1.0;
                }
            }
        }
    }
    debug_assert_eq!(w.v.len(), FEATURE_SIZE);
    (w.v, perm)
}

/// Les entrées dérivées :
/// - 32 : mes cartes **maîtresses** (la plus forte carte de sa couleur encore en jeu, en
///   couleurs canoniques) ;
/// - 4 : nombre de cartes de chaque couleur encore chez les autres (÷ 8) ;
/// - 4 + 1 : qui gagne le pli en cours (place relative), et « c'est mon partenaire » ;
/// - 1 : points déjà dans le pli en cours (÷ 50) ;
/// - 4 : couleur demandée dans le pli en cours.
pub fn encode_derived(obs: &Observation) -> Vec<f32> {
    let perm = suit_perm(obs);
    let me = obs.seat;
    let rel = |s: u8| ((s + 4 - me) % 4) as usize;
    let mut v = vec![0.0f32; DERIVED_SIZE];
    let mut seen = CardSet::EMPTY;
    for t in &obs.tricks {
        for &(_, c) in &t.cards {
            seen.insert(c);
        }
    }
    for &(_, c) in &obs.current_trick.cards {
        seen.insert(c);
    }
    let outside = CardSet::from_bits(!obs.hand.bits()).minus(seen);
    let strength = |c: Card| match obs.trump {
        Some(t) if c.suit() == t => c.rank().trump_strength(),
        _ => c.rank().plain_strength(),
    };
    for suit in Suit::ALL {
        let pool = outside.of_suit(suit).union(obs.hand.of_suit(suit));
        if let Some(top) = pool.iter().max_by_key(|&c| strength(c)) {
            if obs.hand.contains(top) {
                v[canonical_card(top, &perm)] = 1.0;
            }
        }
        v[32 + perm[suit.index() as usize] as usize] = outside.of_suit(suit).len() as f32 / 8.0;
    }
    if let (Some(trump), Some(led)) = (obs.trump, obs.current_trick.led_suit()) {
        if let Some((w, _)) = obs.current_trick.winner(trump) {
            v[36 + rel(w)] = 1.0;
            v[40] = (rel(w) == 2) as u8 as f32;
        }
        v[41] = obs.current_trick.points(trump) as f32 / 50.0;
        v[42 + perm[led.index() as usize] as usize] = 1.0;
    }
    v
}

/// L'entrée d'un réseau qui attend `size` nombres : les 484 de base, suivis des 46 dérivées
/// si le réseau a été entraîné avec (`size` = 530). Ainsi, anciens et nouveaux réseaux
/// fonctionnent sans réglage : la taille de leur première couche suffit à savoir quoi donner.
pub fn encode_for(obs: &Observation, size: usize) -> (Vec<f32>, SuitPerm) {
    let (mut v, perm) = encode(obs);
    if size == FEATURE_SIZE + DERIVED_SIZE {
        v.extend(encode_derived(obs));
    }
    (v, perm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deal::Deal;
    use crate::rng::Rng;

    #[test]
    fn taille_et_traduction_des_actions() {
        let mut rng = Rng::new(1);
        for seed in 0..200 {
            let mut d = Deal::from_seed(Rules::default(), (seed % 4) as u8, seed);
            while let Some(seat) = d.current_player() {
                let obs = d.observation(seat);
                let (v, perm) = encode(&obs);
                assert_eq!(v.len(), FEATURE_SIZE);
                let (v2, _) = encode_for(&obs, FEATURE_SIZE + DERIVED_SIZE);
                assert_eq!(v2.len(), FEATURE_SIZE + DERIVED_SIZE);
                assert_eq!(&v2[..FEATURE_SIZE], &v[..]);
                for &a in &obs.legal_actions {
                    let c = canonical_action(a, &perm);
                    assert_eq!(action_from_canonical(c, &perm), Some(a));
                }
                if let Some(t) = obs.trump {
                    assert_eq!(perm[t.index() as usize], 0, "l'atout devient la couleur 0");
                }
                let acts = d.legal_actions();
                d.apply(acts[rng.below(acts.len() as u64) as usize])
                    .unwrap();
            }
        }
    }
}
