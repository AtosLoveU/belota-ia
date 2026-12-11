//! Le bot PIMC (Perfect Information Monte Carlo) : choisir une carte en imaginant les mains cachées.
//!
//! Pour chaque décision :
//! 1. on déduit ce qu'on sait des mains adverses (couleurs coupées, plus d'atout, cartes connues) ;
//! 2. on tire au hasard de nombreuses répartitions possibles des cartes cachées, toutes
//!    cohérentes avec ces informations (des « mondes ») ;
//! 3. dans chaque monde, toutes les cartes sont visibles : le solveur (`solver.rs`) calcule le
//!    résultat de chaque coup possible avec un jeu parfait ;
//! 4. on joue le coup dont le résultat moyen est le meilleur.
//!
//! Le résultat d'un coup est mesuré en **points de donne** (contrat, dedans, annonces et belote
//! compris) : mon équipe moins l'équipe adverse. Le bot tient donc compte du contrat, pas
//! seulement des points des cartes.
//!
//! Limite connue (« strategy fusion ») : dans chaque monde, le solveur suppose qu'on connaîtra
//! les cartes des autres pour la suite, ce qui n'est pas le cas en vrai. Le bot surestime donc
//! un peu certains coups. C'est le défaut classique de cette méthode, que les phases suivantes
//! (apprentissage) aideront à corriger.

use crate::cards::{Card, CardSet, Rank, Suit};
use crate::legal::legal_cards_in;
use crate::rng::Rng;
use crate::rules::Rules;
use crate::scoring::{score_deal, ScoreInput};
use crate::solver::{Position, Solver};
use crate::trick::{team_of, winner_of, Trick};

/// Ce que le joueur sait au moment de jouer (uniquement des informations publiques + sa main).
#[derive(Clone, Debug)]
pub struct PimcInput {
    pub seat: u8,
    pub taker: u8,
    pub trump: Suit,
    pub hand: CardSet,
    /// Plis terminés.
    pub tricks: Vec<Trick>,
    /// Cartes du pli en cours.
    pub current: Vec<(u8, Card)>,
    /// Cartes dont on sait qu'elles sont dans la main d'un autre joueur (annonces dévoilées,
    /// carte retournée chez le preneur, dame ou roi après « belote »).
    pub known: [CardSet; 4],
    /// Points des annonces valides, de toutes les annonces faites, et de la belote, par équipe
    /// (pour calculer le score de la donne).
    pub valid_declarations: [u32; 2],
    pub announced_declarations: [u32; 2],
    pub belote: [u32; 2],
}

#[derive(Clone, Debug)]
pub struct PimcParams {
    /// Nombre de mondes imaginés.
    pub worlds: usize,
    pub seed: u64,
    /// Nombre de fils d'exécution en parallèle (1 = aucun parallélisme).
    pub threads: usize,
    /// Croyance (phase 6.2) : belief[carte][place] = probabilité que cette place ait cette
    /// carte, donnée par le réseau de croyance. Sans croyance, les mondes sont tirés au hasard
    /// parmi ceux qui respectent les déductions certaines.
    pub belief: Option<Belief>,
}

/// Probabilités « qui a quelle carte » : [numéro de carte][place].
pub type Belief = [[f32; 4]; 32];

impl Default for PimcParams {
    fn default() -> PimcParams {
        PimcParams {
            worlds: 24,
            seed: 0,
            threads: 1,
            belief: None,
        }
    }
}

/// Ce qu'on a déduit des plis joués.
#[derive(Clone, Debug)]
pub struct Inference {
    /// voids[place][couleur] : ce joueur n'a plus de cette couleur.
    pub voids: [[bool; 4]; 4],
    /// Force maximale des atouts qu'il peut encore avoir.
    pub trump_cap: [u8; 4],
    /// Cartes encore en main pour chaque joueur.
    pub hand_size: [u32; 4],
    /// Toutes les cartes déjà jouées (plis terminés + pli en cours).
    pub played: CardSet,
}

pub fn infer(input: &PimcInput, rules: &Rules) -> Inference {
    let trump = input.trump;
    let mut inf = Inference {
        voids: [[false; 4]; 4],
        trump_cap: [7; 4],
        hand_size: [8; 4],
        played: CardSet::EMPTY,
    };
    let all_tricks = input
        .tricks
        .iter()
        .map(|t| t.cards.as_slice())
        .chain(std::iter::once(input.current.as_slice()));
    for cards in all_tricks {
        if cards.is_empty() {
            continue;
        }
        let led = cards[0].1.suit();
        for (i, &(s, c)) in cards.iter().enumerate() {
            inf.played.insert(c);
            inf.hand_size[s as usize] -= 1;
            if i == 0 {
                continue;
            }
            let before = &cards[..i];
            let (w, _) = winner_of(before, trump).expect("pli non vide");
            let opponent_winning = team_of(w) != team_of(s);
            if c.suit() != led {
                inf.voids[s as usize][led.index() as usize] = true;
                if c.suit() != trump && (opponent_winning || rules.must_trump_when_partner_winning)
                {
                    // Il devait couper et ne l'a pas fait : plus d'atout.
                    inf.voids[s as usize][trump.index() as usize] = true;
                }
            }
            if c.suit() == trump && rules.must_overtrump {
                let best = before
                    .iter()
                    .filter(|(_, x)| x.suit() == trump)
                    .map(|(_, x)| x.rank().trump_strength())
                    .max();
                if let Some(b) = best {
                    if c.rank().trump_strength() < b && (led == trump || opponent_winning) {
                        // Il devait monter et ne l'a pas fait : aucun atout plus fort.
                        let cap = &mut inf.trump_cap[s as usize];
                        *cap = (*cap).min(b);
                    }
                }
            }
        }
    }
    inf
}

/// Tire une répartition des cartes cachées cohérente avec ce qu'on sait.
/// Renvoie les 4 mains (la mienne comprise), ou None si on n'a pas trouvé (très rare).
pub fn sample_world(input: &PimcInput, inf: &Inference, rng: &mut Rng) -> Option<[CardSet; 4]> {
    sample_world_with(input, inf, None, rng)
}

/// Comme `sample_world`, en tenant compte d'une croyance si elle est donnée : chaque carte va
/// chez un joueur avec une chance proportionnelle à (places libres dans sa main) × (probabilité
/// qu'il l'ait selon le réseau de croyance), toujours parmi les joueurs autorisés par les
/// déductions certaines.
pub fn sample_world_with(
    input: &PimcInput,
    inf: &Inference,
    belief: Option<&Belief>,
    rng: &mut Rng,
) -> Option<[CardSet; 4]> {
    let trump = input.trump;
    let me = input.seat as usize;
    let mut base = input.known;
    base[me] = input.hand;
    let known_all = base.iter().fold(CardSet::EMPTY, |a, &h| a.union(h));
    let unknown: Vec<Card> = CardSet::FULL
        .minus(inf.played)
        .minus(known_all)
        .iter()
        .collect();

    let mut need = [0i32; 4];
    for (s, n) in need.iter_mut().enumerate() {
        if s != me {
            *n = inf.hand_size[s] as i32 - input.known[s].len() as i32;
        }
    }
    let allowed = |s: usize, c: Card| -> bool {
        if s == me || inf.voids[s][c.suit().index() as usize] {
            return false;
        }
        !(c.suit() == trump && c.rank().trump_strength() > inf.trump_cap[s])
    };

    for attempt in 0..60 {
        let relaxed = attempt >= 50; // en dernier recours, on ignore les déductions
        let mut cards = unknown.clone();
        rng.shuffle(&mut cards);
        // Les cartes les plus contraintes d'abord.
        cards.sort_by_key(|&c| {
            (0..4)
                .filter(|&s| relaxed && s != me || allowed(s, c))
                .count()
        });
        let mut hands = base;
        let mut left = need;
        let mut ok = true;
        for c in cards {
            let total: i32 = (0..4)
                .filter(|&s| left[s] > 0 && (relaxed && s != me || allowed(s, c)))
                .map(|s| left[s])
                .sum();
            if total == 0 {
                ok = false;
                break;
            }
            if let Some(b) = belief {
                let p = &b[c.id() as usize];
                let weight = |s: usize| -> f64 {
                    if left[s] > 0 && (relaxed && s != me || allowed(s, c)) {
                        left[s] as f64 * (p[s] as f64).max(1e-4)
                    } else {
                        0.0
                    }
                };
                let sum: f64 = (0..4).map(weight).sum();
                let mut r = rng.next_f64() * sum;
                let mut chosen = None;
                for s in 0..4 {
                    let w = weight(s);
                    if w > 0.0 {
                        chosen = Some(s);
                        if r < w {
                            break;
                        }
                        r -= w;
                    }
                }
                let s = chosen.expect("au moins un joueur possible");
                hands[s].insert(c);
                left[s] -= 1;
                continue;
            }
            let mut r = rng.below(total as u64) as i32;
            for s in 0..4 {
                if left[s] > 0 && (relaxed && s != me || allowed(s, c)) {
                    if r < left[s] {
                        hands[s].insert(c);
                        left[s] -= 1;
                        break;
                    }
                    r -= left[s];
                }
            }
        }
        if ok && left.iter().all(|&x| x == 0) {
            return Some(hands);
        }
    }
    None
}

/// Croyance donnée par le réseau de croyance (models/croyance/*.bin) pour le joueur `seat`.
///
/// `features` et `perm` : l'entrée du réseau et la correspondance des couleurs canoniques
/// (voir features.rs). La sortie du réseau donne, pour chaque carte en couleurs canoniques,
/// 3 notes (joueur suivant, partenaire, joueur précédent), transformées en probabilités.
pub fn belief_from_net(net: &crate::nn::Mlp, features: &[f32], perm: &[u8; 4], seat: u8) -> Belief {
    let out = &net.forward(features)[0];
    let mut b = [[0.0f32; 4]; 32];
    for c in Card::all() {
        let k = perm[c.suit().index() as usize] as usize * 8 + c.rank().index() as usize;
        let p = crate::nn::softmax(&out[k * 3..k * 3 + 3]);
        for (r, &pr) in p.iter().enumerate() {
            b[c.id() as usize][((seat as usize) + 1 + r) % 4] = pr;
        }
    }
    b
}

/// Note de chaque carte jouable : écart moyen de points de donne (mon équipe − l'autre).
pub fn pimc_scores(input: &PimcInput, rules: &Rules, params: &PimcParams) -> Vec<(Card, f64)> {
    let legal = legal_cards_in(input.hand, &input.current, input.trump, input.seat, rules);
    if legal.len() <= 1 {
        return legal.iter().map(|c| (c, 0.0)).collect();
    }
    let inf = infer(input, rules);
    let mut rng = Rng::new(params.seed);
    let worlds: Vec<[CardSet; 4]> = (0..params.worlds)
        .filter_map(|_| sample_world_with(input, &inf, params.belief.as_ref(), &mut rng))
        .collect();
    if worlds.is_empty() {
        return legal.iter().map(|c| (c, 0.0)).collect();
    }

    let threads = params.threads.max(1).min(worlds.len());
    let chunk = worlds.len().div_ceil(threads);
    let totals: Vec<Vec<(Card, f64)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = worlds
            .chunks(chunk)
            .map(|ws| {
                scope.spawn(move || {
                    ws.iter()
                        .map(|w| evaluate_world(input, rules, w))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("fil de calcul"))
            .collect()
    });

    let n = totals.len() as f64;
    legal
        .iter()
        .map(|c| {
            let sum: f64 = totals
                .iter()
                .map(|r| r.iter().find(|(x, _)| *x == c).map_or(0.0, |(_, v)| *v))
                .sum();
            (c, sum / n)
        })
        .collect()
}

/// Dans un monde (toutes mains connues), le score de donne obtenu pour chaque carte jouable.
fn evaluate_world(input: &PimcInput, rules: &Rules, hands: &[CardSet; 4]) -> Vec<(Card, f64)> {
    let my_team = team_of(input.seat);
    let trump = input.trump;
    let pos = Position {
        hands: *hands,
        trick: input.current.clone(),
        to_play: input.seat,
        trump,
    };
    let mut solver = Solver::new(rules, trump, my_team);
    let moves = solver.evaluate_moves(&pos);

    // Points des cartes déjà gagnés (plis terminés).
    let mut won = [0u32; 2];
    let mut tricks_won = [0u8; 2];
    for t in &input.tricks {
        let (w, _) = t.winner(trump).expect("pli complet");
        won[team_of(w) as usize] += t.points(trump);
        tricks_won[team_of(w) as usize] += 1;
    }
    moves
        .into_iter()
        .map(|(c, future)| {
            let mut cards = won;
            cards[my_team as usize] += future as u32;
            cards[1 - my_team as usize] = 162 - cards[my_team as usize];
            // Capot approché : une équipe a tous les points (les plis à 0 point sont rares).
            let tw = if cards[0] == 162 {
                [8, 0]
            } else if cards[1] == 162 {
                [0, 8]
            } else {
                [tricks_won[0].max(1), tricks_won[1].max(1)]
            };
            let o = score_deal(
                rules,
                &ScoreInput {
                    taker_team: team_of(input.taker),
                    card_points: cards,
                    tricks_won: tw,
                    valid_declarations: input.valid_declarations,
                    announced_declarations: input.announced_declarations,
                    belote: input.belote,
                },
            );
            let mine = o.points[my_team as usize] as f64;
            let theirs = o.points[1 - my_team as usize] as f64;
            // Le litige met des points en attente : on les compte pour moitié pour le preneur.
            let litige = o.litige_points as f64 * 0.5;
            let adj = if team_of(input.taker) == my_team {
                litige
            } else {
                -litige
            };
            (c, mine - theirs + adj)
        })
        .collect()
}

/// Construit l'entrée PIMC à partir d'une donne (vue de `seat`), pour les tests et les bots Rust.
pub fn input_from_deal(deal: &crate::deal::Deal, seat: u8) -> PimcInput {
    let obs = deal.observation(seat);
    let trump = obs.trump.expect("atout");
    let taker = obs.taker.expect("preneur");
    let mut known = [CardSet::EMPTY; 4];
    let played: CardSet = obs
        .tricks
        .iter()
        .flat_map(|t| t.cards.iter().map(|&(_, c)| c))
        .chain(obs.current_trick.cards.iter().map(|&(_, c)| c))
        .collect::<Vec<_>>()
        .into_iter()
        .fold(CardSet::EMPTY, |mut a, c| {
            a.insert(c);
            a
        });
    for (s, d) in &obs.revealed {
        if *s != seat {
            known[*s as usize] = known[*s as usize].union(d.cards.minus(played));
        }
    }
    if let Some(t) = obs.turned {
        if taker != seat && !played.contains(t) {
            known[taker as usize].insert(t);
        }
    }
    if let Some((s, 1)) = obs.belote {
        if s != seat {
            for r in [Rank::King, Rank::Queen] {
                let c = Card::new(r, trump);
                if !played.contains(c) {
                    known[s as usize].insert(c);
                }
            }
        }
    }
    let mut valid = [0u32; 2];
    for (s, d) in &obs.revealed {
        valid[team_of(*s) as usize] += d.points();
    }
    let mut announced = [0u32; 2];
    for s in 0..4u8 {
        announced[team_of(s) as usize] += obs.announced[s as usize]
            .iter()
            .map(|k| k.points())
            .sum::<u32>();
    }
    let mut belote = [0u32; 2];
    if let Some((s, _)) = obs.belote {
        belote[team_of(s) as usize] = 20;
    }
    PimcInput {
        seat,
        taker,
        trump,
        hand: obs.hand,
        tricks: obs.tricks.clone(),
        current: obs.current_trick.cards.clone(),
        known,
        valid_declarations: valid,
        announced_declarations: announced,
        belote,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deal::{Action, Deal};

    /// Joue une donne jusqu'au jeu de la carte avec des actions simples.
    fn deal_in_play(seed: u64) -> Deal {
        let mut d = Deal::from_seed(Rules::default(), 0, seed);
        d.apply(Action::Take).unwrap();
        d
    }

    #[test]
    fn les_mondes_respectent_les_informations() {
        let rules = Rules::default();
        for seed in 0..30 {
            let mut d = deal_in_play(seed);
            let mut rng = Rng::new(seed);
            // On joue quelques cartes au hasard.
            for _ in 0..(seed % 20) {
                let acts = d.legal_actions();
                let a = acts[rng.below(acts.len() as u64) as usize];
                d.apply(a).unwrap();
                if d.is_finished() {
                    break;
                }
            }
            if d.is_finished() || d.legal_actions().contains(&Action::Declare(true)) {
                continue;
            }
            let seat = d.current_player().unwrap();
            let input = input_from_deal(&d, seat);
            let inf = infer(&input, &rules);
            let plain = sample_world(&input, &inf, &mut rng).expect("monde");
            // Même vérification avec une croyance (quelconque) : les déductions certaines
            // restent respectées.
            let mut belief = [[0.0f32; 4]; 32];
            for row in belief.iter_mut() {
                for p in row.iter_mut() {
                    *p = rng.next_f64() as f32;
                }
            }
            let with_belief =
                sample_world_with(&input, &inf, Some(&belief), &mut rng).expect("monde");
            for world in [plain, with_belief] {
                // Ma main est la vraie ; chaque main a la bonne taille ; aucune carte jouée.
                assert_eq!(world[seat as usize], d.hand(seat));
                for s in 0..4u8 {
                    assert_eq!(world[s as usize].len(), d.hand(s).len(), "taille de main");
                    assert!(world[s as usize].intersection(inf.played).is_empty());
                    for c in world[s as usize].iter() {
                        assert!(
                            !inf.voids[s as usize][c.suit().index() as usize],
                            "couleur coupée respectée"
                        );
                    }
                }
            }
            // La vraie répartition est compatible avec les déductions.
            for s in 0..4u8 {
                for c in d.hand(s).iter() {
                    assert!(
                        !inf.voids[s as usize][c.suit().index() as usize],
                        "déduction fausse"
                    );
                }
            }
        }
    }

    #[test]
    fn pimc_renvoie_une_note_par_carte_jouable() {
        let rules = Rules::default();
        let d = deal_in_play(3);
        let seat = d.current_player().unwrap();
        if d.legal_actions().contains(&Action::Declare(true)) {
            return;
        }
        let input = input_from_deal(&d, seat);
        let scores = pimc_scores(
            &input,
            &rules,
            &PimcParams {
                worlds: 4,
                seed: 1,
                threads: 2,
                belief: None,
            },
        );
        assert_eq!(scores.len() as u32, d.legal_cards().len());
    }

    #[test]
    fn la_croyance_oriente_le_tirage() {
        let rules = Rules::default();
        let d = deal_in_play(3);
        let seat = d.current_player().unwrap();
        let input = input_from_deal(&d, seat);
        let inf = infer(&input, &rules);
        // Croyance : chaque carte cachée est presque sûrement chez son vrai propriétaire.
        let mut belief = [[0.001f32; 4]; 32];
        for s in 0..4u8 {
            for c in d.hand(s).iter() {
                belief[c.id() as usize][s as usize] = 1.0;
            }
        }
        let mut rng = Rng::new(9);
        let (mut good_plain, mut good_belief, mut total) = (0, 0, 0);
        for _ in 0..200 {
            let a = sample_world(&input, &inf, &mut rng).unwrap();
            let b = sample_world_with(&input, &inf, Some(&belief), &mut rng).unwrap();
            for s in 0..4u8 {
                if s != seat {
                    good_plain += a[s as usize].intersection(d.hand(s)).len();
                    good_belief += b[s as usize].intersection(d.hand(s)).len();
                    total += d.hand(s).len();
                }
            }
        }
        // Sans croyance : environ un tiers des cartes bien placées ; avec : presque toutes.
        assert!(good_plain * 2 < total, "{good_plain}/{total}");
        assert!(good_belief * 10 > total * 9, "{good_belief}/{total}");
    }
}
