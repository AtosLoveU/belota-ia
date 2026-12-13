//! Recherche hybride (phase 6.3) : le PIMC, mais où la suite de la donne est jouée par le
//! réseau de neurones au lieu d'être calculée à cartes visibles.
//!
//! Le défaut principal du PIMC (la « fusion de stratégies ») vient de ce qu'il évalue chaque
//! coup comme si, après lui, tout le monde jouait en voyant toutes les cartes. Il surestime
//! donc les coups qui ne marchent que si l'on devine parfaitement la suite, et sous-estime
//! les coups « d'information » (faire tomber les atouts, par exemple).
//!
//! Ici, pour chaque monde imaginé (tiré avec la croyance si elle est fournie) et chaque carte
//! jouable :
//! 1. on reconstruit la donne dans ce monde (mêmes enchères, mêmes annonces, mêmes plis) ;
//! 2. on joue la carte ;
//! 3. on laisse le réseau jouer la fin de la donne pour les quatre joueurs, **chacun avec sa
//!    seule observation** (personne ne voit les cartes des autres) : c'est un « déroulé »
//!    (rollout en anglais) ;
//! 4. on note le résultat réel de la donne (mon équipe − l'autre).
//!
//! La carte choisie est celle dont la moyenne est la meilleure. Comme chaque joueur du déroulé
//! ne voit que sa main, la note d'un coup reflète ce qui se passera vraiment face à des joueurs
//! qui ne voient pas les cartes : plus de fusion de stratégies. Les mêmes mondes servent pour
//! toutes les cartes, pour que les comparaisons soient justes.

use std::sync::Arc;

use crate::cards::{Card, CardSet};
use crate::deal::{Action, Deal, Phase};
use crate::features::{canonical_action, encode};
use crate::heuristic::{card_scores, HeuristicInput};
use crate::legal::legal_cards_in;
use crate::nn::Mlp;
use crate::pimc::{infer, sample_world_with, Belief, PimcInput};
use crate::rng::Rng;
use crate::rules::Rules;
use crate::solver::{Position, Solver};
use crate::trick::team_of;

/// Informations publiques de la donne (en plus de celles de PimcInput) pour la reconstruire.
#[derive(Clone, Debug)]
pub struct PublicInfo {
    pub dealer: u8,
    pub turned: Option<Card>,
    /// Les enchères, dans l'ordre.
    pub bids: Vec<(u8, Action)>,
    /// announced[place] : ce joueur a choisi d'annoncer ses combinaisons.
    pub announced: [bool; 4],
}

#[derive(Clone)]
pub struct HybridParams {
    pub worlds: usize,
    pub seed: u64,
    pub threads: usize,
    pub belief: Option<Belief>,
    /// Le réseau qui joue les déroulés.
    pub net: Arc<Mlp>,
    /// Fin de donne calculée : quand le joueur qui doit jouer n'a plus que `endgame` cartes
    /// (ou moins), la suite n'est plus jouée par le réseau mais calculée exactement par le
    /// solveur, à cartes visibles. 0 = jamais (tout est joué par le réseau).
    pub endgame: u32,
    /// Modélisation des joueurs humains : places (masque de bits, place p = bit p) dont le jeu de la
    /// carte est imité, dans les donnes imaginées, par le bot à règles au lieu du réseau (un
    /// humain moyen joue « comme les règles », pas comme le réseau, ni parfaitement en fin de donne).
    pub humans: u8,
    /// Inférence : les mondes imaginés sont pondérés par la vraisemblance des cartes que les
    /// autres ont réellement jouées (probabilité que le réseau, à leur place et avec leur main
    /// dans ce monde, joue ces cartes-là), élevée à la puissance `infer` (0 = pas d'inférence,
    /// 1 = inférence complète ; entre les deux : plus prudent).
    pub infer: f32,
    /// Avec l'inférence : on tire `infer_pool` fois plus de mondes, puis on en garde `worlds`
    /// selon leur poids (les mondes improbables sont écartés).
    pub infer_pool: usize,
    /// Prudence de l'inférence : on suppose que les autres jouent comme le réseau, sauf dans une
    /// part `infer_eps` des cas où ils jouent n'importe quelle carte permise. Évite qu'une seule
    /// carte « surprenante » élimine presque tous les mondes (les autres ne sont pas le réseau).
    pub infer_eps: f32,
}

/// Carte qu'aurait jouée le bot à règles (modèle d'un joueur humain), ou None s'il ne s'agit
/// pas de jouer une carte (choix d'annoncer : laissé au réseau).
fn human_action(deal: &Deal, p: u8) -> Option<Action> {
    if !matches!(deal.legal_actions().first(), Some(Action::Play(_))) {
        return None;
    }
    let legal: Vec<Card> = deal.legal_cards().iter().collect();
    if legal.len() == 1 {
        return Some(Action::Play(legal[0]));
    }
    let o = deal.observation(p);
    let inp = HeuristicInput {
        seat: p,
        trump: o.trump?,
        taker: o.taker,
        hand: o.hand,
        tricks: o.tricks.iter().map(|t| t.cards.clone()).collect(),
        current: o.current_trick.cards.clone(),
        revealed: o.revealed.iter().map(|(s, d)| (*s, d.cards)).collect(),
        turned: o.turned,
        belote: o.belote,
    };
    let scores = card_scores(&inp, &legal, true);
    let best = (0..legal.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]))?;
    Some(Action::Play(legal[best]))
}

/// Action choisie par le réseau (la plus probable parmi les actions autorisées).
pub fn net_action(net: &Mlp, deal: &Deal, seat: u8) -> Action {
    let legal = deal.legal_actions();
    if legal.len() == 1 {
        return legal[0];
    }
    let obs = deal.observation(seat);
    let (feats, perm) = encode(&obs);
    let out = net.forward(&feats);
    let logits = &out[0];
    *legal
        .iter()
        .max_by(|a, b| {
            logits[canonical_action(**a, &perm) as usize]
                .total_cmp(&logits[canonical_action(**b, &perm) as usize])
        })
        .expect("au moins une action")
}

/// Log-probabilité que le réseau, à la place de `p`, choisisse `action` (softmax sur les actions légales).
fn net_log_prob(net: &Mlp, deal: &Deal, p: u8, action: Action, eps: f64) -> f64 {
    let legal = deal.legal_actions();
    if legal.len() <= 1 {
        return 0.0;
    }
    let (feats, perm) = encode(&deal.observation(p));
    let out = net.forward(&feats);
    let logit = |a: Action| out[0][canonical_action(a, &perm) as usize] as f64;
    let m = legal
        .iter()
        .map(|&a| logit(a))
        .fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = legal.iter().map(|&a| (logit(a) - m).exp()).sum();
    let prob = (logit(action) - m).exp() / z;
    ((1.0 - eps) * prob + eps / legal.len() as f64).ln()
}

/// Reconstruit la donne dans un monde imaginé, jusqu'au moment de la décision.
/// `world` : les mains actuelles des 4 joueurs dans ce monde.
pub fn rebuild(
    input: &PimcInput,
    public: &PublicInfo,
    rules: &Rules,
    world: &[CardSet; 4],
) -> Option<Deal> {
    rebuild_weighted(input, public, rules, world, None).map(|(d, _)| d)
}

/// Comme `rebuild`, et avec `net` : renvoie aussi la log-vraisemblance des cartes jouées par les
/// autres joueurs dans ce monde (somme des log-probabilités que le réseau les joue).
pub fn rebuild_weighted(
    input: &PimcInput,
    public: &PublicInfo,
    rules: &Rules,
    world: &[CardSet; 4],
    net: Option<(&Mlp, f64)>,
) -> Option<(Deal, f64)> {
    let mut loglik = 0.0;
    // Mains de départ = mains actuelles + cartes déjà jouées par chacun.
    let mut start = *world;
    let plays: Vec<(u8, Card)> = input
        .tricks
        .iter()
        .flat_map(|t| t.cards.iter().copied())
        .chain(input.current.iter().copied())
        .collect();
    for &(s, c) in &plays {
        start[s as usize].insert(c);
    }
    if start.iter().any(|h| h.len() != 8) {
        return None;
    }
    let mut d = Deal::from_public_start(
        rules.clone(),
        public.dealer,
        start,
        public.turned,
        &public.bids,
        input.taker,
        input.trump,
    );
    // On rejoue les mêmes annonces et les mêmes cartes.
    let mut next = plays.into_iter().peekable();
    while let Some(&(s, c)) = next.peek() {
        let p = d.current_player()?;
        let legal = d.legal_actions();
        if legal.contains(&Action::Declare(true)) || legal.contains(&Action::Declare(false)) {
            let want = Action::Declare(public.announced[p as usize]);
            let a = if legal.contains(&want) {
                want
            } else {
                legal[0]
            };
            d.apply(a).ok()?;
            continue;
        }
        if p != s {
            return None;
        }
        if let Some((net, eps)) = net {
            if p != input.seat {
                loglik += net_log_prob(net, &d, p, Action::Play(c), eps);
            }
        }
        d.apply(Action::Play(c)).ok()?;
        next.next();
    }
    // Mon éventuelle décision d'annonce avant de jouer (déjà prise si on en est au jeu de la carte).
    while d.current_player() == Some(input.seat)
        && d.legal_actions()
            .iter()
            .any(|a| matches!(a, Action::Declare(_)))
    {
        d.apply(Action::Declare(public.announced[input.seat as usize]))
            .ok()?;
    }
    Some((d, loglik))
}

/// Tire `n` éléments selon leurs poids (tirage « systématique » : peu de hasard en plus).
fn resample<T: Clone>(items: &[(T, f64)], n: usize, rng: &mut Rng) -> Vec<T> {
    let total: f64 = items.iter().map(|(_, w)| w).sum();
    if items.is_empty() || total <= 0.0 {
        return items.iter().take(n).map(|(t, _)| t.clone()).collect();
    }
    let step = total / n as f64;
    let mut u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * step;
    let mut out = Vec::with_capacity(n);
    let mut acc = 0.0;
    for (t, w) in items {
        acc += w;
        while u < acc && out.len() < n {
            out.push(t.clone());
            u += step;
        }
    }
    out
}

/// Joue la fin de la donne avec le réseau ; renvoie l'écart de points (équipe de `seat` − l'autre).
pub fn rollout(
    net: &Mlp,
    mut deal: Deal,
    seat: u8,
    rules: &Rules,
    endgame: u32,
    humans: u8,
) -> f64 {
    let mut solver: Option<Solver> = None;
    while let Some(p) = deal.current_player() {
        if humans & (1 << p) != 0 && deal.phase() == Phase::Playing {
            if let Some(a) = human_action(&deal, p) {
                deal.apply(a).expect("action légale");
                continue;
            }
        }
        // (pas pendant le choix d'annoncer au premier pli : ce choix reste au réseau)
        let solve = endgame > 0
            && deal.phase() == Phase::Playing
            && deal.hand(p).len() <= endgame
            && matches!(deal.legal_actions().first(), Some(Action::Play(_)));
        let a = if solve {
            // Fin de donne : coup parfait à cartes visibles. Le solveur compte les points de
            // l'équipe 0 ; l'équipe 0 les maximise, l'équipe 1 les minimise.
            let trump = deal.trump().expect("atout connu pendant le jeu");
            let s = solver.get_or_insert_with(|| Solver::new(rules, trump, 0));
            let pos = Position {
                hands: [deal.hand(0), deal.hand(1), deal.hand(2), deal.hand(3)],
                trick: deal.current_trick().cards.clone(),
                to_play: p,
                trump,
            };
            let moves = s.evaluate_moves(&pos);
            let best = if team_of(p) == 0 {
                moves.iter().max_by_key(|m| m.1)
            } else {
                moves.iter().min_by_key(|m| m.1)
            };
            Action::Play(best.expect("au moins une carte jouable").0)
        } else {
            net_action(net, &deal, p)
        };
        deal.apply(a).expect("action légale");
    }
    let pts = deal.outcome().expect("donne finie").points;
    let me = team_of(seat) as usize;
    pts[me] as f64 - pts[1 - me] as f64
}

/// Les mondes imaginés (donnes reconstruites au moment de la décision) de la recherche hybride.
pub fn hybrid_worlds(
    input: &PimcInput,
    public: &PublicInfo,
    rules: &Rules,
    params: &HybridParams,
) -> Vec<Deal> {
    let inf = infer(input, rules);
    let mut rng = Rng::new(params.seed);
    if params.infer > 0.0 {
        // Inférence : plus de mondes candidats, pondérés par la vraisemblance du jeu des autres.
        let pool = params.worlds * params.infer_pool.max(1);
        let cands: Vec<(Deal, f64)> = (0..pool)
            .filter_map(|_| sample_world_with(input, &inf, params.belief.as_ref(), &mut rng))
            .filter_map(|w| {
                rebuild_weighted(
                    input,
                    public,
                    rules,
                    &w,
                    Some((&params.net, params.infer_eps as f64)),
                )
            })
            .collect();
        let best = cands
            .iter()
            .map(|(_, l)| *l)
            .fold(f64::NEG_INFINITY, f64::max);
        let weighted: Vec<(Deal, f64)> = cands
            .into_iter()
            .map(|(d, l)| (d, ((l - best) * params.infer as f64).exp()))
            .collect();
        resample(&weighted, params.worlds, &mut rng)
    } else {
        (0..params.worlds)
            .filter_map(|_| sample_world_with(input, &inf, params.belief.as_ref(), &mut rng))
            .filter_map(|w| rebuild(input, public, rules, &w))
            .collect()
    }
}

/// Note de chaque carte jouable (écart moyen de points de donne).
pub fn hybrid_scores(
    input: &PimcInput,
    public: &PublicInfo,
    rules: &Rules,
    params: &HybridParams,
) -> Vec<(Card, f64)> {
    let legal = legal_cards_in(input.hand, &input.current, input.trump, input.seat, rules);
    if legal.len() <= 1 {
        return legal.iter().map(|c| (c, 0.0)).collect();
    }
    let deals = hybrid_worlds(input, public, rules, params);
    if deals.is_empty() {
        return legal.iter().map(|c| (c, 0.0)).collect();
    }
    let cards: Vec<Card> = legal.iter().collect();
    let threads = params.threads.max(1).min(deals.len());
    let chunk = deals.len().div_ceil(threads);
    let net = &params.net;
    let sums: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = deals
            .chunks(chunk)
            .map(|ds| {
                let cards = &cards;
                scope.spawn(move || {
                    let mut s = vec![0.0; cards.len()];
                    for d in ds {
                        for (k, &c) in cards.iter().enumerate() {
                            let mut dc = d.clone();
                            dc.apply(Action::Play(c)).expect("carte jouable");
                            s[k] +=
                                rollout(net, dc, input.seat, rules, params.endgame, params.humans);
                        }
                    }
                    s
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("fil de calcul"))
            .collect()
    });
    let n = deals.len() as f64;
    cards
        .iter()
        .enumerate()
        .map(|(k, &c)| (c, sums.iter().map(|s| s[k]).sum::<f64>() / n))
        .collect()
}

/// Ce que sait un joueur pendant les enchères.
#[derive(Clone, Debug)]
pub struct BiddingInfo {
    pub seat: u8,
    pub dealer: u8,
    /// Mes 5 cartes.
    pub hand: CardSet,
    pub turned: Card,
    /// Les enchères déjà faites, dans l'ordre.
    pub bids: Vec<(u8, Action)>,
}

/// Une donne imaginée au moment des enchères : ma main et la carte retournée sont les vraies,
/// les 5 cartes des autres et le talon (les 11 cartes restantes) sont tirés au hasard.
pub fn sample_bidding_deal(info: &BiddingInfo, rules: &Rules, rng: &mut Rng) -> Option<Deal> {
    let mut rest: Vec<Card> = CardSet::FULL
        .minus(info.hand)
        .iter()
        .filter(|&c| c != info.turned)
        .collect();
    rng.shuffle(&mut rest);
    let mut hands = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    hands[info.seat as usize] = info.hand.iter().collect();
    let mut it = rest.into_iter();
    for s in 0..4u8 {
        if s != info.seat {
            hands[s as usize] = it.by_ref().take(5).collect();
        }
    }
    let stock: Vec<Card> = it.collect();
    // Paquet rangé pour que la distribution (3 puis 2 cartes) donne exactement ces mains.
    let mut deck = Vec::with_capacity(32);
    for (from, n) in [(0usize, 3usize), (3, 2)] {
        let mut s = (info.dealer + 1) % 4;
        for _ in 0..4 {
            deck.extend_from_slice(&hands[s as usize][from..from + n]);
            s = (s + 1) % 4;
        }
    }
    deck.push(info.turned);
    deck.extend(stock);
    let mut d = Deal::new(rules.clone(), info.dealer, deck);
    for &(s, a) in &info.bids {
        if d.current_player() != Some(s) {
            return None;
        }
        d.apply(a).ok()?;
    }
    (d.current_player() == Some(info.seat)).then_some(d)
}

/// Note de chaque enchère possible (passer, prendre, prendre à une autre couleur) : écart moyen
/// de points de la donne quand on la fait, puis que le réseau joue toute la suite (enchères des
/// autres comprises) dans des donnes imaginées. Les mêmes donnes servent pour chaque enchère.
pub fn hybrid_bid_scores(
    info: &BiddingInfo,
    rules: &Rules,
    params: &HybridParams,
) -> Vec<(Action, f64)> {
    let mut rng = Rng::new(params.seed);
    let deals: Vec<Deal> = (0..params.worlds)
        .filter_map(|_| sample_bidding_deal(info, rules, &mut rng))
        .collect();
    let Some(first) = deals.first() else {
        return Vec::new();
    };
    let actions = first.legal_actions();
    if actions.len() <= 1 {
        return actions.into_iter().map(|a| (a, 0.0)).collect();
    }
    let threads = params.threads.max(1).min(deals.len());
    let chunk = deals.len().div_ceil(threads);
    let net = &params.net;
    let sums: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = deals
            .chunks(chunk)
            .map(|ds| {
                let actions = &actions;
                scope.spawn(move || {
                    let mut s = vec![0.0; actions.len()];
                    for d in ds {
                        for (k, &a) in actions.iter().enumerate() {
                            let mut dc = d.clone();
                            dc.apply(a).expect("enchère autorisée");
                            s[k] += if dc.current_player().is_some() {
                                rollout(net, dc, info.seat, rules, params.endgame, params.humans)
                            } else {
                                // donne finie tout de suite (tout le monde a passé) : redistribution
                                let pts = dc.outcome().expect("donne finie").points;
                                let me = team_of(info.seat) as usize;
                                pts[me] as f64 - pts[1 - me] as f64
                            };
                        }
                    }
                    s
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("fil de calcul"))
            .collect()
    });
    let n = deals.len() as f64;
    actions
        .iter()
        .enumerate()
        .map(|(k, &a)| (a, sums.iter().map(|s| s[k]).sum::<f64>() / n))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pimc::input_from_deal;

    #[test]
    fn donne_imaginee_pendant_les_encheres() {
        let rules = Rules::default();
        let mut rng = Rng::new(3);
        for seed in 0..30u64 {
            let mut d = Deal::from_seed(rules.clone(), (seed % 4) as u8, seed);
            // quelques enchères (sans prendre)
            for _ in 0..(seed % 6) {
                if d.current_player().is_none() || d.trump().is_some() {
                    break;
                }
                d.apply(Action::Pass).unwrap();
            }
            let Some(seat) = d.current_player() else {
                continue;
            };
            if d.trump().is_some() {
                continue;
            }
            let obs = d.observation(seat);
            let info = BiddingInfo {
                seat,
                dealer: d.dealer(),
                hand: d.hand(seat),
                turned: d.turned_card().unwrap(),
                bids: obs.bids.clone(),
            };
            let im = sample_bidding_deal(&info, &rules, &mut rng).expect("donne imaginée");
            // Je vois exactement la même chose que dans la vraie donne.
            assert_eq!(encode(&im.observation(seat)).0, encode(&obs).0);
            assert_eq!(im.legal_actions(), d.legal_actions());
        }
    }

    #[test]
    fn la_donne_reconstruite_avec_les_vraies_mains_est_identique() {
        let rules = Rules::default();
        let mut rng = Rng::new(4);
        let mut checked = 0;
        for seed in 0..40u64 {
            let mut d = Deal::from_seed(rules.clone(), (seed % 4) as u8, seed);
            // Un peu de prise et de jeu au hasard.
            let mut steps = 0;
            while let Some(_p) = d.current_player() {
                let acts = d.legal_actions();
                if d.trump().is_some() && steps > (seed % 25) as usize {
                    break;
                }
                let a = acts[rng.below(acts.len() as u64) as usize];
                d.apply(a).unwrap();
                steps += 1;
            }
            let Some(seat) = d.current_player() else {
                continue;
            };
            if d.trump().is_none()
                || d.legal_actions()
                    .iter()
                    .any(|a| matches!(a, Action::Declare(_)))
            {
                continue;
            }
            let input = input_from_deal(&d, seat);
            let obs = d.observation(seat);
            let public = PublicInfo {
                dealer: d.dealer(),
                turned: d.turned_card(),
                bids: obs.bids.clone(),
                announced: [0, 1, 2, 3].map(|s| d.announce_choice(s) == Some(true)),
            };
            let world = [0, 1, 2, 3].map(|s| d.hand(s));
            let r = rebuild(&input, &public, &rules, &world).expect("reconstruction");
            // Chaque joueur voit exactement la même chose que dans la vraie donne.
            for s in 0..4u8 {
                assert_eq!(
                    encode(&r.observation(s)).0,
                    encode(&d.observation(s)).0,
                    "graine {seed}, place {s}"
                );
            }
            assert_eq!(r.legal_actions(), d.legal_actions());
            checked += 1;
        }
        assert!(checked >= 15, "{checked} positions vérifiées");
    }
}
