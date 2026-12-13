//! Pont Python ↔ Rust (avec PyO3).
//!
//! Ce fichier « emballe » le moteur Rust pour qu'on puisse l'utiliser depuis Python :
//!
//! ```python
//! from belote_ia import Deal
//! d = Deal.from_seed(42)
//! d.legal_actions()   # [33, 32] → prendre, passer
//! ```
//!
//! Conventions côté Python :
//! - une carte est un entier de 0 à 31 (`card_name(id)` donne « V♥ ») ;
//! - une couleur est un entier : 0 pique, 1 cœur, 2 carreau, 3 trèfle ;
//! - une action est un entier de 0 à 39 (voir `Action::to_id` dans le moteur) ;
//! - les observations et résultats sont des dictionnaires Python.

use belote_engine::features::{self, FEATURE_SIZE};
use belote_engine::pimc::{pimc_scores as engine_pimc_scores, PimcInput, PimcParams};
use belote_engine::scoring::OutcomeKind;
use belote_engine::{
    Action, Card, CardSet, Deal, DealOutcome, Match, Phase, Rules, SequenceTie, Suit, Trick,
    NUM_ACTIONS,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

// ------------------------------------------------------------------ outils

fn action_from_id(id: u8) -> PyResult<Action> {
    Action::from_id(id).ok_or_else(|| PyValueError::new_err(format!("action invalide : {id}")))
}

fn card_from_id(id: u8) -> PyResult<Card> {
    if id < 32 {
        Ok(Card::from_id(id))
    } else {
        Err(PyValueError::new_err(format!("carte invalide : {id}")))
    }
}

fn suit_from_index(i: u8) -> PyResult<Suit> {
    if i < 4 {
        Ok(Suit::from_index(i))
    } else {
        Err(PyValueError::new_err(format!("couleur invalide : {i}")))
    }
}

/// Liste d'identifiants de cartes. On renvoie des u32 et non des u8 : PyO3 convertit
/// une liste de u8 en `bytes` Python, ce qu'on ne veut pas.
fn ids(set: CardSet) -> Vec<u32> {
    set.iter().map(|c| c.id() as u32).collect()
}

fn phase_name(p: Phase) -> &'static str {
    match p {
        Phase::Bidding { round: 1 } => "prise1",
        Phase::Bidding { .. } => "prise2",
        Phase::Playing => "jeu",
        Phase::Finished => "terminee",
    }
}

/// Un pli en dictionnaire : place qui a entamé, cartes jouées, et gagnant si le pli est complet.
fn trick_dict<'py>(
    py: Python<'py>,
    t: &Trick,
    trump: Option<Suit>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("leader", t.leader)?;
    let winner = match trump {
        Some(tr) if t.is_complete() => t.winner(tr).map(|(s, _)| s),
        _ => None,
    };
    d.set_item("winner", winner)?;
    let cards: Vec<(u8, u8)> = t.cards.iter().map(|&(s, c)| (s, c.id())).collect();
    d.set_item("cards", cards)?;
    Ok(d)
}

fn outcome_dict<'py>(py: Python<'py>, o: &DealOutcome) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let (kind, capot_team) = match o.kind {
        OutcomeKind::Made => ("reussi", None),
        OutcomeKind::Dedans => ("dedans", None),
        OutcomeKind::Litige => ("litige", None),
        OutcomeKind::Capot { team } => ("capot", Some(team)),
        OutcomeKind::Redeal => ("redistribution", None),
    };
    d.set_item("kind", kind)?;
    d.set_item("capot_team", capot_team)?;
    d.set_item("taker_team", o.taker_team)?;
    d.set_item("contract_made", o.contract_made)?;
    d.set_item("points", o.points.to_vec())?;
    d.set_item("litige_points", o.litige_points)?;
    d.set_item("card_points", o.card_points.to_vec())?;
    d.set_item("declaration_points", o.declaration_points.to_vec())?;
    d.set_item("belote_points", o.belote_points.to_vec())?;
    d.set_item("contract_totals", o.contract_totals.to_vec())?;
    Ok(d)
}

// ------------------------------------------------------------------ règles

/// Les options de règles. Toutes les valeurs sont modifiables :
/// `Rules(target_score=1000)` ou `r.target_score = 1000`.
#[pyclass(name = "Rules", module = "belote_ia._moteur", get_all, set_all)]
#[derive(Clone)]
struct PyRules {
    must_trump_when_partner_winning: bool,
    must_overtrump: bool,
    must_undertrump: bool,
    declarations_enabled: bool,
    declarations_count_for_contract: bool,
    belote_counts_for_contract: bool,
    capot_points: u32,
    capot_takes_all_declarations: bool,
    /// Égalité parfaite de suites : True = personne ne marque, False = le premier en jeu l'emporte.
    tie_nobody_scores: bool,
    target_score: u32,
}

impl From<&Rules> for PyRules {
    fn from(r: &Rules) -> PyRules {
        PyRules {
            must_trump_when_partner_winning: r.must_trump_when_partner_winning,
            must_overtrump: r.must_overtrump,
            must_undertrump: r.must_undertrump,
            declarations_enabled: r.declarations_enabled,
            declarations_count_for_contract: r.declarations_count_for_contract,
            belote_counts_for_contract: r.belote_counts_for_contract,
            capot_points: r.capot_points,
            capot_takes_all_declarations: r.capot_takes_all_declarations,
            tie_nobody_scores: r.sequence_tie == SequenceTie::NobodyScores,
            target_score: r.target_score,
        }
    }
}

impl PyRules {
    fn to_rules(&self) -> Rules {
        Rules {
            must_trump_when_partner_winning: self.must_trump_when_partner_winning,
            must_overtrump: self.must_overtrump,
            must_undertrump: self.must_undertrump,
            declarations_enabled: self.declarations_enabled,
            declarations_count_for_contract: self.declarations_count_for_contract,
            belote_counts_for_contract: self.belote_counts_for_contract,
            capot_points: self.capot_points,
            capot_takes_all_declarations: self.capot_takes_all_declarations,
            sequence_tie: if self.tie_nobody_scores {
                SequenceTie::NobodyScores
            } else {
                SequenceTie::FirstInPlayOrder
            },
            target_score: self.target_score,
        }
    }
}

fn rules_or_default(rules: Option<PyRef<'_, PyRules>>) -> Rules {
    rules.map(|r| r.to_rules()).unwrap_or_default()
}

#[pymethods]
impl PyRules {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyRules> {
        let mut r = PyRules::from(&Rules::default());
        if let Some(kw) = kwargs {
            let obj = Py::new(kw.py(), r.clone())?;
            let bound = obj.bind(kw.py());
            for (k, v) in kw.iter() {
                let name: String = k.extract()?;
                if !bound.hasattr(name.as_str())? {
                    return Err(PyValueError::new_err(format!(
                        "option de règle inconnue : {name}"
                    )));
                }
                bound.setattr(name.as_str(), v)?;
            }
            r = bound.borrow().clone();
        }
        Ok(r)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.to_rules())
    }
}

// ------------------------------------------------------------------ donne

/// Une donne de belote (voir `engine/src/deal.rs`).
#[pyclass(name = "Deal", module = "belote_ia._moteur")]
#[derive(Clone)]
struct PyDeal {
    inner: Deal,
}

#[pymethods]
impl PyDeal {
    /// Nouvelle donne, paquet mélangé à partir d'une graine.
    #[staticmethod]
    #[pyo3(signature = (seed, dealer = 0, rules = None))]
    fn from_seed(seed: u64, dealer: u8, rules: Option<PyRef<'_, PyRules>>) -> PyResult<PyDeal> {
        if dealer > 3 {
            return Err(PyValueError::new_err("le donneur doit être entre 0 et 3"));
        }
        Ok(PyDeal {
            inner: Deal::from_seed(rules_or_default(rules), dealer, seed),
        })
    }

    /// Nouvelle donne à partir d'un paquet (liste des 32 cartes dans l'ordre).
    #[staticmethod]
    #[pyo3(signature = (deck, dealer = 0, rules = None))]
    fn from_deck(deck: Vec<u8>, dealer: u8, rules: Option<PyRef<'_, PyRules>>) -> PyResult<PyDeal> {
        let cards: Vec<Card> = deck
            .into_iter()
            .map(card_from_id)
            .collect::<PyResult<_>>()?;
        if cards.len() != 32 || CardSet::from_cards(cards.iter().copied()) != CardSet::FULL {
            return Err(PyValueError::new_err(
                "le paquet doit contenir les 32 cartes une seule fois",
            ));
        }
        if dealer > 3 {
            return Err(PyValueError::new_err("le donneur doit être entre 0 et 3"));
        }
        Ok(PyDeal {
            inner: Deal::new(rules_or_default(rules), dealer, cards),
        })
    }

    /// Donne qui commence au jeu de la carte, avec 4 mains de 8 cartes imposées.
    #[staticmethod]
    #[pyo3(signature = (hands, dealer, taker, trump, rules = None))]
    fn from_hands(
        hands: Vec<Vec<u8>>,
        dealer: u8,
        taker: u8,
        trump: u8,
        rules: Option<PyRef<'_, PyRules>>,
    ) -> PyResult<PyDeal> {
        if hands.len() != 4 || dealer > 3 || taker > 3 {
            return Err(PyValueError::new_err(
                "il faut 4 mains, donneur et preneur entre 0 et 3",
            ));
        }
        let mut sets = [CardSet::EMPTY; 4];
        for (i, h) in hands.into_iter().enumerate() {
            for id in h {
                sets[i].insert(card_from_id(id)?);
            }
        }
        let all = sets.iter().fold(CardSet::EMPTY, |a, &h| a.union(h));
        if all != CardSet::FULL || sets.iter().any(|h| h.len() != 8) {
            return Err(PyValueError::new_err(
                "les 4 mains doivent avoir 8 cartes chacune, sans doublon",
            ));
        }
        Ok(PyDeal {
            inner: Deal::from_hands(
                rules_or_default(rules),
                dealer,
                sets,
                taker,
                suit_from_index(trump)?,
            ),
        })
    }

    /// Une copie indépendante de la donne (pour simuler sans toucher l'originale).
    fn copy(&self) -> PyDeal {
        self.clone()
    }

    fn __copy__(&self) -> PyDeal {
        self.clone()
    }

    #[getter]
    fn rules(&self) -> PyRules {
        PyRules::from(self.inner.rules())
    }
    #[getter]
    fn dealer(&self) -> u8 {
        self.inner.dealer()
    }
    /// "prise1", "prise2", "jeu" ou "terminee".
    #[getter]
    fn phase(&self) -> &'static str {
        phase_name(self.inner.phase())
    }
    #[getter]
    fn taker(&self) -> Option<u8> {
        self.inner.taker()
    }
    #[getter]
    fn trump(&self) -> Option<u8> {
        self.inner.trump().map(|s| s.index())
    }
    #[getter]
    fn turned_card(&self) -> Option<u8> {
        self.inner.turned_card().map(|c| c.id())
    }
    #[getter]
    fn deck(&self) -> Vec<u32> {
        self.inner.deck().iter().map(|c| c.id() as u32).collect()
    }

    fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }

    /// La place qui doit jouer, ou None si la donne est terminée.
    fn current_player(&self) -> Option<u8> {
        self.inner.current_player()
    }

    /// Les numéros des actions autorisées.
    fn legal_actions(&self) -> Vec<u32> {
        self.inner
            .legal_actions()
            .iter()
            .map(|a| a.to_id() as u32)
            .collect()
    }

    /// Applique une action (lève ValueError si elle n'est pas autorisée).
    fn apply(&mut self, action: u8) -> PyResult<()> {
        let a = action_from_id(action)?;
        self.inner
            .apply(a)
            .map_err(|e| PyValueError::new_err(format!("action refusée ({a}) : {e:?}")))
    }

    /// La main d'une place (vue complète : à réserver à l'arbitre et aux tests).
    fn hand(&self, seat: u8) -> PyResult<Vec<u32>> {
        if seat > 3 {
            return Err(PyValueError::new_err("place invalide"));
        }
        Ok(ids(self.inner.hand(seat)))
    }

    /// Les mains au début du jeu de la carte.
    fn starting_hands(&self) -> Vec<Vec<u32>> {
        self.inner
            .starting_hands()
            .iter()
            .map(|&h| ids(h))
            .collect()
    }

    /// Toutes les actions jouées : liste de (place, numéro d'action).
    fn history(&self) -> Vec<(u8, u8)> {
        self.inner
            .history()
            .iter()
            .map(|&(s, a)| (s, a.to_id()))
            .collect()
    }

    /// Le résultat de la donne (None tant qu'elle n'est pas terminée).
    fn outcome<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .outcome()
            .map(|o| outcome_dict(py, o))
            .transpose()
    }

    /// Ce que voit la place `seat` : c'est la seule chose à donner à un bot.
    ///
    /// `features` : entrée du réseau de neurones sous forme de liste (« list », par défaut),
    /// d'octets float32 à lire avec numpy.frombuffer (« bytes », plus rapide), ou pas du tout
    /// (« none », pour les bots qui n'en ont pas besoin).
    #[pyo3(signature = (seat, features="list"))]
    fn observation<'py>(
        &self,
        py: Python<'py>,
        seat: u8,
        features: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        if seat > 3 {
            return Err(PyValueError::new_err("place invalide"));
        }
        let o = self.inner.observation(seat);
        let d = PyDict::new(py);
        d.set_item("seat", o.seat)?;
        d.set_item("dealer", o.dealer)?;
        d.set_item("phase", phase_name(o.phase))?;
        d.set_item("to_play", o.to_play)?;
        d.set_item("hand", ids(o.hand))?;
        d.set_item("turned", o.turned.map(|c| c.id()))?;
        let bids: Vec<(u8, u8)> = o.bids.iter().map(|&(s, a)| (s, a.to_id())).collect();
        d.set_item("bids", bids)?;
        d.set_item("taker", o.taker)?;
        d.set_item("trump", o.trump.map(|s| s.index()))?;
        let tricks: Vec<Bound<'py, PyDict>> = o
            .tricks
            .iter()
            .map(|t| trick_dict(py, t, o.trump))
            .collect::<PyResult<_>>()?;
        d.set_item("tricks", tricks)?;
        d.set_item("current_trick", trick_dict(py, &o.current_trick, o.trump)?)?;
        let announced: Vec<Vec<String>> = o
            .announced
            .iter()
            .map(|v| v.iter().map(|k| k.to_string()).collect())
            .collect();
        d.set_item("announced", announced)?;
        let revealed: Vec<(u8, String, Vec<u32>)> = o
            .revealed
            .iter()
            .map(|(s, decl)| (*s, decl.kind.to_string(), ids(decl.cards)))
            .collect();
        d.set_item("revealed", revealed)?;
        let revealed_points: Vec<u32> = o.revealed.iter().map(|(_, decl)| decl.points()).collect();
        d.set_item("revealed_points", revealed_points)?;
        let announced_points: Vec<u32> = o
            .announced
            .iter()
            .map(|v| v.iter().map(|k| k.points()).sum())
            .collect();
        d.set_item("announced_points", announced_points)?;
        d.set_item("belote", o.belote)?;
        let mine: Vec<(String, u32, Vec<u32>)> = o
            .my_declarations
            .iter()
            .map(|decl| (decl.kind.to_string(), decl.points(), ids(decl.cards)))
            .collect();
        d.set_item("my_declarations", mine)?;
        let legal: Vec<u32> = o.legal_actions.iter().map(|a| a.to_id() as u32).collect();
        d.set_item("legal_actions", legal)?;
        // Entrée du réseau de neurones (voir engine/src/features.rs).
        let mode = features;
        if mode != "none" {
            let (feats, perm) = features::encode(&o);
            if mode == "bytes" {
                let raw: Vec<u8> = feats.iter().flat_map(|f| f.to_le_bytes()).collect();
                d.set_item("features", PyBytes::new(py, &raw))?;
            } else {
                d.set_item("features", feats)?;
            }
            d.set_item(
                "suit_perm",
                perm.iter().map(|&x| x as u32).collect::<Vec<u32>>(),
            )?;
        }
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "Deal(phase={}, donneur={}, preneur={:?}, plis={})",
            phase_name(self.inner.phase()),
            self.inner.dealer(),
            self.inner.taker(),
            self.inner.tricks().len()
        )
    }
}

// ------------------------------------------------------------------ partie

/// Une partie : suite de donnes jusqu'au score visé.
/// Un réseau de neurones calculé par le moteur Rust (fichier .bin exporté depuis PyTorch).
#[pyclass(name = "RustNet", module = "belote_ia._moteur")]
struct PyRustNet {
    net: std::sync::Arc<belote_engine::nn::Mlp>,
}

#[pymethods]
impl PyRustNet {
    #[new]
    fn new(path: &str) -> PyResult<PyRustNet> {
        let net = belote_engine::nn::Mlp::load_cached(std::path::Path::new(path))
            .map_err(PyValueError::new_err)?;
        Ok(PyRustNet { net })
    }

    #[getter]
    fn input_size(&self) -> usize {
        self.net.input_size()
    }

    /// Sorties de chaque tête pour une entrée (liste de nombres, ou octets float32).
    fn forward(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f32>>> {
        let v: Vec<f32> = if let Ok(b) = x.cast::<PyBytes>() {
            b.as_bytes()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().expect("4 octets")))
                .collect()
        } else {
            x.extract()?
        };
        if v.len() != self.net.input_size() {
            return Err(PyValueError::new_err(format!(
                "entrée de {} nombres, le réseau en attend {}",
                v.len(),
                self.net.input_size()
            )));
        }
        let net = self.net.clone();
        Ok(py.detach(move || net.forward(&v)))
    }
}

#[pyclass(name = "Match", module = "belote_ia._moteur")]
struct PyMatch {
    inner: Match,
}

#[pymethods]
impl PyMatch {
    #[new]
    #[pyo3(signature = (rules = None, first_dealer = 0))]
    fn new(rules: Option<PyRef<'_, PyRules>>, first_dealer: u8) -> PyResult<PyMatch> {
        if first_dealer > 3 {
            return Err(PyValueError::new_err("le donneur doit être entre 0 et 3"));
        }
        Ok(PyMatch {
            inner: Match::new(rules_or_default(rules), first_dealer),
        })
    }

    /// Enregistre une donne terminée.
    fn record(&mut self, deal: &PyDeal) -> PyResult<()> {
        if self.inner.is_over() {
            return Err(PyValueError::new_err("la partie est terminée"));
        }
        let o = deal
            .inner
            .outcome()
            .ok_or_else(|| PyValueError::new_err("la donne n'est pas terminée"))?;
        self.inner.record(o);
        Ok(())
    }

    #[getter]
    fn scores(&self) -> Vec<u32> {
        self.inner.scores().to_vec()
    }
    /// Le donneur de la prochaine donne.
    #[getter]
    fn dealer(&self) -> u8 {
        self.inner.dealer()
    }
    #[getter]
    fn litige_pot(&self) -> u32 {
        self.inner.litige_pot()
    }
    #[getter]
    fn deals_played(&self) -> usize {
        self.inner.deals().len()
    }
    #[getter]
    fn winner(&self) -> Option<u8> {
        self.inner.winner()
    }
    fn is_over(&self) -> bool {
        self.inner.is_over()
    }
}

// ------------------------------------------------------------------ fonctions

/// Nom d'une carte : card_name(12) → "9♦"... (notation française V D R A).
/// Notes du bot à règles pour chaque action autorisée du jeu de la carte (même ordre que
/// obs["legal_actions"]). Même calcul que heuristic.py, en plus rapide.
#[pyfunction]
#[pyo3(signature = (obs, remember=true))]
fn heuristic_card_scores(obs: &Bound<'_, PyDict>, remember: bool) -> PyResult<Vec<f64>> {
    let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        obs.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("observation incomplète : {k}")))
    };
    let seat: u8 = get("seat")?.extract()?;
    let trump: Option<u8> = get("trump")?.extract()?;
    let Some(trump) = trump else {
        return Err(PyValueError::new_err("le jeu de la carte n'a pas commencé"));
    };
    let trump = suit_from_index(trump)?;
    let to_set = |v: Vec<u8>| -> PyResult<CardSet> {
        let mut s = CardSet::EMPTY;
        for id in v {
            s.insert(card_from_id(id)?);
        }
        Ok(s)
    };
    let to_cards = |v: Vec<(u8, u8)>| -> PyResult<Vec<(u8, Card)>> {
        v.into_iter()
            .map(|(s, c)| Ok((s, card_from_id(c)?)))
            .collect()
    };
    let mut tricks = Vec::new();
    for t in get("tricks")?.try_iter()? {
        tricks.push(to_cards(t?.get_item("cards")?.extract()?)?);
    }
    let current = to_cards(get("current_trick")?.get_item("cards")?.extract()?)?;
    let revealed: Vec<(u8, String, Vec<u8>)> = get("revealed")?.extract()?;
    let revealed = revealed
        .into_iter()
        .map(|(s, _, cards)| Ok((s, to_set(cards)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let turned: Option<u8> = get("turned")?.extract()?;
    let input = belote_engine::heuristic::HeuristicInput {
        seat,
        trump,
        taker: get("taker")?.extract()?,
        hand: to_set(get("hand")?.extract()?)?,
        tricks,
        current,
        revealed,
        turned: turned.map(card_from_id).transpose()?,
        belote: get("belote")?.extract()?,
    };
    let legal: Vec<u8> = get("legal_actions")?.extract()?;
    let legal = legal
        .into_iter()
        .map(card_from_id)
        .collect::<PyResult<Vec<_>>>()?;
    Ok(belote_engine::heuristic::card_scores(
        &input, &legal, remember,
    ))
}

#[pyfunction]
fn card_name(card: u8) -> PyResult<String> {
    Ok(card_from_id(card)?.to_string())
}

/// Identifiant d'une carte à partir de son nom : "V♥", "10T", "AP"...
#[pyfunction]
fn parse_card(name: &str) -> PyResult<u8> {
    Card::parse(name)
        .map(|c| c.id())
        .ok_or_else(|| PyValueError::new_err(format!("carte inconnue : {name}")))
}

/// Description d'une action : action_name(33) → "prend".
#[pyfunction]
fn action_name(action: u8) -> PyResult<String> {
    Ok(action_from_id(action)?.to_string())
}

/// Nom d'une couleur : 0 pique, 1 cœur, 2 carreau, 3 trèfle.
#[pyfunction]
fn suit_name(suit: u8) -> PyResult<&'static str> {
    Ok(suit_from_index(suit)?.french_name())
}

/// Symbole d'une couleur : ♠ ♥ ♦ ♣.
#[pyfunction]
fn suit_symbol(suit: u8) -> PyResult<String> {
    Ok(suit_from_index(suit)?.symbol().to_string())
}

/// Points d'une carte selon l'atout.
#[pyfunction]
fn card_points(card: u8, trump: u8) -> PyResult<u32> {
    Ok(card_from_id(card)?.points(suit_from_index(trump)?))
}

/// Note de chaque carte jouable par le bot PIMC, à partir d'une observation (dictionnaire).
///
/// Renvoie une liste (carte, note) : note = écart moyen de points de donne (mon équipe −
/// l'autre) sur `worlds` répartitions imaginées des cartes cachées.
#[pyfunction]
#[pyo3(signature = (obs, worlds = 24, seed = 0, threads = 1, rules = None, belief = None))]
fn pimc_scores(
    py: Python<'_>,
    obs: &Bound<'_, PyDict>,
    worlds: usize,
    seed: u64,
    threads: usize,
    rules: Option<PyRef<'_, PyRules>>,
    belief: Option<&str>,
) -> PyResult<Vec<(u32, f64)>> {
    let input = pimc_input_from_obs(obs)?;
    let belief = belief_from_obs(obs, belief, input.seat)?;
    let rules = rules_or_default(rules);
    let params = PimcParams {
        worlds,
        seed,
        threads,
        belief,
    };
    // Le calcul peut être long : on libère Python pendant ce temps.
    let scores = py.detach(|| engine_pimc_scores(&input, &rules, &params));
    Ok(scores
        .into_iter()
        .map(|(c, v)| (c.id() as u32, v))
        .collect())
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn hybrid_setup(
    obs: &Bound<'_, PyDict>,
    net: &str,
    worlds: usize,
    seed: u64,
    threads: usize,
    rules: Option<PyRef<'_, PyRules>>,
    belief: Option<&str>,
    endgame: u32,
    humans: u8,
    infer: f32,
    infer_pool: usize,
    infer_eps: f32,
) -> PyResult<(
    PimcInput,
    belote_engine::hybrid::PublicInfo,
    Rules,
    belote_engine::hybrid::HybridParams,
)> {
    let input = pimc_input_from_obs(obs)?;
    let belief = belief_from_obs(obs, belief, input.seat)?;
    let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        obs.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("observation incomplète : {k}")))
    };
    let bids: Vec<(u8, u8)> = get("bids")?.extract()?;
    let bids = bids
        .into_iter()
        .map(|(s, a)| {
            Action::from_id(a)
                .map(|a| (s, a))
                .ok_or_else(|| PyValueError::new_err("enchère inconnue"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let announced: Vec<Vec<String>> = get("announced")?.extract()?;
    let mut ann = [false; 4];
    for (s, v) in announced.iter().enumerate().take(4) {
        ann[s] = !v.is_empty();
    }
    let turned: Option<u8> = get("turned")?.extract()?;
    let public = belote_engine::hybrid::PublicInfo {
        dealer: get("dealer")?.extract()?,
        turned: turned.map(card_from_id).transpose()?,
        bids,
        announced: ann,
    };
    let net = belote_engine::nn::Mlp::load_cached(std::path::Path::new(net))
        .map_err(PyValueError::new_err)?;
    let rules = rules_or_default(rules);
    let params = belote_engine::hybrid::HybridParams {
        worlds,
        seed,
        threads,
        belief,
        net,
        endgame,
        humans,
        infer,
        infer_pool,
        infer_eps,
    };
    Ok((input, public, rules, params))
}

/// Pour les tests : les mondes imaginés par la recherche hybride (mains actuelles des 4 joueurs
/// dans chaque monde), avec ou sans inférence.
#[pyfunction]
#[pyo3(signature = (obs, net, worlds = 32, seed = 0, threads = 1, rules = None, belief = None, endgame = 0, humans = 0, infer = 0.0, infer_pool = 3, infer_eps = 0.0))]
#[allow(clippy::too_many_arguments)]
fn hybrid_worlds(
    py: Python<'_>,
    obs: &Bound<'_, PyDict>,
    net: &str,
    worlds: usize,
    seed: u64,
    threads: usize,
    rules: Option<PyRef<'_, PyRules>>,
    belief: Option<&str>,
    endgame: u32,
    humans: u8,
    infer: f32,
    infer_pool: usize,
    infer_eps: f32,
) -> PyResult<Vec<Vec<Vec<u32>>>> {
    let (input, public, rules, params) = hybrid_setup(
        obs, net, worlds, seed, threads, rules, belief, endgame, humans, infer, infer_pool,
        infer_eps,
    )?;
    let deals =
        py.detach(|| belote_engine::hybrid::hybrid_worlds(&input, &public, &rules, &params));
    Ok(deals
        .iter()
        .map(|d| (0..4u8).map(|p| ids(d.hand(p))).collect())
        .collect())
}

/// Recherche hybride (phase 6.3) : note de chaque carte jouable, en faisant jouer la fin de
/// la donne par le réseau `net` (fichier .bin) dans `worlds` mondes imaginés.
#[pyfunction]
#[pyo3(signature = (obs, net, worlds = 32, seed = 0, threads = 1, rules = None, belief = None, endgame = 0, humans = 0, infer = 0.0, infer_pool = 3, infer_eps = 0.0))]
#[allow(clippy::too_many_arguments)]
fn hybrid_scores(
    py: Python<'_>,
    obs: &Bound<'_, PyDict>,
    net: &str,
    worlds: usize,
    seed: u64,
    threads: usize,
    rules: Option<PyRef<'_, PyRules>>,
    belief: Option<&str>,
    endgame: u32,
    humans: u8,
    infer: f32,
    infer_pool: usize,
    infer_eps: f32,
) -> PyResult<Vec<(u32, f64)>> {
    let (input, public, rules, params) = hybrid_setup(
        obs, net, worlds, seed, threads, rules, belief, endgame, humans, infer, infer_pool,
        infer_eps,
    )?;
    let scores =
        py.detach(|| belote_engine::hybrid::hybrid_scores(&input, &public, &rules, &params));
    Ok(scores
        .into_iter()
        .map(|(c, v)| (c.id() as u32, v))
        .collect())
}

/// Enchères par la recherche : note de chaque enchère possible (passer, prendre…), en faisant
/// jouer toute la suite de la donne par le réseau `net` dans `worlds` donnes imaginées.
#[pyfunction]
#[pyo3(signature = (obs, net, worlds = 32, seed = 0, threads = 1, rules = None, endgame = 0, humans = 0, infer = 0.0, infer_pool = 3, infer_eps = 0.0))]
#[allow(clippy::too_many_arguments)]
fn hybrid_bid_scores(
    py: Python<'_>,
    obs: &Bound<'_, PyDict>,
    net: &str,
    worlds: usize,
    seed: u64,
    threads: usize,
    rules: Option<PyRef<'_, PyRules>>,
    endgame: u32,
    humans: u8,
    infer: f32,
    infer_pool: usize,
    infer_eps: f32,
) -> PyResult<Vec<(u32, f64)>> {
    let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        obs.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("observation incomplète : {k}")))
    };
    let bids: Vec<(u8, u8)> = get("bids")?.extract()?;
    let bids = bids
        .into_iter()
        .map(|(s, a)| {
            Action::from_id(a)
                .map(|a| (s, a))
                .ok_or_else(|| PyValueError::new_err("enchère inconnue"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let hand: Vec<u8> = get("hand")?.extract()?;
    let mut hs = CardSet::EMPTY;
    for c in hand {
        hs.insert(card_from_id(c)?);
    }
    let turned: Option<u8> = get("turned")?.extract()?;
    let turned = turned.ok_or_else(|| {
        PyValueError::new_err("pas de carte retournée : ce ne sont pas les enchères")
    })?;
    let info = belote_engine::hybrid::BiddingInfo {
        seat: get("seat")?.extract()?,
        dealer: get("dealer")?.extract()?,
        hand: hs,
        turned: card_from_id(turned)?,
        bids,
    };
    let net = belote_engine::nn::Mlp::load_cached(std::path::Path::new(net))
        .map_err(PyValueError::new_err)?;
    let rules = rules_or_default(rules);
    let params = belote_engine::hybrid::HybridParams {
        worlds,
        seed,
        threads,
        belief: None,
        net,
        endgame,
        humans,
        infer,
        infer_pool,
        infer_eps,
    };
    let scores = py.detach(|| belote_engine::hybrid::hybrid_bid_scores(&info, &rules, &params));
    Ok(scores
        .into_iter()
        .map(|(a, v)| (a.to_id() as u32, v))
        .collect())
}

/// Répartitions des cartes imaginées par le PIMC (pour vérifier et mesurer le tirage des
/// mondes, avec ou sans réseau de croyance). Renvoie, pour chaque monde, les 4 mains.
#[pyfunction]
#[pyo3(signature = (obs, n = 100, seed = 0, rules = None, belief = None))]
fn pimc_sample_worlds(
    obs: &Bound<'_, PyDict>,
    n: usize,
    seed: u64,
    rules: Option<PyRef<'_, PyRules>>,
    belief: Option<&str>,
) -> PyResult<Vec<Vec<Vec<u32>>>> {
    let input = pimc_input_from_obs(obs)?;
    let belief = belief_from_obs(obs, belief, input.seat)?;
    let rules = rules_or_default(rules);
    let inf = belote_engine::pimc::infer(&input, &rules);
    let mut rng = belote_engine::rng::Rng::new(seed);
    Ok((0..n)
        .filter_map(|_| {
            belote_engine::pimc::sample_world_with(&input, &inf, belief.as_ref(), &mut rng)
        })
        .map(|w| {
            w.iter()
                .map(|h| h.iter().map(|c| c.id() as u32).collect())
                .collect()
        })
        .collect())
}

/// Ce que sait le joueur (pour le PIMC), lu dans son observation.
fn pimc_input_from_obs(obs: &Bound<'_, PyDict>) -> PyResult<PimcInput> {
    let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        obs.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("observation incomplète : {k}")))
    };
    let seat: u8 = get("seat")?.extract()?;
    let trump: Option<u8> = get("trump")?.extract()?;
    let taker: Option<u8> = get("taker")?.extract()?;
    let (Some(trump), Some(taker)) = (trump, taker) else {
        return Err(PyValueError::new_err("le jeu de la carte n'a pas commencé"));
    };
    let trump = suit_from_index(trump)?;
    let to_set = |v: Vec<u8>| -> PyResult<CardSet> {
        let mut s = CardSet::EMPTY;
        for id in v {
            s.insert(card_from_id(id)?);
        }
        Ok(s)
    };
    let hand = to_set(get("hand")?.extract()?)?;
    let parse_trick = |t: &Bound<'_, PyAny>| -> PyResult<Trick> {
        let leader: u8 = t.get_item("leader")?.extract()?;
        let cards: Vec<(u8, u8)> = t.get_item("cards")?.extract()?;
        let mut tr = Trick::new(leader);
        for (s, c) in cards {
            tr.cards.push((s, card_from_id(c)?));
        }
        Ok(tr)
    };
    let mut tricks = Vec::new();
    for t in get("tricks")?.try_iter()? {
        tricks.push(parse_trick(&t?)?);
    }
    let current = parse_trick(&get("current_trick")?)?.cards;
    let mut played = CardSet::EMPTY;
    for t in &tricks {
        for &(_, c) in &t.cards {
            played.insert(c);
        }
    }
    for &(_, c) in &current {
        played.insert(c);
    }

    let mut known = [CardSet::EMPTY; 4];
    let mut valid = [0u32; 2];
    let revealed: Vec<(u8, String, Vec<u8>)> = get("revealed")?.extract()?;
    let revealed_points: Vec<u32> = get("revealed_points")?.extract()?;
    for ((s, _, cards), pts) in revealed.into_iter().zip(revealed_points) {
        valid[(s % 2) as usize] += pts;
        if s != seat {
            known[s as usize] = known[s as usize].union(to_set(cards)?.minus(played));
        }
    }
    let turned: Option<u8> = get("turned")?.extract()?;
    if let Some(t) = turned {
        let t = card_from_id(t)?;
        if taker != seat && !played.contains(t) {
            known[taker as usize].insert(t);
        }
    }
    let belote_info: Option<(u8, u8)> = get("belote")?.extract()?;
    let mut belote = [0u32; 2];
    if let Some((s, count)) = belote_info {
        belote[(s % 2) as usize] = 20;
        if s != seat && count == 1 {
            for r in [belote_engine::Rank::King, belote_engine::Rank::Queen] {
                let c = Card::new(r, trump);
                if !played.contains(c) {
                    known[s as usize].insert(c);
                }
            }
        }
    } else {
        // Si j'ai le roi et la dame d'atout, la belote est pour mon équipe.
        let k = Card::new(belote_engine::Rank::King, trump);
        let q = Card::new(belote_engine::Rank::Queen, trump);
        if hand.contains(k) && hand.contains(q) {
            belote[(seat % 2) as usize] = 20;
        }
    }
    let announced_points: Vec<u32> = get("announced_points")?.extract()?;
    let mut announced = [0u32; 2];
    for (s, p) in announced_points.iter().enumerate() {
        announced[s % 2] += p;
    }
    // Les cartes connues ne peuvent pas être aussi dans ma main.
    for k in known.iter_mut() {
        *k = k.minus(hand);
    }

    let input = PimcInput {
        seat,
        taker,
        trump,
        hand,
        tricks,
        current,
        known,
        valid_declarations: valid,
        announced_declarations: announced,
        belote,
    };
    Ok(input)
}

/// Croyance donnée par le réseau de croyance `path` (fichier .bin), s'il est indiqué.
fn belief_from_obs(
    obs: &Bound<'_, PyDict>,
    path: Option<&str>,
    seat: u8,
) -> PyResult<Option<belote_engine::pimc::Belief>> {
    let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        obs.get_item(k)?
            .ok_or_else(|| PyValueError::new_err(format!("observation incomplète : {k}")))
    };
    // Le réseau de croyance lit la même entrée que le réseau de jeu.
    Ok(match path {
        None => None,
        Some(path) => {
            let net = belote_engine::nn::Mlp::load_cached(std::path::Path::new(path))
                .map_err(PyValueError::new_err)?;
            let feats = get("features")?;
            let feats: Vec<f32> = if let Ok(b) = feats.cast::<PyBytes>() {
                b.as_bytes()
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().expect("4 octets")))
                    .collect()
            } else {
                feats.extract()?
            };
            let perm: Vec<u8> = get("suit_perm")?.extract()?;
            let perm: [u8; 4] = perm
                .try_into()
                .map_err(|_| PyValueError::new_err("suit_perm : 4 nombres attendus"))?;
            if feats.len() != net.input_size() {
                return Err(PyValueError::new_err(
                    "réseau de croyance : taille d'entrée incorrecte",
                ));
            }
            Some(belote_engine::pimc::belief_from_net(
                &net, &feats, &perm, seat,
            ))
        }
    })
}

/// Numéro d'action « canonique » (couleurs renumérotées, atout = couleur 0) pour le réseau.
#[pyfunction]
fn canonical_action(action: u8, suit_perm: [u8; 4]) -> PyResult<u32> {
    Ok(features::canonical_action(action_from_id(action)?, &suit_perm) as u32)
}

/// Inverse de canonical_action.
#[pyfunction]
fn action_from_canonical(action: u8, suit_perm: [u8; 4]) -> PyResult<u32> {
    features::action_from_canonical(action, &suit_perm)
        .map(|a| a.to_id() as u32)
        .ok_or_else(|| PyValueError::new_err("action canonique invalide"))
}

#[pymodule]
fn _moteur(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRules>()?;
    m.add_class::<PyDeal>()?;
    m.add_class::<PyMatch>()?;
    m.add_class::<PyRustNet>()?;
    m.add_function(wrap_pyfunction!(card_name, m)?)?;
    m.add_function(wrap_pyfunction!(heuristic_card_scores, m)?)?;
    m.add_function(wrap_pyfunction!(pimc_sample_worlds, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_scores, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_worlds, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_bid_scores, m)?)?;
    m.add_function(wrap_pyfunction!(parse_card, m)?)?;
    m.add_function(wrap_pyfunction!(action_name, m)?)?;
    m.add_function(wrap_pyfunction!(suit_name, m)?)?;
    m.add_function(wrap_pyfunction!(suit_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(card_points, m)?)?;
    m.add_function(wrap_pyfunction!(pimc_scores, m)?)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    // Vrai si le moteur a été compilé sans `--release` (non optimisé, environ 30 fois plus lent).
    m.add("DEBUG_BUILD", cfg!(debug_assertions))?;
    m.add("FEATURE_SIZE", FEATURE_SIZE)?;
    m.add_function(wrap_pyfunction!(canonical_action, m)?)?;
    m.add_function(wrap_pyfunction!(action_from_canonical, m)?)?;
    m.add("PASS", Action::Pass.to_id())?;
    m.add("TAKE", Action::Take.to_id())?;
    m.add("TAKE_SUIT_BASE", Action::TakeSuit(Suit::Spades).to_id())?;
    m.add("DECLARE_YES", Action::Declare(true).to_id())?;
    m.add("DECLARE_NO", Action::Declare(false).to_id())?;
    Ok(())
}
