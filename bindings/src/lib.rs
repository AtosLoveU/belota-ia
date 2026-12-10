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

use belote_engine::scoring::OutcomeKind;
use belote_engine::{
    Action, Card, CardSet, Deal, DealOutcome, Match, Phase, Rules, SequenceTie, Suit, Trick,
    NUM_ACTIONS,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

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
    fn observation<'py>(&self, py: Python<'py>, seat: u8) -> PyResult<Bound<'py, PyDict>> {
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
        d.set_item("belote", o.belote)?;
        let mine: Vec<(String, u32, Vec<u32>)> = o
            .my_declarations
            .iter()
            .map(|decl| (decl.kind.to_string(), decl.points(), ids(decl.cards)))
            .collect();
        d.set_item("my_declarations", mine)?;
        let legal: Vec<u32> = o.legal_actions.iter().map(|a| a.to_id() as u32).collect();
        d.set_item("legal_actions", legal)?;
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

#[pymodule]
fn _moteur(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRules>()?;
    m.add_class::<PyDeal>()?;
    m.add_class::<PyMatch>()?;
    m.add_function(wrap_pyfunction!(card_name, m)?)?;
    m.add_function(wrap_pyfunction!(parse_card, m)?)?;
    m.add_function(wrap_pyfunction!(action_name, m)?)?;
    m.add_function(wrap_pyfunction!(suit_name, m)?)?;
    m.add_function(wrap_pyfunction!(suit_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(card_points, m)?)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("PASS", Action::Pass.to_id())?;
    m.add("TAKE", Action::Take.to_id())?;
    m.add("TAKE_SUIT_BASE", Action::TakeSuit(Suit::Spades).to_id())?;
    m.add("DECLARE_YES", Action::Declare(true).to_id())?;
    m.add("DECLARE_NO", Action::Declare(false).to_id())?;
    Ok(())
}
