//! Les options de règles (« règles maison »).
//!
//! Toutes les variantes sont regroupées ici. Les valeurs par défaut correspondent
//! aux règles choisies pour le projet (voir `docs/REGLES.md`).

/// Que faire quand deux joueurs d'équipes différentes ont une suite identique
/// (même longueur, même hauteur, aucune à l'atout) ?
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceTie {
    /// Le premier joueur dans l'ordre de jeu (à partir de la droite du donneur) l'emporte.
    FirstInPlayOrder,
    /// Personne ne marque ses annonces.
    NobodyScores,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rules {
    /// Obligation de couper quand on ne peut pas fournir et que le partenaire est maître.
    /// Projet : `false` (on peut se défausser).
    pub must_trump_when_partner_winning: bool,
    /// Obligation de monter à l'atout (sur un atout demandé ou sur une coupe adverse).
    /// Projet : `true`.
    pub must_overtrump: bool,
    /// Obligation de « pisser » : mettre un atout plus petit si on ne peut pas monter
    /// sur la coupe adverse. Projet : `true`.
    pub must_undertrump: bool,
    /// Jouer avec les annonces (tierce, cinquante, cent, carrés). La belote-rebelote
    /// compte toujours.
    pub declarations_enabled: bool,
    /// Les annonces valides comptent pour savoir si le contrat est rempli. Projet : `true`.
    pub declarations_count_for_contract: bool,
    /// La belote-rebelote compte pour savoir si le contrat est rempli. Projet : `true`.
    pub belote_counts_for_contract: bool,
    /// Points d'un capot (152 + 10 de der + 90 de bonus). Projet : 252.
    pub capot_points: u32,
    /// En cas de capot, l'équipe qui fait tous les plis marque toutes les annonces
    /// faites (les siennes et celles des adversaires). Projet : `true`.
    /// Si `false` (règle Pagat), elle ne marque que ses annonces valides.
    pub capot_takes_all_declarations: bool,
    /// Égalité parfaite de suites entre deux équipes.
    pub sequence_tie: SequenceTie,
    /// Score à atteindre pour gagner la partie. Projet : 501 (modifiable).
    pub target_score: u32,
}

impl Default for Rules {
    fn default() -> Rules {
        Rules {
            must_trump_when_partner_winning: false,
            must_overtrump: true,
            must_undertrump: true,
            declarations_enabled: true,
            declarations_count_for_contract: true,
            belote_counts_for_contract: true,
            capot_points: 252,
            capot_takes_all_declarations: true,
            sequence_tie: SequenceTie::FirstInPlayOrder,
            target_score: 501,
        }
    }
}
