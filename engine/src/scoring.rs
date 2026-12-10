//! Le calcul des points d'une donne.
//!
//! Cette partie est une fonction « pure » : elle reçoit des nombres et renvoie un
//! résultat, sans rien modifier d'autre. C'est facile à tester.
//!
//! - Contrat : on additionne points des cartes + annonces valides + belote (selon
//!   les options). Le preneur doit avoir **strictement plus** que la défense.
//! - Réussi : chaque équipe marque ses points.
//! - Dedans : la défense marque 162 + toutes les annonces valides + sa belote ;
//!   le preneur ne garde que sa belote (elle est « imprenable »).
//! - Litige (égalité) : la défense marque ses points ; ceux du preneur sont mis en
//!   attente et iront à l'équipe qui gagnera la donne suivante.
//! - Capot (une équipe fait les 8 plis) : 252 + annonces (voir `Rules`) + belote ;
//!   l'autre équipe ne garde que sa belote.

use crate::rules::Rules;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutcomeKind {
    /// Contrat réussi.
    Made,
    /// Contrat chuté.
    Dedans,
    /// Égalité.
    Litige,
    /// Une équipe a fait tous les plis.
    Capot { team: u8 },
    /// Tout le monde a passé : on redistribue.
    Redeal,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DealOutcome {
    pub kind: OutcomeKind,
    /// L'équipe du preneur (aucune si redistribution).
    pub taker_team: Option<u8>,
    pub contract_made: bool,
    /// Points marqués par chaque équipe sur cette donne.
    pub points: [u32; 2],
    /// Points mis en attente (litige).
    pub litige_points: u32,
    /// Détail : points des cartes (10 de der compris).
    pub card_points: [u32; 2],
    /// Détail : annonces valides (seule une équipe peut en avoir).
    pub declaration_points: [u32; 2],
    /// Détail : belote-rebelote.
    pub belote_points: [u32; 2],
    /// Totaux utilisés pour décider si le contrat est rempli.
    pub contract_totals: [u32; 2],
}

impl DealOutcome {
    pub fn redeal() -> DealOutcome {
        DealOutcome {
            kind: OutcomeKind::Redeal,
            taker_team: None,
            contract_made: false,
            points: [0, 0],
            litige_points: 0,
            card_points: [0, 0],
            declaration_points: [0, 0],
            belote_points: [0, 0],
            contract_totals: [0, 0],
        }
    }

    /// L'équipe qui « gagne » la donne (pour récupérer un litige en attente).
    pub fn winning_team(&self) -> Option<u8> {
        let t = self.taker_team?;
        match self.kind {
            OutcomeKind::Made => Some(t),
            OutcomeKind::Dedans => Some(1 - t),
            OutcomeKind::Capot { team } => Some(team),
            OutcomeKind::Litige | OutcomeKind::Redeal => None,
        }
    }
}

/// Les informations nécessaires pour compter une donne terminée.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScoreInput {
    pub taker_team: u8,
    /// Points des cartes, 10 de der compris (total 162).
    pub card_points: [u32; 2],
    pub tricks_won: [u8; 2],
    /// Annonces valides (celles de l'équipe qui a la meilleure annonce).
    pub valid_declarations: [u32; 2],
    /// Toutes les annonces faites, valides ou non (utile pour le capot).
    pub announced_declarations: [u32; 2],
    /// Belote-rebelote (20 pour l'équipe qui l'a).
    pub belote: [u32; 2],
}

pub fn score_deal(rules: &Rules, input: &ScoreInput) -> DealOutcome {
    let t = input.taker_team as usize;
    let d = 1 - t;
    let cards = input.card_points;
    let valid = input.valid_declarations;
    let bel = input.belote;

    let mut out = DealOutcome {
        kind: OutcomeKind::Made,
        taker_team: Some(input.taker_team),
        contract_made: true,
        points: [0, 0],
        litige_points: 0,
        card_points: cards,
        declaration_points: valid,
        belote_points: bel,
        contract_totals: [0, 0],
    };

    // Capot
    for c in 0..2usize {
        if input.tricks_won[c] == 8 {
            let o = 1 - c;
            let decl = if rules.capot_takes_all_declarations {
                input.announced_declarations[0] + input.announced_declarations[1]
            } else {
                valid[c]
            };
            out.kind = OutcomeKind::Capot { team: c as u8 };
            out.contract_made = c == t;
            out.points[c] = rules.capot_points + decl + bel[c];
            out.points[o] = bel[o];
            out.declaration_points = [0, 0];
            out.declaration_points[c] = decl;
            return out;
        }
    }

    // Totaux pour le contrat
    let total = |team: usize| {
        cards[team]
            + if rules.declarations_count_for_contract {
                valid[team]
            } else {
                0
            }
            + if rules.belote_counts_for_contract {
                bel[team]
            } else {
                0
            }
    };
    out.contract_totals = [total(0), total(1)];
    let (tt, td) = (total(t), total(d));

    if tt > td {
        out.points[t] = cards[t] + valid[t] + bel[t];
        out.points[d] = cards[d] + valid[d] + bel[d];
    } else if tt < td {
        out.kind = OutcomeKind::Dedans;
        out.contract_made = false;
        out.points[d] = cards[0] + cards[1] + valid[0] + valid[1] + bel[d];
        out.points[t] = bel[t];
    } else {
        out.kind = OutcomeKind::Litige;
        out.contract_made = false;
        out.points[d] = cards[d] + valid[d] + bel[d];
        out.points[t] = bel[t];
        out.litige_points = cards[t] + valid[t];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(card_t: u32, valid: [u32; 2], belote: [u32; 2]) -> ScoreInput {
        ScoreInput {
            taker_team: 0,
            card_points: [card_t, 162 - card_t],
            tricks_won: [4, 4],
            valid_declarations: valid,
            announced_declarations: valid,
            belote,
        }
    }

    #[test]
    fn contrat_simple() {
        let r = Rules::default();
        assert_eq!(
            score_deal(&r, &input(82, [0, 0], [0, 0])).kind,
            OutcomeKind::Made
        );
        assert_eq!(
            score_deal(&r, &input(81, [0, 0], [0, 0])).kind,
            OutcomeKind::Litige
        );
        let o = score_deal(&r, &input(80, [0, 0], [0, 0]));
        assert_eq!(o.kind, OutcomeKind::Dedans);
        assert_eq!(o.points, [0, 162]);
    }

    #[test]
    fn exemple_1_cinquante_en_defense() {
        // La défense a un cinquante : le preneur doit faire au moins 107.
        let r = Rules::default();
        assert_eq!(
            score_deal(&r, &input(107, [0, 50], [0, 0])).kind,
            OutcomeKind::Made
        );
        assert_eq!(
            score_deal(&r, &input(106, [0, 50], [0, 0])).kind,
            OutcomeKind::Litige
        );
        let o = score_deal(&r, &input(105, [0, 50], [0, 0]));
        assert_eq!(o.kind, OutcomeKind::Dedans);
        assert_eq!(o.points, [0, 162 + 50]);
    }

    #[test]
    fn exemple_2_tierce_du_preneur() {
        // Le preneur a une tierce : il doit faire au moins 72.
        let r = Rules::default();
        let o = score_deal(&r, &input(72, [20, 0], [0, 0]));
        assert_eq!(o.kind, OutcomeKind::Made);
        assert_eq!(o.points, [92, 90]);
        assert_eq!(
            score_deal(&r, &input(71, [20, 0], [0, 0])).kind,
            OutcomeKind::Litige
        );
    }

    #[test]
    fn dedans_avec_belote_imprenable() {
        let r = Rules::default();
        // Le preneur a une tierce et la belote mais ne fait que 50 points de cartes.
        let o = score_deal(&r, &input(50, [20, 0], [20, 0]));
        assert_eq!(o.kind, OutcomeKind::Dedans);
        assert_eq!(o.points, [20, 162 + 20]);
    }

    #[test]
    fn litige_points_en_attente() {
        let r = Rules::default();
        let o = score_deal(&r, &input(81, [0, 0], [0, 0]));
        assert_eq!(o.points, [0, 81]);
        assert_eq!(o.litige_points, 81);
    }

    #[test]
    fn capot_du_preneur_prend_toutes_les_annonces() {
        let r = Rules::default();
        let i = ScoreInput {
            taker_team: 0,
            card_points: [162, 0],
            tricks_won: [8, 0],
            valid_declarations: [0, 50],
            announced_declarations: [20, 50],
            belote: [0, 20],
        };
        let o = score_deal(&r, &i);
        assert_eq!(o.kind, OutcomeKind::Capot { team: 0 });
        assert!(o.contract_made);
        assert_eq!(o.points, [252 + 70, 20]);
    }

    #[test]
    fn capot_de_la_defense() {
        let r = Rules::default();
        let i = ScoreInput {
            taker_team: 0,
            card_points: [0, 162],
            tricks_won: [0, 8],
            valid_declarations: [20, 0],
            announced_declarations: [20, 0],
            belote: [20, 0],
        };
        let o = score_deal(&r, &i);
        assert_eq!(o.kind, OutcomeKind::Capot { team: 1 });
        assert!(!o.contract_made);
        assert_eq!(o.points, [20, 252 + 20]);
    }
}
