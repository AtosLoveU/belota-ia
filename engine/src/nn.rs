//! Réseaux de neurones calculés directement dans le moteur (sans Python ni PyTorch).
//!
//! L'entraînement se fait toujours avec PyTorch ; les poids appris sont ensuite exportés dans
//! un petit fichier `.bin` (voir python/belote_ia/neural/export.py), que ce module sait lire et
//! utiliser. C'est indispensable pour la recherche (phase 6) : elle interroge le réseau des
//! dizaines de milliers de fois par coup, et un aller-retour vers Python à chaque fois serait
//! beaucoup trop lent.
//!
//! Forme d'un réseau : un « tronc » de couches suivies chacune d'un ReLU (on garde les valeurs
//! positives, on met les négatives à 0), puis une ou plusieurs « têtes » (couches finales sans
//! ReLU) qui lisent toutes la sortie du tronc. BeloteNet : tronc de 3 couches, têtes
//! « politique » (40 notes) et « valeur » (1 nombre). Réseau de croyance : tronc de 2 couches,
//! une tête de 96 nombres (32 cartes × 3 joueurs).
//!
//! Format du fichier (petit-boutiste) :
//!   "BLNN", version (u32 = 1), nombre de couches du tronc (u32), nombre de têtes (u32),
//!   puis pour chaque couche : sorties (u32), entrées (u32), poids (f32, sorties × entrées,
//!   ligne par ligne comme dans PyTorch), biais (f32, sorties).

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

/// Une couche : sortie = poids × entrée + biais.
#[derive(Clone, Debug)]
pub struct Dense {
    pub inputs: usize,
    pub outputs: usize,
    /// Poids rangés « par entrée » : wt[i * outputs + j] = poids de l'entrée i vers la sortie j.
    /// Ainsi, chaque entrée non nulle ajoute une ligne contiguë à la sortie (calcul très rapide,
    /// et on saute les entrées nulles, nombreuses : cartes absentes, valeurs coupées par le ReLU).
    wt: Vec<f32>,
    bias: Vec<f32>,
}

impl Dense {
    fn forward(&self, x: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(&self.bias);
        for (i, &xi) in x.iter().enumerate() {
            if xi != 0.0 {
                let row = &self.wt[i * self.outputs..(i + 1) * self.outputs];
                for (o, &w) in out.iter_mut().zip(row) {
                    *o += xi * w;
                }
            }
        }
    }
}

/// Réseaux déjà chargés : chemin → (date de modification du fichier, réseau).
type NetCache = HashMap<std::path::PathBuf, (std::time::SystemTime, Arc<Mlp>)>;

#[derive(Clone, Debug)]
pub struct Mlp {
    pub trunk: Vec<Dense>,
    pub heads: Vec<Dense>,
}

impl Mlp {
    pub fn input_size(&self) -> usize {
        self.trunk.first().map_or(0, |l| l.inputs)
    }

    /// Calcule les sorties de chaque tête.
    pub fn forward(&self, x: &[f32]) -> Vec<Vec<f32>> {
        assert_eq!(x.len(), self.input_size(), "taille d'entrée du réseau");
        let mut h = x.to_vec();
        let mut tmp = Vec::new();
        for layer in &self.trunk {
            layer.forward(&h, &mut tmp);
            for v in tmp.iter_mut() {
                *v = v.max(0.0);
            }
            std::mem::swap(&mut h, &mut tmp);
        }
        self.heads
            .iter()
            .map(|head| {
                let mut o = Vec::new();
                head.forward(&h, &mut o);
                o
            })
            .collect()
    }

    pub fn from_bytes(b: &[u8]) -> Result<Mlp, String> {
        let mut r = Reader { b, pos: 0 };
        if r.take(4)? != b"BLNN" {
            return Err("ce n'est pas un fichier de réseau (BLNN)".into());
        }
        let version = r.u32()?;
        if version != 1 {
            return Err(format!("version de fichier inconnue : {version}"));
        }
        let n_trunk = r.u32()? as usize;
        let n_heads = r.u32()? as usize;
        let mut layers = Vec::new();
        for _ in 0..n_trunk + n_heads {
            let outputs = r.u32()? as usize;
            let inputs = r.u32()? as usize;
            let w = r.f32s(outputs * inputs)?;
            let bias = r.f32s(outputs)?;
            // Transposition : ligne par sortie (PyTorch) → ligne par entrée.
            let mut wt = vec![0.0; inputs * outputs];
            for j in 0..outputs {
                for i in 0..inputs {
                    wt[i * outputs + j] = w[j * inputs + i];
                }
            }
            layers.push(Dense {
                inputs,
                outputs,
                wt,
                bias,
            });
        }
        if r.pos != b.len() {
            return Err("données en trop à la fin du fichier".into());
        }
        let heads = layers.split_off(n_trunk);
        let net = Mlp {
            trunk: layers,
            heads,
        };
        let mut width = net.input_size();
        for l in &net.trunk {
            if l.inputs != width {
                return Err("tailles de couches incohérentes".into());
            }
            width = l.outputs;
        }
        if net.heads.iter().any(|h| h.inputs != width) {
            return Err("tailles des têtes incohérentes".into());
        }
        Ok(net)
    }

    pub fn load(path: &Path) -> Result<Mlp, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Mlp::from_bytes(&b)
    }

    /// Chargement avec mémoire : un fichier n'est lu qu'une fois par programme (tant qu'il ne
    /// change pas de date de modification).
    pub fn load_cached(path: &Path) -> Result<Arc<Mlp>, String> {
        static CACHE: OnceLock<Mutex<NetCache>> = OnceLock::new();
        let modified = std::fs::metadata(path)
            .and_then(|m| m.modified())
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some((t, net)) = cache.lock().expect("cache").get(path) {
            if *t == modified {
                return Ok(net.clone());
            }
        }
        let net = Arc::new(Mlp::load(path)?);
        cache
            .lock()
            .expect("cache")
            .insert(path.to_path_buf(), (modified, net.clone()));
        Ok(net)
    }
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos + n;
        if end > self.b.len() {
            return Err("fichier de réseau tronqué".into());
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 octets"),
        ))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let raw = self.take(n * 4)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 octets")))
            .collect())
    }
}

/// Probabilités à partir de notes (softmax) : exp(note) normalisé pour faire 1.
pub fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(outputs: u32, inputs: u32, w: &[f32], b: &[f32]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend(outputs.to_le_bytes());
        v.extend(inputs.to_le_bytes());
        for x in w.iter().chain(b) {
            v.extend(x.to_le_bytes());
        }
        v
    }

    #[test]
    fn petit_reseau_calcule_a_la_main() {
        // Tronc : 2 entrées → 2 sorties (ReLU) ; tête : 2 → 1.
        let mut f = b"BLNN".to_vec();
        for x in [1u32, 1, 1] {
            f.extend(x.to_le_bytes());
        }
        f.extend(layer(2, 2, &[1.0, 2.0, -1.0, 1.0], &[0.5, 0.0]));
        f.extend(layer(1, 2, &[3.0, 10.0], &[1.0]));
        let net = Mlp::from_bytes(&f).unwrap();
        // x = (1, 2) : tronc = (1+4+0,5 ; -1+2) = (5,5 ; 1) ; tête = 3×5,5 + 10×1 + 1 = 27,5
        assert_eq!(net.forward(&[1.0, 2.0]), vec![vec![27.5]]);
        // x = (2, 0) : tronc = (2,5 ; -2 → 0 par le ReLU) ; tête = 7,5 + 1
        assert_eq!(net.forward(&[2.0, 0.0]), vec![vec![8.5]]);
        assert!(Mlp::from_bytes(&f[..f.len() - 1]).is_err());
    }
}
