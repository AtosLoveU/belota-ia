# belota-ia

Création d'un bot IA capable de jouer à la **belote classique avec annonces**, et de s'améliorer.

L'objectif final est une IA « hybride » (réseaux de neurones + recherche), capable de bien jouer
avec un partenaire humain imparfait. Le projet avance par phases, chacune documentée.

## Où en est le projet

| Phase | Contenu | État |
|---|---|---|
| 0 | Moteur de règles en Rust + tests | ✅ terminé |
| 0b | Pont Python ↔ Rust | ✅ terminé |
| 2a | Page web locale pour jouer (humains et bots) | ✅ terminé |
| 1 | Bot à règles + profils de « faux humains » + enregistrement des parties | ✅ terminé |
| 2b | Onglet Laboratoire : statistiques, duels, relecture des donnes | ✅ terminé |
| 3 | Arène : classement Elo des bots, mesure avec partenaire humain | ✅ terminé |
| 4 | Bot PIMC : solveur à cartes visibles en Rust + échantillonnage des mains | ✅ terminé |
| 5 | Réseau de neurones : imitation du PIMC puis renforcement (self-play) | ✅ terminé (2e de l'arène, derrière le PIMC) |
| 6 | IA hybride (niveau 5) : réseau dans le moteur, réseau de croyance, recherche guidée | 🔧 en cours (6.1 à 6.5 faits) |

## Structure

```
belota-ia/
├── Cargo.toml          # espace de travail Rust
├── pyproject.toml      # paquet Python (compilé avec maturin)
├── engine/             # moteur de règles (Rust)
│   ├── src/            # code du moteur
│   ├── tests/          # tests automatiques
│   └── examples/       # petits programmes (ex. mesure de vitesse)
├── bindings/           # pont Python ↔ Rust (PyO3)
├── python/
│   ├── belote_ia/      # paquet Python : moteur, agents, tables de jeu
│   │   ├── heuristic.py   # bot à règles et profils de faux humains
│   │   ├── knowledge.py   # comptage des cartes et déductions
│   │   ├── evaluation.py  # duels en donnes dupliquées
│   │   ├── arena.py       # tournois et classement Elo
│   │   ├── stats.py       # statistiques du Laboratoire
│   │   ├── records.py     # enregistrement des parties (SQLite)
│   │   └── web/        # interface web (serveur + page)
│   └── tests/          # tests Python (pytest)
└── docs/
    ├── GUIDE.md        # comment chaque partie est construite, et pourquoi
    ├── REGLES.md       # les règles exactes appliquées par le moteur
    └── GLOSSAIRE.md    # les termes techniques expliqués simplement
```

## Lancer

Prérequis : [Rust](https://rustup.rs) et Python 3.10 ou plus récent.

Moteur Rust seul :

```bash
cargo test                                         # tests du moteur
cargo run --release --example bench_aleatoire      # vitesse du moteur + statistiques
cargo run --release --example bench_solveur        # vitesse du solveur à cartes visibles
```

Paquet Python (une seule fois : créer l'environnement et installer les outils) :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # sous Linux/macOS : source .venv/bin/activate
pip install maturin pytest
```

Puis, à chaque modification du code Rust :

```powershell
maturin develop --release            # compile le moteur et l'installe dans l'environnement
pytest                               # tests Python
```

### Jouer dans le navigateur

Une seule fois : `python -m pip install fastapi "uvicorn[standard]"`. Puis :

```powershell
python -m belote_ia.web
```

Ouvrir http://localhost:8000. Les amis sur le même Wi-Fi utilisent l'adresse « réseau local »
affichée au démarrage. Chaque place peut être un humain ou un bot ; le score visé se règle
à la création de la partie.

Les parties jouées sont enregistrées dans `data/belota.db` (option `--no-record` pour ne pas
enregistrer). L'onglet **Laboratoire** affiche les statistiques, lance des duels entre bots et
permet de revoir chaque donne avec l'avis du bot « Règles ».

### Comparer deux bots

```powershell
python -m belote_ia.evaluation regles moyen 1000
```

Bots disponibles : `aleatoire`, `regles`, `bon`, `moyen`, `debutant`, `prudent`, `audacieux`,
`distrait`, et `pimc` (le plus fort, plus lent).

### Classer tous les bots (arène)

```powershell
python -m belote_ia.arena --deals 200
```

Fait jouer toutes les paires de bots en parallèle (un duel par cœur du processeur) et affiche le
classement Elo. Aussi disponible dans le Laboratoire, page « Classement des bots ».

### Entraîner le réseau de neurones (phase 5)

Une seule fois : installer PyTorch avec la prise en charge de la carte graphique. Prendre la
commande sur [pytorch.org](https://pytorch.org/get-started/locally/) (Windows · Pip · Python ·
la version CUDA la plus récente), par exemple :

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Le plus simple : le **Laboratoire, page « Entraînement »**, permet de lancer les trois étapes
ci-dessous avec tous leurs réglages, affiche une estimation de la durée, une barre de progression
et permet de les arrêter proprement. L'estimation part des composants du PC ; le bouton « Mesurer
la vitesse de ce PC » (≈ 45 s) la rend précise.

Ou, dans un terminal, dans l'ordre :

```powershell
maturin develop --release                                  # moteur à jour
python -m belote_ia.neural.datagen --deals 20000           # 1. le bot PIMC joue, on enregistre ses choix
python -m belote_ia.neural.train --epochs 15               # 2. le réseau apprend à l'imiter
python -m belote_ia.neural.selfplay --iterations 300       # 3. il progresse en jouant (self-play)
```

Les réseaux sont enregistrés dans `models/` (non envoyé sur GitHub) et apparaissent comme bots
« Réseau (imitation) » et « Réseau (renforcement) ». Les courbes sont dans le Laboratoire, page
« Entraînement ».

Pour aller plus loin :

```powershell
python -m belote_ia.neural.selfplay --iterations 300 --continuer   # reprend le dernier réseau de renforcement
python -m belote_ia.arena --avec-versions                            # compare toutes les versions datées
python -m belote_ia.neural.datagen --deals 20000 --workers 8         # moins de cœurs (pour garder le PC utilisable)
```

Chaque entraînement laisse une **copie datée** dans `models/versions/` ; `Ctrl+C` arrête le
renforcement proprement (le réseau atteint est enregistré).

### Réseau de croyance (phase 6)

```powershell
maturin develop --release                                   # le moteur a changé
python -m belote_ia.neural.belief --generer 20000           # données (faux humains) + apprentissage
```

Le réseau est enregistré dans `models/croyance/` et active le bot « PIMC + croyance ». Aussi
disponible dans le Laboratoire, page « Entraînement », carte 4.

Bot **« Hybride »** (le meilleur réseau + une recherche dans des mondes imaginés, les 5 dernières
cartes calculées exactement par le solveur) : disponible
automatiquement dès qu'un réseau existe. Itération experte (le bot hybride devient le
professeur ; génération, imitation, renforcement puis duel de sélection, tour après tour) :

```powershell
python -m belote_ia.neural.iterate --tours 3
```

Aussi disponible dans le Laboratoire, page « Entraînement », carte 5.

Réseau de prise (apprend à prendre sur les vrais résultats des donnes ; crée le bot
« Hybride (prise apprise) ») :

```powershell
python -m belote_ia.neural.bidnet --tours 3
```

Aussi disponible dans le Laboratoire, page « Entraînement », carte 6.

**Conseiller** (onglet du même nom) : faire jouer un bot dans une vraie partie, en lui disant ce
qu'il voit ; il dit s'il prend, s'il annonce et quelle carte il joue, avec ses notes. Les donnes
finies se revoient dans Laboratoire › Revoir les parties (étiquette « Conseiller »).
Une partie jouée ailleurs (par exemple filmée) peut aussi être importée pour être analysée :
`python -m belote_ia.import_partie partie.txt` (format et explications : GUIDE 6.13).
Pour belote.com, la partie peut être lue automatiquement dans une vidéo d'écran (Laboratoire ›
Revoir les parties) ou en direct : `python -m belote_ia.scan --direct --importer` (GUIDE 6.14 ;
une donne lue en partie est importée comme inachevée, GUIDE 6.21).
Comparer des bots sur ces vraies parties : `python -m belote_ia.banc_reel parties/*.txt --bots A,B` (GUIDE 6.20).

### Utiliser le moteur depuis Python

Exemple :

```python
from belote_ia import Deal, RandomAgent, play_deal, card_name

donne = Deal.from_seed(42)
resultat = play_deal(donne, [RandomAgent(i) for i in range(4)])
print(resultat["kind"], resultat["points"])
```

## Documentation

- [docs/GUIDE.md](docs/GUIDE.md) : le fonctionnement détaillé.
- [docs/REGLES.md](docs/REGLES.md) : les règles et leurs options.
- [docs/GLOSSAIRE.md](docs/GLOSSAIRE.md) : le vocabulaire.
