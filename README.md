# belota-ia

Création d'un bot IA capable de jouer à la **belote classique avec annonces**, et de s'améliorer.

L'objectif final est une IA « hybride » (réseaux de neurones + recherche), capable de bien jouer
avec un partenaire humain imparfait. Le projet avance par phases, chacune documentée.

## Où en est le projet

| Phase | Contenu | État |
|---|---|---|
| 0 | Moteur de règles en Rust + tests | ✅ moteur terminé · ⏳ pont Python à venir |
| 1 | Bot à règles + profils de « faux humains » | à venir |
| 2 | Page web locale pour jouer (humains et bots) + onglet Laboratoire | à venir |
| 3 | Arène d'évaluation (donnes dupliquées, Elo) | à venir |
| 4 | Bot PIMC (recherche par échantillonnage) | à venir |
| 5 | Apprentissage par renforcement (self-play) | à venir |
| 6 | IA hybride (niveau 5) | à venir |

## Structure

```
belota-ia/
├── Cargo.toml          # espace de travail Rust
├── engine/             # moteur de règles (Rust)
│   ├── src/            # code du moteur
│   ├── tests/          # tests automatiques
│   └── examples/       # petits programmes (ex. mesure de vitesse)
└── docs/
    ├── GUIDE.md        # comment chaque partie est construite, et pourquoi
    ├── REGLES.md       # les règles exactes appliquées par le moteur
    └── GLOSSAIRE.md    # les termes techniques expliqués simplement
```

## Lancer

Prérequis : [Rust](https://rustup.rs) installé.

```bash
cargo test                                         # lance tous les tests
cargo run --release --example bench_aleatoire      # vitesse du moteur + statistiques
```

## Documentation

- [docs/GUIDE.md](docs/GUIDE.md) : le fonctionnement détaillé.
- [docs/REGLES.md](docs/REGLES.md) : les règles et leurs options.
- [docs/GLOSSAIRE.md](docs/GLOSSAIRE.md) : le vocabulaire.
