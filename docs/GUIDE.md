# Guide du projet : comment c'est construit, et pourquoi

Ce document explique chaque partie du projet au fur et à mesure qu'elle est construite.
Les mots techniques sont expliqués dans [GLOSSAIRE.md](GLOSSAIRE.md). Les règles exactes sont dans
[REGLES.md](REGLES.md).

---

## Vue d'ensemble

Le projet est découpé en couches. Chaque couche ne dépend que de celles du dessous :

```
  Interface web (jouer, Laboratoire)          ← phases 2a ✅ et 2b ✅
  Arène d'évaluation (matchs, Elo)            ← phase 3
  Bots : règles ✅, faux humains ✅, PIMC, IA ← phases 1, 4, 5, 6
  Pont Python ↔ Rust                          ← phase 0b ✅
  Moteur de règles (Rust)                     ← phase 0 ✅
```

**Pourquoi Rust pour le moteur ?** Les IA des phases 4 à 6 doivent simuler des millions de donnes.
Rust est environ 50 à 100 fois plus rapide que Python pour ce travail. Le reste (bots simples,
entraînement, interface) sera en Python, plus simple à écrire, qui appellera le moteur Rust.

---

## Phase 0 : le moteur de règles

Code : `engine/src/`. Le moteur **arbitre** : il distribue, dit quelles actions sont permises, fait
avancer la donne et compte les points. Il n'a aucune intelligence.

### Les fichiers

| Fichier | Rôle |
|---|---|
| `cards.rs` | Cartes, couleurs, hauteurs, points, ensembles de cartes |
| `rng.rs` | Hasard reproductible (graines) |
| `rules.rs` | Toutes les options de règles |
| `trick.rs` | Un pli : qui est maître, combien il vaut |
| `legal.rs` | Les cartes qu'on a le droit de jouer |
| `declarations.rs` | Détection, choix et comparaison des annonces |
| `scoring.rs` | Le comptage d'une donne (contrat, dedans, litige, capot) |
| `deal.rs` | Une donne complète, de la distribution au comptage |
| `observation.rs` | Ce qu'un joueur voit |
| `game.rs` | Une partie jusqu'au score visé (501 par défaut) |
| `agent.rs` | L'interface commune des joueurs + un bot aléatoire |

### Représentation des cartes

Chaque carte est un nombre de 0 à 31 : `couleur × 8 + hauteur`. Les hauteurs sont rangées dans
l'ordre des suites (7, 8, 9, 10, V, D, R, A), ce qui rend la détection des tierces/cinquantes/cents
très simple.

Une main est un **bitmask** de 32 bits : le bit n vaut 1 si la carte n est dans la main. Ajouter ou
retirer une carte, ou extraire une couleur, coûte une seule opération du processeur. C'est ce qui
permettra aux IA de simuler très vite.

### La donne, une machine à états

`Deal` (une donne) passe par les phases : **prise tour 1 → prise tour 2 → jeu → terminée**.
À tout moment on peut lui demander :

- `current_player()` : qui doit jouer ;
- `legal_actions()` : ce qu'il a le droit de faire ;
- `apply(action)` : appliquer l'action (refusée si elle n'est pas permise) ;
- `observation(place)` : ce que voit un joueur ;
- `outcome()` : le résultat une fois la donne terminée.

Les actions possibles sont : `Pass`, `Take` (1er tour), `TakeSuit(couleur)` (2e tour),
`Declare(oui/non)` (annoncer ou non, au 1er pli) et `Play(carte)`.

**Les annonces sont une décision stratégique.** Pendant le premier pli, un joueur qui a des annonces
doit d'abord choisir `Declare(true)` (annoncer) ou `Declare(false)` (les garder secrètes). Annoncer
rapporte des points mais révèle des informations sur sa main. Une IA pourra apprendre quand cacher
ses annonces. Un joueur qui n'a rien à annoncer n'est pas interrogé, donc les autres ne peuvent pas
deviner qu'il n'a rien.

Le choix de la meilleure combinaison d'annonces (une carte ne pouvant servir qu'une fois) se fait
par une petite recherche qui essaie toutes les combinaisons possibles et garde celle qui rapporte
le plus.

### L'observation : empêcher la triche

Un bot ne reçoit **jamais** l'objet `Deal` complet, seulement une `Observation` :

- sa propre main ;
- la carte retournée, les prises, l'atout et le preneur ;
- les plis joués et le pli en cours ;
- les types d'annonces faites par chacun, puis les cartes des annonces gagnantes une fois dévoilées ;
- la belote-rebelote quand elle est dite ;
- ses actions autorisées.

Ainsi, même un bug dans un bot ne peut pas lui faire « voir » les cartes des autres.

### `from_hands` : une donne à partir de mains choisies

`Deal::from_hands(...)` crée une donne qui commence directement au jeu, avec des mains imposées.
Elle sert aux tests, et servira au bot PIMC (phase 4), qui imaginera des répartitions possibles des
cartes cachées puis jouera chacune.

### Le hasard reproductible

Chaque paquet est mélangé à partir d'une **graine**. Avec la même graine, on obtient exactement la
même donne. C'est indispensable pour rejouer une partie (déboguer, analyser) et pour les **donnes
dupliquées** de l'arène (phase 3). Le générateur (xoshiro256**) est écrit dans le projet pour que les
résultats ne changent jamais à cause d'une mise à jour d'une bibliothèque externe.

### Les tests

Lancer `cargo test`. Il y a trois niveaux :

1. **Tests unitaires** (dans chaque fichier `src/*.rs`) : valeurs des cartes, ordre des atouts,
   détection et comparaison des annonces, comptage (dont les deux exemples de seuil de contrat).
2. **Tests d'intégration** (`engine/tests/`) :
   - `coups_legaux.rs` : chaque règle du jeu de la carte (fournir, monter, couper, pisser,
     partenaire maître…) ;
   - `donne.rs` : distribution, prise, 2e tour, redistribution, annonces, belote-rebelote, litige,
     actions illégales refusées ;
   - `parties_aleatoires.rs` : **5 000 donnes et 50 parties jouées au hasard**. À chaque coup, on
     vérifie des invariants (32 cartes, aucune carte jouée deux fois, 162 points distribués,
     8 plis…). Ce type de test trouve les bugs rares que les tests écrits à la main ratent.

### Vitesse

`cargo run --release --example bench_aleatoire` joue 200 000 donnes avec des bots aléatoires.
Première mesure (sur une machine de développement, un seul cœur de processeur) :
**environ 94 000 donnes par seconde**. Le PC de Loris devrait aller plus vite, et on pourra
utiliser tous ses cœurs en parallèle. C'est largement suffisant pour les prochaines phases. On
optimisera plus tard si les IA en ont besoin.

### Simplifications actuelles (à revoir si besoin)

- Un joueur qui annonce déclare toutes ses annonces (sa meilleure combinaison) : c'est la règle
  habituelle, validée pour le projet.
- La belote-rebelote est annoncée automatiquement (validé).

### Score visé et entraînement

Une partie se joue en **501 points** par défaut (option `target_score`, modifiable depuis
l'interface plus tard). Pour l'entraînement des IA, ce réglage compte peu : elles apprendront
surtout à maximiser les points **de chaque donne**, ce qui est indépendant du score visé. Plus tard,
on pourra ajouter la situation de la partie (scores, distance à 501) dans ce que voit l'IA, pour
qu'elle prenne plus ou moins de risques en fin de partie.

---

## Phase 0b : le pont Python ↔ Rust

Code : `bindings/src/lib.rs` (côté Rust) et `python/belote_ia/` (côté Python).

### Comment ça marche

**PyO3** est une bibliothèque Rust qui sait « emballer » du code Rust pour Python. **maturin**
compile cet emballage en un module Python (`belote_ia._moteur`) et l'installe avec le reste du
code Python du dossier `python/`. Après `maturin develop --release`, on écrit simplement
`from belote_ia import Deal` dans n'importe quel programme Python.

Le module est compilé en mode **abi3** : un seul fichier compilé fonctionne avec toutes les versions
de Python à partir de 3.10, inutile de recompiler en changeant de version.

### Conventions côté Python

Pour rester simple et efficace (et prêt pour les réseaux de neurones), tout est en nombres :

| Élément | Représentation |
|---|---|
| Carte | entier de 0 à 31 (`card_name(id)` → « V♥ », `parse_card("V♥")` → id) |
| Couleur | 0 pique, 1 cœur, 2 carreau, 3 trèfle |
| Action | entier de 0 à 39 : 0–31 jouer la carte, 32 passer, 33 prendre, 34–37 prendre à la couleur 0–3, 38 annoncer, 39 ne pas annoncer |
| Observation | dictionnaire (`hand`, `trump`, `tricks`, `legal_actions`…) |
| Résultat d'une donne | dictionnaire (`kind` : reussi / dedans / litige / capot / redistribution, `points`…) |

Avoir un numéro fixe par action (40 au total) servira directement aux réseaux de neurones des
phases 5 et 6 : le réseau aura une sortie par action possible.

### Ce qui est disponible

- `Rules(...)` : les options de règles, modifiables (`Rules(target_score=1000)`).
- `Deal.from_seed(graine, donneur)`, `Deal.from_deck(paquet, donneur)`,
  `Deal.from_hands(mains, donneur, preneur, atout)` : créer une donne.
- Sur une donne : `current_player()`, `legal_actions()`, `apply(action)`, `observation(place)`,
  `outcome()`, `history()`, `copy()` (copie indépendante pour simuler).
- `Match` : une partie (`record(donne)`, `scores`, `winner`…).
- `Agent` (classe de base de tous les bots, méthode `choose(obs)`) et `RandomAgent`.
- `play_deal(donne, agents)` et `play_match(agents, rules, seed)` : faire jouer une table.

### Pourquoi les simulations lourdes resteront en Rust

Mesure avec 4 bots aléatoires écrits en Python : **environ 6 000 donnes par seconde**, contre
94 000 en Rust pur. La différence vient surtout de la construction des dictionnaires
d'observation et des appels Python. C'est très bien pour jouer, tester et piloter l'entraînement,
mais les recherches intensives (PIMC, phase 4) seront écrites en Rust.

### Les tests

`pytest` lance `python/tests/test_moteur.py` : conversion des cartes et actions, règles modifiables,
prise, observation (qui ne montre que sa propre main), copie indépendante, mains imposées,
200 donnes et des parties complètes au hasard, reproductibilité avec une graine.

---

## Phase 2a : la page web pour jouer

Code : `python/belote_ia/web/`. Lancer avec `python -m belote_ia.web`, puis ouvrir
http://localhost:8000.

### Les morceaux

| Fichier | Rôle |
|---|---|
| `session.py` | La table : la partie, les places (humain ou bot), ce que voit chaque place. Aucun code web. |
| `server.py` | Le serveur : sert la page et relie les navigateurs à la table par WebSocket. |
| `__main__.py` | Le lancement (`python -m belote_ia.web`), avec l'adresse à donner aux amis. |
| `static/index.html`, `style.css`, `app.js` | La page affichée dans le navigateur. |

### Comment les informations circulent

1. Le navigateur ouvre une **WebSocket** vers le serveur : une connexion qui reste ouverte dans
   les deux sens.
2. À chaque changement (un coup joué, une donne terminée), le serveur envoie à **chaque**
   navigateur l'état vu depuis **sa** place : sa main, les informations publiques, ses actions
   possibles. Un joueur ne reçoit jamais les cartes des autres (sauf un spectateur d'une partie
   entre bots uniquement, pour pouvoir observer les bots).
3. Quand un humain clique (prendre, annoncer, jouer une carte), le navigateur envoie le numéro de
   l'action. Le serveur vérifie que c'est bien son tour et que l'action est permise, sinon il
   refuse.
4. Quand c'est à un bot de jouer, le serveur le fait jouer après un petit délai (réglable :
   lent, normal, rapide, instantané), avec une pause après chaque pli pour qu'on ait le temps de
   le voir.

`session.py` est séparé du serveur pour pouvoir tester toute la logique de la table sans
navigateur (`python/tests/test_web.py`).

### Ce qu'on peut faire

- Créer une partie : pour chaque place, humain ou bot (et son type), un nom ; le score à
  atteindre (501 par défaut) ; la vitesse des bots.
- Rejoindre une place humaine libre depuis un autre navigateur (un ami sur le même Wi-Fi), ou
  regarder sans jouer.
- Jouer : prise aux deux tours, choix d'annoncer ou non (avec le détail de ses annonces), jeu des
  cartes (seules les cartes autorisées sont cliquables), belote-rebelote affichée.
- Suivre la partie grâce au **bandeau d'état** en haut de la table (« À vous de jouer », « Bot 2
  décide s'il prend… ») et au joueur dont c'est le tour, entouré en doré.
- Repérer les **atouts** : les cartes d'atout sont jaunies.
- Panneau de droite :
  - le **contrat** (atout, preneur) ;
  - le **score de la manche en cours** : plis, points des cartes, annonces, belote, total, et
    l'**objectif du preneur** (la moitié du total en jeu + 1, qui augmente avec les annonces) ;
  - le **pli précédent**, avec qui a joué quoi et qui l'a gagné ;
  - le déroulement de la partie.
- Voir **les prises et les annonces mises en avant** : un encadré au centre de la table affiche
  « Bot 2 prend à ♥ cœur » ou « Bot 3 annonce : tierce », et les bots marquent une pause pour
  laisser le temps de le lire. À la fin du premier pli, les **cartes des annonces valides** sont
  montrées à tous, puis restent visibles dans le panneau « Manche en cours ».
- Voir le résultat de chaque donne (cartes, annonces, belote, points marqués), la feuille de score
  et une aide (bouton « ? ») qui explique l'écran.

L'affichage **s'adapte à la taille de la fenêtre** : la table et les cartes rétrécissent pour que
tout tienne sans plein écran. Les tailles sont calculées d'après la largeur de la table
(« container queries » en CSS). En dessous de 1000 pixels de large, le panneau de droite passe
sous la table.
- Une partie entre 4 bots se regarde avec toutes les mains visibles et enchaîne les donnes seule.

L'affichage tourne pour que chaque joueur se voie en bas. On joue dans le sens inverse des
aiguilles d'une montre : le joueur suivant est à droite.

### Limites actuelles

- Une seule table à la fois par serveur.
- Les bots disponibles ne jouent qu'au hasard : le bot à règles arrive à la phase 1.
- Les parties ne sont pas encore enregistrées (phase 1).

---

## Phase 1 : bot à règles, faux humains, enregistrement des parties

### Le comptage des cartes (`knowledge.py`)

À chaque décision, le bot reconstruit ce qu'un bon joueur sait, **uniquement à partir de son
observation** :

- les cartes déjà jouées ;
- les **couleurs coupées** : un joueur qui ne fournit pas n'a plus la couleur ;
- les joueurs **sans atout** : un joueur qui ne coupe pas alors que l'adversaire est maître
  n'en a plus (il serait obligé de couper) ;
- un **plafond d'atout** : un joueur qui met un atout plus petit alors qu'il devait monter n'a
  aucun atout plus fort ;
- les cartes dont on sait qui les a : annonces dévoilées, carte retournée (chez le preneur),
  dame ou roi d'atout après « belote » ;
- les **cartes maîtresses** : la plus forte restante de chaque couleur.

Il en tire des probabilités, par exemple « quelle chance que l'adversaire à ma gauche ait encore
un atout plus fort que mon 9 ? ». Le calcul compte combien de cartes inconnues ce joueur peut
encore avoir et combien sont dangereuses (loi hypergéométrique, voir le glossaire).

### Le bot à règles (`heuristic.py`)

Pour **chaque action autorisée**, le bot calcule une **note** en points espérés, puis choisit.

- **Prise** : une valeur de main pour chaque couleur possible (carte retournée comprise). Par
  exemple V d'atout 22, 9 d'atout 16, As d'atout 11, bonus de belote, bonus par atout au-delà de
  3, +10 par As à côté, +4 par couleur coupée. Le bot prend si la valeur dépasse le seuil
  (44, un peu plus au 2e tour).
- **Annonces** : le bot annonce (ça rapporte des points), sauf certains profils qui cachent
  parfois leur jeu.
- **Jeu de la carte** : pour chaque carte,
  `note = (2 × probabilité de gagner le pli − 1) × points en jeu − coût de la carte`.
  - La **probabilité de gagner** tient compte des joueurs qui restent à jouer, de ce qu'ils
    peuvent avoir et de la possibilité qu'ils coupent.
  - Les **points en jeu** comptent les cartes sur la table, la carte jouée, une estimation des
    cartes à venir et le 10 de der au dernier pli.
  - Le **coût** représente ce qu'on perd pour la suite : jouer un atout ou une carte maîtresse
    qui aurait pu gagner un pli plus tard.
  - À l'entame, quelques habitudes : faire tomber les atouts quand on a pris, ne pas entamer atout
    en défense, jouer la couleur que le partenaire coupe.

Les notes du jeu de la carte sont calculées en Rust (`engine/src/heuristic.rs`, même calcul,
même résultat au bit près, environ 15 fois plus vite) ; `_score_cards` reste en Python comme
version de référence pour les tests.

Cette formule reproduit naturellement des réflexes de joueur : **charger** (mettre des points)
quand le partenaire est sûr de gagner, prendre le pli avec la plus petite carte suffisante,
défausser ses plus petites cartes quand le pli est perdu.

### Les faux humains (profils)

Le même bot, avec des réglages différents :

| Profil | Température | Distraction | Seuil de prise | Résultat contre « Règles »* |
|---|---|---|---|---|
| Règles (`regles`) | 0 | 0 % | normal | (référence) |
| Bon joueur (`bon`) | 1,5 | 5 % | normal | +2 ± 3 |
| Distrait (`distrait`) | 2 | 60 % | normal | 0 ± 3 |
| Joueur moyen (`moyen`) | 4 | 25 % | normal | −3 ± 3,5 |
| Audacieux (`audacieux`) | 2,5 | 10 % | −10 | −7 ± 4 |
| Prudent (`prudent`) | 2,5 | 10 % | +10 | −8 ± 4 |
| Débutant (`debutant`) | 10 | 70 % | −4 | −25 ± 4,5 |
| Aléatoire (`aleatoire`) | — | — | — | −72 ± 5 |

\* Points par donne en donnes dupliquées, sur 1 000 donnes (± = marge d'erreur à 95 %).

- **Température** : à chaque décision, le bot choisit au hasard en favorisant les actions bien
  notées (formule « softmax »). À 0, il prend toujours la meilleure ; plus elle est haute, plus il
  fait d'erreurs, et des erreurs « naturelles » (une action presque aussi bonne plutôt qu'une
  absurde).
- **Distraction** : probabilité, à chaque coup, de ne pas compter les cartes. Le bot ne se
  souvient alors que du pli en cours.
- **Seuil de prise** : un profil prudent prend moins souvent, un audacieux plus souvent.

**Constat honnête.** Les écarts entre « Règles », « Bon », « Distrait » et « Moyen » sont faibles.
Deux raisons : le bot exploite encore peu le comptage des cartes (oublier coûte donc peu), et
un peu de hasard ne fait pas beaucoup de mal à un bot de ce niveau. Le bot plus fort (PIMC,
phase 4) creusera l'écart. Il faudra aussi **ajuster ces profils sur de vraies parties
humaines**, d'où l'enregistrement.

### Le réglage par duels (`evaluation.py`)

`python -m belote_ia.evaluation A B 1000` fait jouer le bot A contre le bot B en **donnes
dupliquées** et donne la différence moyenne de points par donne, avec sa marge d'erreur.

C'est ainsi qu'ont été choisis le seuil de prise (44 : plus bas ou plus haut, le bot perd des
points contre lui-même) et le poids du coût des cartes (×3 : nettement meilleur que ×1, à
égalité avec ×2,5 à ×5).

### L'enregistrement des parties (`records.py`)

Toutes les parties de l'interface web sont enregistrées dans `data/belota.db`, une base
**SQLite** : un seul fichier, sans serveur à installer. Ce fichier n'est pas envoyé sur GitHub
(il est dans `.gitignore`). On y trouve deux tables :

- `matches` : une ligne par partie (places, bots, règles, gagnant, score) ;
- `deals` : une ligne par donne (paquet, liste des actions, résultat).

Le paquet et la liste des actions suffisent pour **rejouer exactement** n'importe quelle donne
(`replay`, `load_deal`). Les tests le vérifient. C'est la base de l'onglet Laboratoire et des
futurs réglages des faux humains.

### Limites actuelles

- Le bot ne fait pas de **signalisation** entre partenaires et n'en tient pas compte.
- Il ne prévoit pas plusieurs plis à l'avance : il évalue le pli en cours et le « coût » des cartes.
- Les bots Python jouent environ 500 donnes par seconde, assez pour jouer et évaluer. Si
  l'entraînement des phases 4 et 5 en demande plus, le bot à règles sera porté en Rust.

---

### Ajouts du 13 décembre

- **Pendant la prise**, les cartes de la couleur proposée (1er tour), puis celles des autres
  couleurs (2e tour), sont en jaune dans la main, comme des atouts.
- La **carte retournée** est bien centrée sur la table.
- **Annonces** : à la fin du premier pli, le bandeau et le panneau « Manche en cours » disent
  quelle équipe remporte les annonces, lesquelles comptent, et lesquelles ne comptent pas.
- **Arrêter la partie** : bouton en haut de l'écran (avec confirmation). La table disparaît ;
  les donnes déjà terminées restent enregistrées.

## Le conseiller : un bot dans une vraie partie (onglet « Conseiller »)

Pour faire jouer un bot autour d'une vraie table : on lui dit ce qu'il voit, il dit ce qu'il fait.

**Déroulé** : on choisit le bot et le 1er joueur (celui qui parle en premier aux enchères), puis on clique ses 5 premières cartes et la carte
retournée. Ensuite, à chaque tour, la page demande ce qu'il faut : l'enchère d'un autre joueur
(boutons), ou, quand c'est au bot, son choix (« Le bot prend », « Le bot joue V♠ ») avec un bouton
« C'est fait » (et, s'il a fait autre chose, les autres choix possibles). Après la prise, on
clique les cartes reçues par le bot ; pendant le jeu, la carte posée par chaque autre joueur.
Après le premier pli, on peut renseigner les cartes montrées en annonce par un autre joueur. Un
bouton annule la dernière saisie. Les places suivent l'ordre du jeu : le bot, l'adversaire qui
joue après lui, son partenaire, l'adversaire qui joue avant lui.

**Parties** : le conseiller suit une partie entière en 501. À la fin de chaque donne, il affiche
les points de la donne et le score de la partie (avec les points en litige reportés, comme le
moteur) ; « Donne suivante » passe à la donne d'après, où c'est au joueur suivant de commencer
(y compris après une donne où tout le monde a passé). Le bot et le 1er joueur restent modifiables
avant la première enchère. Le score est aussi transmis au bot (utile seulement au bot « prise
selon le score » de la branche `prise-score`). Dans la grille, les cartes sont rangées par
lignes : trèfle, cœur, pique, carreau ; la main du bot aussi (l'atout en premier).

**Comment c'est fait** (`advisor.py`, `/api/conseil`, `static/conseil.js`). La page garde tout ce
qui a été saisi ; à chaque changement, le serveur reconstruit une donne complète compatible : les
cartes du bot à leur place exacte dans le paquet (trouvée en distribuant un paquet « numéroté »),
la carte retournée, les cartes jouées ou montrées par chaque autre joueur dans sa main, et le
reste au hasard en respectant les couleurs qu'un joueur n'a plus (il n'a pas fourni). Il rejoue
toutes les actions ; si l'une devient impossible avec ce tirage, il en essaie un autre (jusqu'à
400). Le bot ne voit de cette donne que sa propre observation, exactement comme en vrai : les
cartes inventées pour les autres ne lui sont jamais montrées. Un test le vérifie : sur 30 donnes,
le bot voit la même main et les mêmes choix possibles que dans la vraie donne.

**Notes du bot** : sous chaque conseil, les bots hybrides affichent leurs notes, en écart de points
espéré pour l'équipe du bot à la fin de la donne : par exemple « passe +7 · prend −1 ». Pour la
prise, c'est la prédiction du réseau de prise ; pour une carte, la moyenne des donnes imaginées.
Elles montrent si le choix était net ou serré (deux notes proches : les deux se défendent).

**Revoir les parties du Conseiller** : chaque donne terminée est enregistrée automatiquement
(`/api/conseil/enregistrer`), avec le conseil et les notes du bot à chacune de ses décisions
(colonne `notes_json` de la table `deals`). Une donne corrigée après coup (annuler, ressaisir)
remplace l'ancienne. Dans Laboratoire › Revoir les parties, ces parties portent l'étiquette
« Conseiller » ; on y revoit pour le bot « conseil suivi » ou « le bot conseillait … » avec ses
notes. Les mains des autres sont exactes (toutes leurs cartes ont été jouées), sauf la répartition
entre leurs 5 premières cartes et les suivantes, inconnue, donc reconstituée au hasard ; pour cette
raison, l'avis de « Règles » n'est pas donné sur leurs choix, et ces parties ne comptent pas dans
les statistiques des joueurs. Une donne abandonnée avant la fin n'est pas enregistrée.

Limites : les autres joueurs « n'annoncent pas » tant qu'on n'a pas renseigné les cartes qu'ils
ont montrées (cela ne change que l'information « tel joueur a annoncé »). Une saisie impossible
(par exemple une carte qu'un joueur ne pouvait pas jouer) est signalée : il suffit d'annuler la
dernière saisie.

## Phase 2b : l'onglet Laboratoire

Code : `python/belote_ia/stats.py` (calculs), les adresses `/api/labo/...` de `web/server.py`, et
`web/static/labo.js` (affichage).

Le Laboratoire lit la base `data/belota.db`. Une case permet de ne regarder que les parties où
jouaient des humains. Il comporte cinq pages :

| Page | Contenu |
|---|---|
| Résumé | Où en sont les bots : meilleur bot au classement, meilleur écart contre le PIMC, réseaux et données d'apprentissage, classement Elo actuel, dernier duel de chaque bot contre le PIMC, fil des derniers entraînements (réseaux enregistrés, tours d'itération experte et de réseau de prise), derniers duels |
| Joueurs | Pour chaque humain (par son nom) et chaque type de bot : donnes jouées, taux de prise, taux de réussite quand il prend, dedans, capots, points moyens de son équipe par donne |
| Duels entre bots | Lancer un duel en donnes dupliquées (il tourne en arrière-plan avec une barre de progression), historique des duels avec la conclusion : « A est meilleur », « B est meilleur » ou « pas de différence nette » |
| Revoir les parties | Les 50 dernières parties (joueurs, score, gagnant) ; un clic ouvre la liste de ses donnes (preneur, résultat, score après chaque donne) ; un clic sur une donne la rejoue : les 5 premières cartes de chaque joueur (pendant la prise) puis les cartes reçues ensuite (la carte retournée, chez le preneur, est entourée), la prise, les annonces (quelle équipe les remporte, lesquelles ne comptent pas) et les 8 plis. Pour chaque décision, si elle diffère de ce qu'aurait choisi le bot « Règles », sa préférence et l'écart de note |
| Avancement | Chaque phase du projet, ses étapes (faites, en cours, à venir) et son résultat principal |

### Comment ça marche

- La page demande les données au serveur par des adresses web classiques (une **API**) :
  `/api/labo/summary`, `/api/labo/players`, `/api/labo/deals`, `/api/labo/deal/<n°>`,
  `/api/labo/duels`, `/api/labo/roadmap`. Le serveur répond en JSON (du texte structuré).
- Les statistiques sont recalculées à chaque affichage à partir de la base : rien à mettre à jour
  à la main.
- **Relecture d'une donne** : le serveur rejoue la donne à partir du paquet et de la liste des
  actions. À chaque décision, il demande au bot « Règles » quelle note il donnerait à chaque
  action possible. C'est une aide à l'analyse, pour les humains comme pour régler les faux
  humains. Le bot n'étant pas parfait, un écart n'est pas forcément une erreur.
- **Duels** : un seul à la fois, lancé dans un fil d'exécution séparé (le jeu reste fluide).
  Le résultat est enregistré dans une troisième table de la base, `duels`.
  Un bouton **Annuler** l'arrête à la fin de la donne en cours (rien n'est enregistré). Le
  tournoi de l'arène a le même bouton : ses processus de calcul sont arrêtés tout de suite.
  Pendant un tournoi, l'avancement est compté donne par donne (un petit compteur partagé entre
  les processus de calcul), avec une estimation du temps restant. Les duels avec le PIMC, les
  plus longs, sont lancés en premier : ils tournent en même temps dès le début au lieu de finir
  seuls à la fin.

---

### Entraînement : reprise, cartes repliables, courbes en direct (13 décembre)

- **Reprendre une tâche arrêtée.** Après « Arrêter proprement », un bouton « Reprendre là où elle
  s'est arrêtée » apparaît (même après un redémarrage du serveur : les réglages de la dernière
  tâche sont gardés dans `models/jobs/derniere_tache.json`) :
  - génération (carte 1) : les donnes qui manquent, ajoutées au même jeu de données ;
  - imitation (carte 2) : à chaque époque, un **point de reprise** (réseau, optimiseur, état du
    tirage) est écrit dans `models/reprise/<nom>.pt` ; la reprise repart de la dernière époque
    terminée, exactement comme si rien ne s'était passé. Le fichier est effacé à la fin ;
  - renforcement (carte 3) : les itérations qui manquent, à partir du réseau enregistré à
    l'arrêt (l'« élan » de l'optimiseur repart de zéro, sans conséquence notable) ;
  - itération experte et réseau de prise (cartes 5 et 6) : les tours qui manquent ; si la pause
    a eu lieu pendant la génération des données (l'étape la plus longue), la reprise **continue
    dans le même dossier** et ne joue que les donnes qui manquent. Chaque paquet dit combien de
    donnes il contient, et un dossier terminé reçoit un fichier `termine.json` : un dossier sans
    ce fichier est une génération interrompue (module `neural/resume.py`). Une pause pendant
    l'apprentissage ou les duels recommence seulement ces étapes, courtes ;
  - réseau de croyance : pas de reprise (tâche courte).
- **Temps écoulé et courbes conservés à la reprise.** Le serveur passe l'état de la tâche
  arrêtée à la tâche reprise (`models/jobs/reprise_etat.json`, variable d'environnement
  `BELOTA_REPRISE_ETAT`) : le temps écoulé continue (pauses non comprises), les courbes
  continuent au lieu de repartir de zéro, et les tours gardent leur numéro (« Tour 2/2 » et non
  « Tour 1/1 » : option `--deja` des cartes 5 et 6). Les courbes de génération montrent les
  donnes jouées en fonction du temps écoulé.
- **Cartes repliables** : les six cartes, la liste des jeux de données et celle des réseaux
  sont repliées par défaut ; un clic sur le titre les ouvre (la page s'en souvient tant qu'elle
  reste ouverte).
- **Courbes en direct** : chaque tâche envoie ses points dans son fichier d'état (précision par
  époque, gain par itération, écart des duels par tour…), et le panneau de la tâche les dessine
  pendant l'entraînement et après. Coût : quelques octets par point, négligeable.
- Dans le Laboratoire, les boutons de la partie (en haut à droite) sont masqués.
- **Duels et tournois en pause.** Un duel en cours peut être « mis en pause » : les donnes déjà
  jouées sont gardées (`data/duel_pause.json`) et « Reprendre » joue celles qui manquent, puis
  enregistre le duel entier comme s'il n'avait pas été interrompu (« Annuler » jette tout ;
  « Abandonner » jette un duel en pause). Un tournoi joue désormais chaque paire **par morceaux**
  (50 donnes, 20 avec un bot lent), enregistrés dès qu'ils sont finis : la pause ne perd que les
  morceaux en cours, et « Reprendre » relance le même tournoi (même objectif, mêmes bots), qui
  ne joue que ce qui manque. Les deux survivent à un redémarrage du serveur.
- « Arrêter proprement » s'appelle « Arrêter proprement (pause) » : la tâche s'arrête à la fin de
  l'étape en cours et peut être reprise.
- Filtre « Seulement les parties avec des humains » (pages Joueurs et Revoir les parties) : il
  écarte les parties où les quatre places sont des bots. Les duels et tournois entre bots ne
  sont jamais comptés dans ces pages. La page Joueurs indique combien de parties sont prises en
  compte et combien sont mises de côté.

## Phase 3 : l'arène et le classement Elo

Code : `python/belote_ia/arena.py`. Lancement : `python -m belote_ia.arena --deals 200`, ou depuis
le Laboratoire (page « Classement des bots »).

### Deux classements

**1. Bot contre bot (Elo).** Toutes les paires de bots jouent un duel en donnes dupliquées (chaque
équipe = deux exemplaires du même bot). Chaque donne dupliquée est une « partie » : gagnée par le
bot qui y marque le plus de points (égalité = demi-victoire). À partir de toutes ces victoires,
le **modèle de Bradley-Terry** calcule la force de chaque bot, traduite en points **Elo** :

- le bot « Règles » sert de repère et vaut **1500** ;
- 200 points d'écart ≈ le plus fort gagne 76 % des donnes dupliquées ; 400 points ≈ 91 % ;
- la marge d'erreur (± et traits du graphique) diminue quand on accumule des tournois.

Pourquoi ce modèle plutôt que l'Elo « des échecs », mis à jour partie après partie ? L'Elo
classique dépend de l'ordre des parties. Bradley-Terry utilise toutes les parties d'un coup et
donne le même résultat quel que soit l'ordre. Une égalité fictive par paire évite des valeurs
infinies quand un bot ne gagne jamais (le bot aléatoire, par exemple).

**2. Avec un partenaire humain moyen.** Chaque bot joue avec un partenaire « Joueur moyen » contre
deux « Joueurs moyens ». On mesure les points gagnés par donne par rapport à cette équipe de
référence. C'est la mesure qui comptera pour le jeu en ligne : un bot très fort mais qui joue de
façon « incompréhensible » pour son partenaire y perdra des points.

### Rapidité : plusieurs cœurs en parallèle

Les duels sont indépendants : l'arène en lance plusieurs à la fois, un par **processus**, sur tous
les cœurs du processeur sauf un. Sur le PC de Loris (jusqu'à 20 cœurs), un tournoi complet
(36 duels) de 200 donnes par paire prend de l'ordre d'une minute.

### Stockage, versions et tournois « à compléter » (refonte du 13 décembre)

Avec une vingtaine de bots (dont plusieurs hybrides, bien plus lents que les bots à règles),
faire jouer toutes les paires à chaque tournoi devenait trop long. Depuis la refonte :

- **On choisit les bots** (cases à cocher par famille dans le Laboratoire ; une sélection
  habituelle est cochée par défaut, et le navigateur retient la dernière).
- **Le tournoi ne joue que ce qui manque.** L'« objectif » est un nombre de donnes par paire :
  pour chaque paire cochée, seules les donnes qui manquent pour l'atteindre sont jouées. Ajouter
  un bot ne fait donc jouer que ses duels ; relancer le même tournoi ne joue rien ; pour plus de
  précision, on augmente l'objectif.
- **Versions des bots.** Chaque résultat est enregistré avec la « version » de ses deux bots :
  « 1 » pour les bots qui ne dépendent que du code (règles, PIMC), sinon la date des fichiers de
  réseaux qu'ils utilisent (réseau de jeu, croyance, prise). Quand un réseau est réentraîné, les
  résultats des bots qui l'utilisent sont **ignorés tout seuls** (le nombre de résultats périmés
  est affiché) : plus besoin de tout effacer. Pour un changement de code des hybrides, on change
  `HYBRID_CODE` dans `arena.py`.
- **Chaque duel est enregistré dès qu'il est fini** : annuler un tournoi garde les duels terminés.
- Les duels les plus longs (PIMC, hybrides) sont lancés en premier, pour ne pas finir seuls.

En ligne de commande : `python -m belote_ia.arena --deals 200` (sélection habituelle),
`--bots regles,bon,hybride_apprise`, ou `--tous`.

### Premier classement (100 donnes par paire)

Règles 1500 · Bon joueur ≈ 1497 · Distrait ≈ 1464 · Audacieux ≈ 1462 · Joueur moyen ≈ 1453 ·
Prudent ≈ 1444 · Débutant ≈ 1396 · Aléatoire ≈ 1185 (marges ± 27 à 34).

---

## Phase 4 : le bot PIMC

Code : `engine/src/solver.rs` (solveur), `engine/src/pimc.rs` (échantillonnage et décision),
`python/belote_ia/pimc.py` (le bot côté Python). Identifiant du bot : `pimc`.

### Étape 1 : le solveur à cartes visibles

Le solveur répond à la question : « si toutes les cartes étaient visibles et que tout le monde
jouait parfaitement, combien de points mon équipe ferait-elle d'ici la fin ? ». Il explore
l'arbre de tous les coups possibles, en supposant que chaque équipe joue au mieux pour elle
(méthode **minimax**). Pour que ce soit rapide :

- **élagage alpha-bêta** : on abandonne une branche dès qu'on sait qu'elle ne fera pas mieux
  qu'une autre déjà trouvée ;
- **table de transposition** : au début de chaque pli, on mémorise la valeur de la position, car
  on y arrive souvent par des ordres de jeu différents ;
- **cartes équivalentes** : avec 7♠ et 8♠ en main (sans autre pique encore en jeu entre les
  deux, et même valeur en points), jouer l'un ou l'autre revient au même : on n'en essaie qu'un ;
- **ordre des coups** : on essaie d'abord les coups qui prennent la main, pour élaguer plus tôt ;
- **bornes évidentes** : une équipe marquera entre 0 et le total des points encore en jeu ; si
  ce total ne peut pas dépasser ce qu'on a déjà trouvé ailleurs, inutile de chercher plus loin ;
- **MTD(f)** : au lieu d'une seule recherche « quelle est la valeur exacte ? », on enchaîne des
  recherches « oui/non » très rapides (« la valeur dépasse-t-elle 60 ? »), en partant d'une
  estimation, jusqu'à encadrer la valeur exactement. Grâce à la table de transposition, chaque
  recherche réutilise le travail des précédentes. Pour noter chaque coup, l'estimation de
  départ est la note du coup précédent, souvent proche ;
- **tables précalculées** : la force et les points de chaque carte sont lus dans de petites
  tables au lieu d'être recalculés (ces fonctions sont appelées des centaines de millions de fois).

Vérifications :
- sur des positions de 3 plis, le solveur donne exactement le même résultat qu'une recherche
  « naïve » sans aucune optimisation (test automatique) ;
- `cargo run --release --example verif_solveur -- ecrire reference.txt 2000` note tous les coups
  de 2 000 positions (début, milieu, fin de donne, plis entamés) et l'écrit dans un fichier ;
  après une modification du solveur, `... -- comparer reference.txt 2000` vérifie que les
  4 000 résultats sont **strictement identiques**. Toute accélération future doit passer ce test.

Vitesse (`cargo run --release --example bench_solveur`, un seul cœur, serveur de référence) :

| Plis restants | Valeur de la position (avant → après) | Noter chaque coup (avant → après) |
|---|---|---|
| 4 | 0,06 → 0,03 ms | 0,10 → 0,05 ms |
| 6 | 1,5 → 0,6 ms | 2,4 → 1,0 ms |
| 8 (donne entière) | 48 → 23 ms | 91 → 35 ms |

Sur la génération de données complète, le gain est d'environ **2,7 fois**, avec exactement les
mêmes décisions (vérifié en comparant les fichiers produits avant et après).

Sans ces optimisations, une donne entière demanderait des milliards de positions.

### Étape 2 : imaginer les mains cachées

À chaque carte à jouer, le bot :

1. **déduit** ce qu'il sait des autres mains, comme le bot à règles : couleurs coupées, joueurs
   sans atout, plafond d'atout, cartes connues (annonces dévoilées, carte retournée chez le
   preneur, dame ou roi après « belote ») ;
2. **tire au hasard** des répartitions des cartes inconnues qui respectent tout cela (des
   « mondes »). Les cartes les plus contraintes sont placées en premier ; si on n'y arrive pas
   (très rare), on relâche les déductions ;
3. dans chaque monde, demande au solveur le résultat de **chaque** carte jouable ;
4. convertit ce résultat en **points de donne** : contrat, dedans, litige, annonces et belote
   compris. Le bot vise donc à gagner la donne, pas seulement des points de cartes ;
5. joue la carte dont la moyenne est la meilleure. À égalité, il suit l'avis du bot « Règles ».

Les mondes sont répartis sur plusieurs **fils d'exécution** (tous les cœurs sauf un), ce qui
rend le bot rapide sur un processeur à nombreux cœurs.

La **prise** et les **annonces** sont décidées par le bot « Règles » : simuler la prise
demanderait de jouer des donnes entières dans chaque monde, ce qui est trop lent pour l'instant.

### Résultat

Contre le bot « Règles », en donnes dupliquées (PIMC avec 12 mondes, 200 donnes) :
**+24 ± 6 points par donne**. Pour comparaison, « Règles » contre « Aléatoire » donnait +72.

### Nombre de mondes : 64 par défaut

Analyse de 97 décisions du bot PIMC dans de vraies parties (10 décembre 2026, avec 24 mondes) :
chaque décision a été recalculée avec 160 mondes (la « référence »).

- 78 % des cartes jouées étaient celles de la référence ; l'écart moyen était de 0,8 point par
  décision, avec 7 décisions à plus de 5 points d'écart.
- Avec 24 mondes, le même calcul refait avec 4 tirages différents ne donnait la même carte que
  dans 59 % des cas : le hasard des tirages fait varier les décisions serrées.

Le bot utilise donc désormais **64 mondes** par défaut. Sur un processeur à nombreux cœurs, cela
reste rapide (les mondes sont calculés en parallèle).

Dans la même analyse, sur 15 situations où le preneur avait la main avec des atouts encore chez
l'adversaire, la référence à 160 mondes préférait elle aussi, le plus souvent, **ne pas** faire
tomber les atouts. Ce n'est donc pas le hasard : c'est l'effet de la fusion de stratégies
expliquée plus bas.

### Limite connue : la « fusion de stratégies »

Dans chaque monde, le solveur suppose que le bot connaîtra les cartes des autres pour la suite
de la donne. En réalité, il ne les connaîtra pas. Le bot surestime donc les coups qui ne marchent
que « si on sait où sont les cartes », et il ne fait ni bluff ni signalisation. C'est le défaut
connu de cette méthode, que les phases suivantes (apprentissage) aideront à corriger.

### Dans l'interface et l'arène

- Le bot **PIMC** est disponible dans l'interface. Il réfléchit dans un fil séparé, donc le
  serveur reste fluide.
- Il est **exclu par défaut des tournois** de l'arène, car il est beaucoup plus lent. On peut
  l'inclure avec la case « inclure PIMC » ou `python -m belote_ia.arena --avec-pimc`. Dans
  l'arène, chaque bot PIMC n'utilise qu'un cœur, puisque les duels tournent déjà en parallèle.

---

## Phase 5 : le réseau de neurones

Code : `engine/src/features.rs` (entrée du réseau, en Rust), `python/belote_ia/neural/`
(modèle, bot, génération de données, entraînements). Nécessite PyTorch (voir le README).

### Ce que voit le réseau : 484 nombres

Le moteur transforme chaque observation en une liste de 484 nombres (`features`), ajoutée à
chaque observation :

| Bloc | Taille | Contenu |
|---|---|---|
| Ma main | 32 | 1 si la carte est dans ma main |
| Plis terminés | 4 × 32 | qui a joué quelle carte |
| Pli en cours | 4 × 32 | qui a posé quelle carte |
| Cartes connues chez les autres | 3 × 32 | annonces dévoilées, carte retournée, belote |
| Carte retournée | 32 | |
| Phase, donneur, preneur, entame | 15 | |
| Prise | 8 | qui a passé au 1er et au 2e tour |
| Annonces faites | 16 | par joueur et par type |
| Belote, mes annonces, avancement | 13 | points et plis déjà gagnés… |
| Couleurs coupées déduites | 16 | par joueur et par couleur |

Deux astuces facilitent l'apprentissage :

- les joueurs sont décrits **par rapport à moi** (moi, à droite, partenaire, à gauche) ;
- les couleurs sont **canoniques** : l'atout (ou la couleur retournée pendant la prise) est
  toujours la couleur n° 0. « Jouer le valet d'atout » s'apprend ainsi une seule fois, quel que
  soit l'atout. Les actions sont renumérotées de la même façon, puis retraduites avant d'être
  jouées.

### Le modèle

Un réseau à trois couches (512, 512 et 256 neurones), puis deux « têtes » :

- la **politique** : une probabilité pour chacune des 40 actions (les actions interdites
  reçoivent une probabilité nulle) ;
- la **valeur** : l'écart de points de la donne que le réseau pense obtenir.

Il calcule une décision en une fraction de milliseconde, beaucoup plus vite que le PIMC.

### Étape 1 : imitation (distillation)

1. `python -m belote_ia.neural.datagen --deals 20000` : des bots PIMC jouent (avec des faux
   humains aux autres places, pour varier les situations), et on enregistre chacune de leurs
   décisions, avec le résultat final de la donne. C'est le plus long (sur tous les cœurs sauf
   un).
2. `python -m belote_ia.neural.train --epochs 15` : le réseau apprend à prédire l'action du
   PIMC et le résultat de la donne. 5 % des données sont mises de côté pour mesurer la
   **précision** sur des situations jamais vues. La carte graphique est utilisée si elle est
   disponible : toutes les données y sont copiées d'un coup au départ (si elles tiennent dans
   sa mémoire), plutôt que lot par lot. Les entrées restent en float16 (nombres à virgule sur
   2 octets, comme sur le disque) : deux fois moins de mémoire, mêmes valeurs exactement.

### Étape 2 : renforcement (self-play, algorithme PPO)

`python -m belote_ia.neural.selfplay --iterations 300` repart du réseau d'imitation. À chaque
itération :

1. le réseau joue 512 donnes en tirant ses actions selon ses probabilités (pour explorer) ;
2. il est récompensé par l'écart de points de la donne ;
3. il renforce les actions dont le résultat a été **meilleur que prévu** par sa tête
   « valeur » (l'**avantage**), sans changer ses probabilités de plus de 20 % à la fois (c'est
   le principe de PPO).

Pour éviter les « conventions privées », il joue avec un **pool** :

- son partenaire est la moitié du temps un faux humain (Joueur moyen, Débutant, Bon…) ;
- ses adversaires sont des faux humains, le bot à règles ou d'anciennes versions de lui-même.

Deux réglages choisissent ces adversaires : la part d'**anciennes versions** (`--snapshots`,
0,4 par défaut) et, parmi les faux humains, la part d'**adversaires forts** (`--strong`, « Règles »
ou « Bon joueur », 0 par défaut = tous les profils au hasard). Contre des adversaires faibles, le
réseau apprend vite à les battre puis plafonne : augmenter la part d'adversaires forts le pousse
à mieux jouer. Exemple pour continuer un réseau déjà entraîné :
`python -m belote_ia.neural.selfplay --continuer --strong 0.7 --name reseau_rl_fort`.

Régulièrement, il est évalué en donnes dupliquées contre « Règles » et avec un partenaire
« Joueur moyen ». Les courbes s'affichent dans le Laboratoire, page « Entraînement ».

#### Plusieurs cœurs pour jouer, la carte graphique pour apprendre

Une itération a deux parties très différentes :

- **jouer** les 512 donnes : c'est le plus long, et ça ne demande que le processeur ;
- **ajuster** le réseau (PPO) : rapide, sur la carte graphique.

Les donnes sont donc réparties entre plusieurs **processus de jeu** (réglage « Cœurs utilisés »,
option `--workers`, par défaut le nombre de fils − 1). Fichiers : `neural/workers.py` (les
processus de jeu) et `neural/ppo.py` (l'entraînement ; `selfplay.py` n'est plus que le point
d'entrée). À chaque itération :

1. le processus principal écrit les poids du réseau dans un petit fichier (`.npz`) ;
2. chaque processus de jeu le lit et joue sa part des donnes ;
3. le principal rassemble toutes les décisions et ajuste le réseau.

Astuces pour que ce soit rapide et léger :

- les processus de jeu n'utilisent **pas PyTorch**, mais **numpy** (`neural/npnet.py`) : pour
  seulement *utiliser* le réseau, trois multiplications de matrices suffisent. Un processus prend
  ~100 Mo de mémoire au lieu de ~500 Mo, et démarre en une seconde. Un test vérifie que numpy et
  PyTorch donnent les mêmes notes ;
- dans chaque processus, les donnes en cours sont jouées « en parallèle » : le réseau (et les
  anciennes versions qui jouent contre lui) décident pour toutes celles qui les attendent en un
  seul calcul groupé ;
- les **notes du bot à règles** (faux humains) sont calculées en Rust (`engine/src/heuristic.rs`),
  environ 15 fois plus vite qu'en Python, avec **exactement** les mêmes nombres (vérifié sur
  48 000 situations, et un test le revérifie à chaque fois). Le tirage au hasard des faux humains
  reste en Python : leurs choix sont donc identiques à avant, donne par donne. Les duels, l'arène
  et les évaluations en profitent aussi (environ 4 fois plus rapides) ;
- `observation(place, "none")` ne calcule pas les 484 nombres du réseau pour les bots qui n'en
  ont pas besoin, et `observation(place, "bytes")` les donne sous une forme que numpy lit
  instantanément ;
- les **évaluations** sont aussi réparties entre les processus, avec exactement le même résultat
  qu'en un seul processus.

Mesures (serveur de référence, 2 cœurs) : jouer une donne est passé de 2,6 ms à 0,9 ms sur un
cœur. Sur un PC à 16 fils, 300 itérations de 512 donnes devraient prendre quelques minutes au
lieu d'environ 15.

### Premiers essais (machine de développement, sans carte graphique)

Avec très peu de données (800 donnes, soit 8 700 décisions) :

- imitation : 56 % de précision ; −27 points par donne contre « Règles ». Ce réseau ne prenait
  presque jamais, faute d'exemples ;
- après 60 itérations de renforcement (2 minutes) : **−1,5 ± 8** contre « Règles » et **+0,5 ± 8**
  avec un partenaire moyen. La prise est réapprise : 44 % des donnes.

C'est encourageant, mais ce ne sont que des essais de vérification. Les vrais entraînements,
avec 20 000 donnes d'imitation et des centaines d'itérations, se font sur le PC de Loris.

### Piloter l'entraînement depuis l'interface

Le Laboratoire, page **« Entraînement »**, permet de tout faire sans terminal :

- **trois cartes**, une par étape (générer des données, imitation, renforcement), avec tous les
  réglages : nombre de donnes, cœurs utilisés, mondes du PIMC, jeux de données à utiliser,
  époques, taille du réseau, appareil, réseau de départ, itérations, part de partenaires faux
  humains, exploration, fréquence des évaluations, nom du réseau produit… Chaque réglage a une
  courte explication ;
- une **durée estimée**, recalculée à chaque modification d'un réglage (voir ci-dessous) ;
- pendant une tâche : une **barre de progression**, l'étape en cours, le temps écoulé et le temps
  restant (calculé d'après l'avancement réel), et deux boutons : **Arrêter proprement** (la
  tâche enregistre ce qu'elle a fait, à la fin du paquet, de l'époque ou de l'itération en cours)
  et **Forcer l'arrêt** (en dernier recours) ;
- une **bulle « i »** à côté de chaque réglage, qui explique en détail ce qu'il change et quelles
  valeurs essayer ;
- la liste des **jeux de données** (avec leur nombre de décisions), des **réseaux** et de leurs
  **versions datées**, avec un bouton **Supprimer** (deux clics : « Supprimer » puis « Confirmer ? »).
  La suppression est définitive. Supprimer un réseau le retire aussi des bots ; ses versions
  datées restent, sauf si on les supprime aussi. Impossible pendant une tâche en cours ;
- les courbes du dernier entraînement, mises à jour en direct pendant le renforcement.

Comment ça marche : le serveur lance exactement les mêmes commandes que dans le terminal, dans
un **processus séparé**, avec deux options en plus. `--status` désigne un fichier où la tâche
écrit son avancement, que l'interface lit toutes les 1,5 seconde. `--stop-file` désigne un
fichier dont la présence lui demande de s'arrêter. Le jeu reste donc fluide pendant
l'entraînement. Une seule tâche à la fois ; le journal de la dernière tâche est dans
`models/jobs/derniere_tache.log`.

#### D'où viennent les durées estimées

Il y a trois niveaux de précision, affichés au-dessus des cartes :

1. **D'après les composants** (rien de mesuré) : le programme lit le nom du processeur
   (`neural/hardware.py`). Pour les modèles connus, il sait combien il y a de **cœurs P**
   (rapides) et de **cœurs E** (environ deux fois plus lents) et à quelle vitesse va un cœur P.
   Exemple, l'i5-13450HX : 6 cœurs P + 4 cœurs E, mais Windows annonce 16 « cœurs » car chaque cœur
   P fait tourner deux **fils**, et le second fil n'apporte qu'environ 20 %. 15 processus de
   génération valent donc environ 8 cœurs P, pas 15. La carte graphique est reconnue par son nom.
   Précision : environ ± 40 %.
2. **Mesure rapide** (bouton « Mesurer la vitesse de ce PC », ≈ 45 s, `neural/calibrate.py`) : on
   chronomètre en vrai, en petit, chaque étape. Pour la génération, les mêmes donnes de test sont
   jouées sur un cœur seul puis sur tous les cœurs en même temps : on obtient la vitesse d'un cœur
   et ce que rapportent vraiment les cœurs en plus (refroidissement et mode d'alimentation
   compris). Pour l'imitation, quelques passages sur des données factices, sur la carte graphique
   puis sur le processeur. Pour le renforcement, un paquet de donnes et une petite évaluation.
3. **Après de vraies tâches** : chaque tâche met à jour la vitesse mesurée (moyenne avec la
   précédente).

À refaire si le PC change de mode d'alimentation (sur secteur ou non, mode « performance »), car
la vitesse d'un portable en dépend beaucoup. La durée réelle des donnes varie énormément (une donne
peut coûter dix fois plus qu'une autre) : sur une petite tâche, l'écart avec l'estimation peut
donc être grand ; sur une grosse tâche, il se lisse. Pendant la tâche, le temps restant est
recalculé d'après l'avancement réel.

Un réseau produit sous un autre nom que `reseau` ou `reseau_rl` devient un bot à part
(« Réseau « essai » »), disponible dès la fin de la tâche, sans relancer le serveur.

Des indicateurs d'attente (petit cercle qui tourne) s'affichent aussi quand un bot réfléchit
pendant une partie, et pendant le chargement des pages du Laboratoire.

### Reprendre, garder et comparer les versions

- Chaque entraînement (imitation ou renforcement) enregistre une **copie datée** dans
  `models/versions/` (par exemple `reseau_rl_20261211-214500.pt`). Rien n'est perdu si un
  entraînement plus long donne un réseau moins bon.
- `--continuer` reprend le renforcement à partir du dernier réseau de renforcement
  (`models/reseau_rl.pt`) au lieu de repartir du réseau d'imitation.
- `Ctrl+C` pendant le renforcement l'arrête proprement : le réseau atteint est enregistré, avec
  sa copie datée.
- Les versions datées sont des bots à part entière (« Réseau RL du 11/12 21:45 »). Elles sont
  exclues des tournois par défaut ; on les inclut avec la case « inclure les anciennes versions »
  du Laboratoire, ou `python -m belote_ia.arena --avec-versions`. Relancer le serveur web pour
  qu'il voie les nouvelles versions.
- Rendement attendu : plus de renforcement est utile tant que les courbes d'évaluation montent ;
  plus de données d'imitation n'aide plus beaucoup au-delà d'environ 50 000 donnes (le réseau ne
  peut pas dépasser le PIMC en l'imitant).
- Pour garder le PC utilisable pendant la génération des données : `--workers 8` (moins de cœurs,
  mais plus lent).

### Ce qu'il faut surveiller

- **Le taux de prise** : s'il reste très bas après l'imitation, il faut plus de données ;
  s'il monte trop pendant le renforcement, le réseau prend des risques.
- **Les deux évaluations** doivent monter ensemble. Si « contre Règles » monte mais « avec
  partenaire moyen » baisse, le réseau apprend des habitudes que les humains ne suivent pas.

### Prochaine étape

L'**IA hybride** (phase 6) : une recherche sur ce que le joueur sait vraiment, guidée par les
réseaux. Ajouts prévus : un réseau qui estime où sont les cartes cachées, et la modélisation du
partenaire.

---

## Phase 6 : l'IA hybride

But : **dépasser le PIMC** en jouant chaque coup en moins de 0,3 seconde. Le plan complet
(étapes 6.1 à 6.5) est dans le document de suivi. Principe : le réseau « sent » déjà les bons
coups ; on lui ajoute une meilleure idée de qui a quelles cartes (6.2), puis la capacité de
vérifier quelques coups à l'avance (6.3).

### 6.1 Le réseau calculé par le moteur Rust (`engine/src/nn.rs`)

La recherche de l'étape 6.3 interrogera le réseau des dizaines de milliers de fois par coup :
un aller-retour vers Python et PyTorch à chaque fois serait beaucoup trop lent. Le moteur sait
donc calculer lui-même un réseau :

- l'entraînement se fait toujours avec PyTorch. À chaque enregistrement d'un réseau
  (`save_model`), un fichier **`.bin`** est écrit à côté du `.pt` (`neural/export.py`) : la
  liste des couches et de leurs nombres, dans un format très simple que Rust lit directement ;
- le calcul est le même que celui de PyTorch, organisé pour aller vite : les poids sont rangés
  « par entrée », et les entrées nulles (très nombreuses : cartes absentes, valeurs coupées par
  le ReLU) sont sautées ;
- un test vérifie que Rust et PyTorch donnent les mêmes nombres (écart inférieur à 0,000 001) ;
- vitesse (`cargo run --release --example bench_reseau -- models/reseau_rl.bin`, un cœur du
  serveur de référence) : **environ 42 µs** par appel pour le réseau de jeu, 11 µs pour le
  réseau de croyance, soit plus de 20 000 appels par seconde et par cœur ;
- depuis Python : `RustNet("models/reseau_rl.bin").forward(features)` (utile pour les tests).

### 6.2 Le réseau de croyance (`neural/belief.py`)

Le PIMC imagine des répartitions des cartes cachées (des « mondes »). Jusqu'ici, il les tirait
au hasard parmi celles qui respectent les **déductions certaines** (un joueur qui n'a pas fourni
n'a plus de la couleur…). Mais un joueur raisonne aussi avec des **indices** : celui qui a pris
à pique a sûrement des gros atouts ; celui qui défausse une couleur en a sans doute peu…

Le **réseau de croyance** apprend ces indices. Pour chaque carte cachée, il donne la probabilité
que chacun des trois autres joueurs l'ait :

- **entrée** : la même que le réseau de jeu (ce que voit le joueur, 484 nombres) ;
- **sortie** : 32 cartes × 3 joueurs (couleurs canoniques, places relatives) ;
- **données** : des parties où l'on connaît les vraies mains. Deux sources :
  - `python -m belote_ia.neural.belief --generer 20000` : des faux humains jouent 20 000
    donnes (très rapide, pas de PIMC) et chaque situation du jeu de la carte est enregistrée
    avec les vraies mains (≈ 500 000 situations) dans le jeu de données `croyance` ;
  - les données de l'étape 1 (imitation) contiennent aussi les vraies mains depuis la phase 6
    (champ `owner`) : elles peuvent servir en plus ;
- **apprentissage** : même principe que l'imitation ; le réseau est enregistré dans
  `models/croyance/croyance.pt` (+ `.bin`). Mesure affichée : la « bonne réponse » (le joueur
  jugé le plus probable a bien la carte), à comparer aux 33 % d'un tirage au hasard ;
- **utilisation** : le bot **« PIMC + croyance »** tire ses mondes en tenant compte de la
  croyance (moteur Rust, `pimc.rs`, `sample_world_with`). Chaque carte va chez un joueur avec
  une chance proportionnelle à (places libres dans sa main) × (probabilité selon la croyance),
  toujours parmi les joueurs permis par les déductions certaines : la croyance n'ajoute que
  des indices, jamais d'impossibilités.

Depuis l'interface : Laboratoire, page « Entraînement », carte **4. Réseau de croyance**.

**Premiers résultats** (serveur de référence, réseau de croyance appris sur 20 000 donnes de
faux humains, 10 époques) :

| Mesure | Sans croyance | Avec croyance |
|---|---|---|
| Bonne réponse du réseau (carte chez le joueur jugé le plus probable) | 33 % (hasard) | 54 % |
| Cartes cachées bien placées dans les mondes imaginés par le PIMC | 45,1 % | 47,8 % |
| Duel « PIMC + croyance » contre « PIMC » (12 mondes, 1 000 donnes) | | **+2,1 ± 2,1** points par donne |

Le gain est encore petit et à la limite de la marge d'erreur : à confirmer avec un duel plus
long. Une partie de ce que sait le réseau était déjà connue du tirage (les déductions
certaines) ; le reste, ce sont les indices. Le réseau de croyance servira surtout à l'étape 6.3,
où la recherche aura besoin de mondes réalistes.

### 6.3 La recherche hybride (`engine/src/hybrid.rs`, bot « Hybride »)

Le défaut principal du PIMC (la **fusion de stratégies**) vient de ce qu'il note chaque coup
comme si, ensuite, tout le monde jouait en voyant toutes les cartes. Le bot hybride garde
l'idée des mondes imaginés, mais change la façon de noter un coup. Pour chaque monde (tiré avec
la croyance si elle existe) et chaque carte jouable :

1. la donne est **reconstruite** dans ce monde : mêmes enchères, mêmes annonces, mêmes plis
   (`Deal::from_public_start` puis on rejoue les coups). Un test vérifie que chaque joueur y voit
   exactement la même chose que dans la vraie donne ;
2. la carte est jouée ;
3. le **réseau joue la fin de la donne** pour les quatre joueurs, chacun avec sa seule
   observation : personne ne voit les cartes des autres (un « déroulé », *rollout* en anglais) ;
4. on note le résultat réel de la donne (mon équipe − l'autre).

La carte jouée est celle dont la moyenne est la meilleure ; les mêmes mondes servent pour
toutes les cartes, pour que la comparaison soit juste. La prise et les annonces sont faites
par le réseau (ou par le bot à règles, option `bidding="regles"`, pour comparer seulement le jeu
de la carte avec le PIMC).

Coût : environ 30 coups joués par le réseau par déroulé, soit ~1,5 ms. Avec 32 mondes et
5 cartes jouables, ~0,25 s sur un cœur, beaucoup moins avec plusieurs fils.

Bots ajoutés (si un réseau existe) : **« Hybride »** et **« Hybride + croyance »** (meilleur réseau :
renforcement, sinon imitation). Ils n'ont pas besoin de PyTorch : le réseau est calculé par le
moteur. Le fichier `.bin` d'un réseau enregistré avant la phase 6 est créé automatiquement
(ou avec `python -m belote_ia.neural.export`).

**Premiers résultats** (serveur de référence, avec un réseau d'essai **faible** : +5 contre
« Règles »), en points par donne, 16 mondes :

| Duel | Résultat |
|---|---|
| Hybride contre le réseau seul | **+22,7 ± 4,6** |
| Hybride contre « Règles » | **+17,9 ± 5,8** |
| Hybride (prise par les règles) contre PIMC | −7,2 ± 4,5 (−8,8 ± 5,3 à 64 mondes) |

La recherche fait gagner énormément au réseau (+22 points par donne). Contre le PIMC, le
résultat dépend surtout de la qualité du réseau qui joue les déroulés : avec ce réseau d'essai,
le PIMC reste devant. Le réseau de Loris est bien meilleur (+16 contre « Règles ») : c'est sur
son PC qu'on saura si l'hybride dépasse déjà le PIMC. Plus de mondes ne change presque rien :
c'est le réseau qui fixe le niveau.

#### Les enchères par la recherche (bot « Hybride (prise recherche) »)

Le bot hybride de Loris prenait trop souvent (67 % des donnes contre 27 % pour le PIMC, et
76 % de contrats réussis contre 90 %). Nouvelle option `bidding="recherche"` : à chaque enchère,
le bot imagine des donnes **complètes** compatibles avec ce qu'il sait (sa main de 5 cartes, la
carte retournée, les enchères déjà faites ; `sample_bidding_deal` redistribue le reste dans le
bon ordre, 3 puis 2 cartes, puis le talon), essaie chaque enchère possible dans les mêmes
donnes, laisse le réseau jouer toute la suite (enchères des autres, fin de la distribution,
jeu de la carte) et garde l'enchère qui rapporte le plus en moyenne.

Une **marge de prudence** (`bid_margin`, 10 points dans le bot) est exigée pour prendre : dans
les donnes imaginées, les défenseurs sont joués par le réseau, qui défend moins bien qu'un bon
joueur, ce qui rend la prise trop flatteuse. Mesures avec le réseau d'essai faible (16 mondes,
400 donnes, contre « Hybride (prise Règles) ») :

| Prise | Écart | Prises (sur 800 occasions) |
|---|---|---|
| réseau seul | −5,1 ± 5,2 | 354 contre 229 |
| recherche, sans marge | −4,5 ± 6,4 | 440 contre 223 |
| recherche, marge 10 | −0,2 ± 6,2 | 385 contre 251 |
| recherche, marge 20 | +0,3 ± 5,4 | 340 contre 263 |

Avec ce réseau faible, la prise par la recherche (avec marge) fait jeu égal avec les règles,
mieux que le réseau seul. Plus le réseau est bon, plus la recherche devrait être juste : à
mesurer avec le réseau de Loris.

#### La fin de donne calculée (`endgame`)

Mesure du 12 décembre : « Hybride (prise Règles) » contre « PIMC » donne −4,4 ± 1,9, avec
autant de prises de chaque côté. Le retard vient donc du jeu de la carte : dans les donnes
imaginées, la suite est jouée par le réseau, et ses erreurs faussent la note de chaque carte.
Améliorer le réseau par l'itération experte (+10 points en jeu seul) n'a pas suffi
(−6,8 ± 2,3 ensuite).

Solution : quand il ne reste plus que 5 cartes (ou moins) au joueur qui doit jouer, le
déroulé n'est plus joué par le réseau mais **calculé exactement** par le solveur, à cartes
visibles. Chaque joueur choisit la carte qui donne le plus de points à son équipe si tout le
monde joue parfaitement ensuite. En fin de donne, il reste peu d'inconnues, donc ce calcul à
cartes visibles est presque juste, et il est très rapide sur si peu de cartes. On garde
l'avantage de l'hybride au début (pas de fusion de stratégies) et la précision du solveur
à la fin. Le choix d'annoncer au premier pli reste au réseau.

Mesures avec le réseau de Loris (32 mondes, prise par les règles, 600 donnes, contre le même
bot sans fin calculée) :

| Fin calculée à partir de | Écart | Temps par donne |
|---|---|---|
| jamais (avant) | — | 0,22 s |
| 4 cartes | +4,1 ± 3,4 | 0,12 s |
| 5 cartes | +6,1 ± 2,9 | 0,21 s |
| 6 cartes | non mesuré | 0,66 s |
| 8 cartes (toute la donne) | non mesuré | 4,0 s |

Résultat chez Loris, « Hybride (prise Règles) » contre « PIMC », 1 000 donnes : −6,8 ± 2,3
avant, **−2,0 ± 2,2** avec la fin calculée, puis **−0,8 ± 2,1** après 3 tours d'itération
experte : l'hybride fait désormais jeu égal avec le PIMC, en jouant environ 10 fois plus vite.

La prise par la recherche, elle, ne fait pas mieux que les règles : avec la fin calculée, le
camp qui prend joue parfaitement la fin des donnes imaginées, ce qui rend la prise encore plus
flatteuse (60 % de prises contre 25 % pour le PIMC). Même avec une marge de 40 points, elle
prend 43 % plus souvent que les règles (−2,2 ± 3,9 contre elles). Pour l'instant, la meilleure
prise est donc celle des règles ; le bot « Hybride (prise Règles) + croyance » combine ce
réglage avec la croyance.

5 cartes est le réglage par défaut de tous les bots hybrides (et du professeur de
l'itération experte) : c'est le meilleur, sans ralentir.

#### 64 mondes face aux humains (13 décembre)

Duels de 1 000 donnes chez Loris contre Hybride (prise apprise), 32 mondes : 64 mondes +2,8 ± 2,5 ;
128 mondes +3,1 ± 2,3 ; fin calculée dès 6 cartes +0,3 ± 2,7 ; 64 mondes et fin 6 +1,4 ± 2,4.
Imaginer plus de donnes aide donc un peu, 64 suffit (128 est deux fois plus lent pour presque
rien), et la fin 6 n'apporte rien. Dans une **partie avec au moins un humain** et dans le
**Conseiller**, les bots hybrides imaginent donc au moins 64 donnes par décision (`for_humans` et
`HUMAN_TABLE_WORLDS` dans `agents.py`) : une demi-seconde de plus par décision ne se voit pas
contre un humain. L'arène et les duels gardent les réglages du catalogue (32 mondes), pour que
l'historique des résultats reste comparable.

### 6.4 L'itération experte (`neural/iterate.py`, carte 5 du Laboratoire)

Puisque le bot hybride est bien plus fort que le réseau seul, il peut devenir son **professeur** :
`python -m belote_ia.neural.datagen --professeur hybride` (ou « Professeur : bot hybride »
dans le Laboratoire) génère des données où c'est l'hybride qui joue. Le réseau apprend à
l'imiter (étape 2), progresse en renforcement (étape 3)… et l'hybride construit sur ce nouveau
réseau est encore meilleur. On recommence : c'est le principe d'AlphaZero. Le bot hybride est
environ 2,5 fois plus rapide que le PIMC à mondes égaux, donc cette génération est plus courte.

`python -m belote_ia.neural.iterate --tours 3` enchaîne tout automatiquement. Un **tour** :

| Étape | Ce qui se passe | Part du temps |
|---|---|---|
| 1. Génération | le bot hybride (réseau actuel + croyance si elle existe) joue `--donnes` donnes | ~70 % |
| 2. Imitation | un **candidat**, copie du réseau actuel, apprend à imiter ces décisions (données des 3 derniers tours, `--fenetre`) | court |
| 3. Renforcement | le candidat progresse en jouant (`--iterations`, part d'adversaires forts `--forts`) | ~25 % |
| 4. Sélection | duel candidat contre réseau actuel (`--duel` donnes) : bots hybrides (`--selection hybride`, par défaut) ou réseaux seuls (rapide) | court |

Le candidat n'est **adopté** que s'il gagne le duel **nettement** (écart supérieur à la moitié
de la marge d'erreur ; avant, un écart à peine positif suffisait, et on adoptait des réseaux
« meilleurs » par simple chance) : il remplace alors `reseau.pt` et
`reseau_rl.pt` (les anciens sont gardés dans `models/versions`), et le tour suivant utilise un
professeur plus fort. Sinon l'ancien réseau reste en place : un mauvais tour ne fait jamais
régresser l'IA. Les candidats vivent dans `models/iteration/` (ils n'apparaissent pas comme
bots) et chaque tour est noté dans `models/iteration/historique.jsonl` (décisions, précision
d'imitation, écart du duel, adopté ou non).

Le candidat **part du réseau actuel** au lieu de repartir de zéro : avec seulement 20 000
donnes, un réseau neuf n'apprend pas assez (premier essai chez Loris : −9,7 ± 2,5 contre le
réseau actuel). En partant du réseau actuel, il garde tout ce qu'il savait et se contente de
corriger ses choix là où l'hybride joue autrement. Les données des derniers tours sont
réutilisées (une « fenêtre glissante »), comme dans AlphaZero.

Réglages par défaut : 20 000 donnes, 24 mondes, 15 époques, **0 itération de renforcement**,
duel de sélection **entre bots hybrides** de 4 000 donnes. Sur le PC de Loris, la génération va à environ 1 000 donnes par minute.

#### Le renforcement défaisait l'imitation (13 décembre)

Sur les 6 derniers tours chez Loris, un seul était adopté. En rejouant les fichiers du dernier
tour (`models/iteration/`), duels réseaux seuls sur 10 000 donnes :

| Duel | Écart |
|---|---|
| Candidat **après imitation seule** contre le réseau actuel | **+5,9 ± 0,9** |
| Le même **après 300 itérations de renforcement** contre le réseau actuel | −1,1 ± 1,0 |
| Imitation seule contre imitation + renforcement | +7,3 ± 1,0 |

L'imitation apprend donc bien du bot hybride, mais le renforcement qui suivait (PPO, contre
lui-même et d'autres bots) lui faisait « oublier » ce savoir : le duel de sélection comparait un
candidat abîmé, d'où les refus. C'est pourquoi le renforcement est désormais à 0 par défaut :
l'itération experte devient « l'hybride joue, le réseau l'imite, on garde s'il gagne », comme
dans AlphaZero. (Le renforcement restait utile au début, phase 5, quand le professeur était le
PIMC, moins fort.)

**Mais un réseau plus fort seul ne fait pas un bot hybride plus fort.** Le même candidat (imitation
seule, +5,9 en réseau seul), placé dans le bot hybride (prise apprise, 32 mondes) contre le bot
hybride avec le réseau actuel : −1,4 ± 2,9 puis −2,6 ± 2,9 (1 600 donnes : environ −2,0 ± 2,0).
Le réseau sert à jouer la suite des donnes imaginées, et le meilleur joueur n'est pas forcément
celui qui donne les estimations les plus utiles à la recherche. Or le duel de sélection comparait
les réseaux seuls. D'où la nouvelle option **« Duel de sélection : bots hybrides »** (par défaut,
`--selection hybride`, fonction `duel_hybrids`) : chaque candidat est essayé dans le bot hybride,
sur tous les cœurs, et n'est adopté que si **le bot hybride** progresse nettement.

Nous avons aussi essayé des **cibles douces** : faire apprendre au réseau la note de chaque carte
donnée par la recherche (et pas seulement la carte choisie), avec une répartition
softmax(note ÷ T). Sur 38 000 décisions : −1,3 ± 0,8 contre l'imitation habituelle. Abandonné.

Une mesure qui aide à comprendre où on en est : sur 1 133 positions de jeu de la carte, notées
avec 256 mondes (la « référence »), le choix du réseau seul coûte en moyenne environ 4 points
par décision par rapport au meilleur choix de la référence, contre 1,5 point pour l'hybride à 24
mondes et 1,1 à 64 mondes. Le réseau a donc encore beaucoup à apprendre de l'hybride, et comme
c'est lui qui joue la suite des donnes imaginées, chaque progrès du réseau rend aussi
l'hybride meilleur.

### 6.5 Le réseau de prise (`neural/bidnet.py`)

Le jeu de la carte de l'hybride vaut maintenant celui du PIMC, mais aucune prise « intelligente »
ne faisait mieux que le bot à règles : le réseau de jeu et la recherche prenaient trop. Le
réseau de prise apprend la prise **sur les vrais résultats des donnes**, pas sur des donnes
imaginées :

1. **Données** : on joue 300 000 donnes. À chaque enchère, le joueur suit le bot à règles, sauf
   une fois sur trois où il choisit **au hasard** (l'« exploration » : sans elle, on ne saurait
   jamais ce que rapportent les choix que les règles ne font pas). La carte est jouée par le
   réseau seul, très rapide (environ 1 ms par donne). Pour chaque enchère, on garde la
   situation, l'enchère et le résultat final de la donne pour l'équipe du joueur.
2. **Apprentissage** : le réseau apprend, pour chaque enchère, le résultat moyen qu'elle
   rapporte dans cette situation (sa **valeur d'action**). Chaque exemple est très bruité (la
   suite dépend des cartes des autres), mais un million d'exemples suffit à retrouver les
   moyennes. Le réseau a la même forme que le réseau de jeu, pour être calculé par le moteur.
3. **Bot « Hybride (prise apprise) »** : choisit l'enchère de plus grande valeur, puis joue la
   carte comme les autres hybrides. Les annonces restent au bot à règles.

Premier essai (réseau de Loris, un million d'enchères, 16 mondes, 800 donnes) :
« Hybride (prise apprise) » contre « Hybride (prise Règles) » : **+8,7 ± 3,8** par donne, en
prenant presque deux fois plus souvent (842 prises contre 437). Le bot à règles était donc trop
prudent ; ce n'était pas « prendre souvent » le problème, mais prendre les mauvaises mains.

Chez Loris, contre « PIMC » (1 000 donnes) : **+4,4 ± 3,5**, en prenant 51 % des donnes
contre 29 %. C'est le premier bot qui bat nettement le PIMC.

**Tours** (`--tours`, carte 6 du Laboratoire). À partir du deuxième tour, les donnes suivent la
prise apprise (toujours avec un tiers d'enchères au hasard) au lieu des règles : la valeur d'une
enchère dépend aussi de ce que les autres joueurs feront ensuite, donc une meilleure prise de
référence donne des valeurs plus justes. L'apprentissage utilise les 2 derniers jeux de données
(`--fenetre`). Chaque tour se termine par deux duels rapides (la carte est jouée par le réseau
seul, 10 000 donnes chacun, environ 30 s) : le candidat contre les règles (pour information)
et contre la prise actuelle. Il n'est adopté que s'il bat la prise actuelle de plus de la
moitié de la marge d'erreur ; l'ancien est gardé dans `models/prise/versions/`. Historique :
`models/prise/historique.jsonl`.

Essai dans le cloud (150 000 donnes par tour) : tour 1 contre les règles +5,5 ± 1,2 et contre
la prise actuelle +0,7 ± 0,8 (adopté) ; tour 2 +4,8 ± 1,2 et −0,1 ± 0,7 (gardé l'ancien). Les
tours apportent donc un petit gain, puis plafonnent vite.

```powershell
python -m belote_ia.neural.bidnet --tours 3
```

Le réseau est enregistré dans `models/prise/prise.pt` (et `.bin`), les données dans
`data/prise/`. Les bots « Hybride (prise apprise) » et « Hybride (prise apprise) + croyance »
apparaissent dès que le fichier existe (redémarrer le serveur). L'apprentissage utilise la
carte graphique si elle est disponible.

#### Deux pistes pour aller plus loin (13 décembre)

Classement du 13 décembre : Hybride (prise apprise) 1702, Hybride (prise Règles) 1657,
Réseau 1623, Règles 1500 ; contre le PIMC, +6,5 ± 3,4. Tout le gain vient de la prise : au
jeu de la carte, l'hybride fait jeu égal avec le PIMC.

1. **Prise apprise sur des donnes jouées par l'hybride** (`--jeu hybride`, ou « Jeu de la
   carte : bot hybride » dans la carte 6). Jusqu'ici, la carte des donnes d'apprentissage était
   jouée par le réseau seul, nettement plus faible que l'hybride : le réseau de prise estime
   donc mal ce que rapporte un contrat joué par l'hybride. Avec 8 mondes, une donne prend
   environ 0,3 s par cœur (environ 100 000 donnes par heure chez Loris). Le résultat est un
   réseau **à part** (`models/prise/prise_hybride.pt`, données `data/prise/hybride-…`), qui
   part de la prise apprise actuelle comme référence, et un bot à part, « Hybride (prise apprise
   sur hybride) », à comparer par un vrai duel.
2. **Fin de donne calculée dès 6 cartes** : bot « Hybride (prise apprise, fin 6) ». Passer de 4
   à 5 cartes avait rapporté environ 2 points ; 6 cartes coûte environ 3 fois plus de temps
   (0,66 s par donne au lieu de 0,21 s), mais reste plus rapide que le PIMC.

### 6.6 Modélisation du partenaire (13 décembre)

But : jouer mieux **avec un partenaire humain** (le jeu en ligne), alors que tous nos bots ont
appris entre bots. Deux idées, mesurées dans le cloud avec le réseau de Loris (16 mondes), chaque
équipe étant formée d'un bot et d'un faux humain :

1. **Prise apprise avec des partenaires humains** (carte 6, « Partenaire : un faux humain » ;
   `--partenaire humain`). Dans chaque donne, chaque équipe = un bot + un faux humain (surtout des
   joueurs moyens, un peu de tous les profils) ; seules les enchères des bots sont notées.
   Réseau à part : `models/prise/prise_humain.pt` ; bot « Hybride (prise apprise, partenaire
   humain) », qui remplace automatiquement « Hybride (prise apprise) » à une table quand son
   partenaire est un humain (`agents.table_bot`).
2. **Modèle du partenaire au jeu de la carte** (`model_humans`). Dans les donnes imaginées par
   l'hybride, la carte du partenaire (ou des trois autres joueurs) est jouée par le bot à règles,
   comme un humain, au lieu du réseau (`HybridParams.humans`, fonction `human_action` dans
   `hybrid.rs`). Bot « Hybride (prise apprise, modèle du partenaire) ».

| Essai (partenaire « Joueur moyen » des deux côtés) | Écart contre Hybride (prise apprise) |
|---|---|
| Prise apprise avec partenaire humain (900 000 enchères), carte jouée par le réseau seul | +1,1 ± 1,1 (10 000 donnes) |
| Même chose, carte jouée par l'hybride | +0,1 ± 2,1 environ (2 800 donnes) |
| Modèle du partenaire au jeu de la carte | +1,6 ± 2,3 (2 000 donnes) |
| Modèle des trois autres joueurs | 0,0 ± 2,3 (2 000 donnes) |
| Modèle des trois autres, avec un partenaire « Débutant » | −4,3 ± 3,4 (1 500 donnes) |

Conclusion : **pas de gain net**. Notre meilleur bot s'adapte déjà bien à un partenaire moyen,
et imaginer les autres comme « le bot à règles » nuit quand ils jouent autrement (débutant). Les
deux options restent disponibles pour de plus longues mesures (classement « avec un partenaire
humain moyen » de l'arène), mais aucune n'est activée par défaut, sauf le remplacement à une
table par la prise « partenaire humain » si ce réseau a été entraîné.

### 6.9 La prise face aux humains (14 décembre)

**Le constat** (Conseiller, partie de Loris) : le bot a pris le 10♥ retourné avec seulement 9♥ 7♥ et
de petites cartes, sans as. En essayant 60 mains de ce genre, il prend 5 fois sur 60 quand il parle
en premier, 3 en deuxième, 14 en troisième, et **56 fois sur 60 en dernier**, après trois « passe » :
il en déduit que personne n'a de jeu à cœur.

**Contre des bots, il a raison.** Simulation (`2 000 donnes` où les trois autres passent, on joue
la suite deux fois, « prendre » puis « passer ») avec 9♥ 7♥ 7♣ 7♠ 8♠ : prendre rapporte +14,6 ± 7,3
points de plus que passer, quand les adversaires prennent comme lui. Contre des adversaires plus
prudents (le bot « Règles »), le gain disparaît (−1,9 ± 7,0), et avec 9♥ 7♥ D♠ V♦ D♣ prendre coûte
11,5 ± 6,4 points.

**Deux corrections essayées, aucune n'est bonne :**

1. **Une prudence** : ne prendre que si « prendre » bat « passer » d'au moins X points
   (`take_or_pass`, option `margin` de `duel_prise`). Bot seul avec trois faux humains, mêmes
   donnes, 60 000 donnes par mesure (réseau seul à la carte) :

   | Prudence | Joueurs moyens | Joueurs prudents | Bots « Règles » |
   |---|---|---|---|
   | 5 points | −0,6 ± 0,6 | | |
   | 10 points | −1,3 ± 0,6 | −1,8 ± 0,6 | −1,5 ± 0,3 |
   | 20 points | −3,4 ± 0,7 | | |
   | 30 points | −5,5 ± 0,7 | | |
   | 15 points, seulement en dernier après trois « passe » | −0,2 ± 0,6 | | |

   La prudence coûte des points partout, même contre des joueurs prudents : les prises
   « audacieuses » du bot rapportent plus qu'elles ne coûtent, en moyenne.

2. **Apprendre la prise avec trois faux humains** (carte 6, partenaire « Trois faux humains »,
   `--partenaire tous`, réseau `prise_humains.pt`, bot « Hybride (prise apprise face aux
   humains) »). Résultat : +1,0 ± 0,7 contre la prise actuelle avec des joueurs moyens, +1,8 ± 0,6
   avec des joueurs prudents. Mais ce réseau prend **encore plus** : avec 10-9-7 d'atout sans as, il
   prend presque toujours, à toutes les places (56, 57, 47 et 59 fois sur 60). Il a appris que les
   faux humains défendent mal, ce qui n'est sans doute pas vrai de vrais joueurs. Il n'est donc
   **pas utilisé automatiquement**.

**Conclusion.** Avec ce qu'on peut simuler, les prises du bot sont justes. Ce qui peut les rendre
fausses face à de vrais joueurs, c'est leur niveau réel, que les faux humains n'imitent pas bien.
La seule façon de le savoir : de vraies donnes. Les donnes du Conseiller sont maintenant
enregistrées ; avec assez de donnes (plusieurs centaines), on pourra mesurer si les prises du bot
réussissent contre de vrais joueurs comme prévu. Les « notes du bot » sous chaque conseil
montrent déjà quand une prise est serrée (par exemple « prend +4 · passe +2 »).

### 6.10 Audit : 200 donnes de l'hybride relues (14 décembre)

**Méthode.** Quatre bots « Hybride (prise apprise) » à 64 mondes (réseaux de Loris) jouent 200
donnes. Chaque décision du jeu de la carte est vérifiée par deux autres méthodes : la même
recherche avec 256 mondes (plus précise) et le PIMC à 128 mondes (une autre façon de calculer).
Un coup est « suspect » quand les **deux** le trouvent moins bon d'au moins 5 points. Puis lecture
des coups suspects et de toutes les prises ratées.

**Jeu de la carte (3 865 décisions).**
- Coups suspects : 91 (2,4 %), pour environ 2 points par donne et par équipe. Le bot est donc
  cohérent avec une recherche bien plus poussée.
- **57 % des décisions sont serrées** (moins de 3 points entre les deux meilleures cartes) et 20 %
  sont des **égalités parfaites** (la suite est jouée d'avance). Or, à 64 mondes, une note a une
  incertitude d'une dizaine de points : les choix serrés se font en partie au hasard. C'est la
  source de la plupart des coups suspects, y compris des fautes qu'un joueur ne ferait jamais :
  - défenseur qui lâche l'**as d'atout sous le valet** alors que le 8 perdait aussi (donne 839) ;
  - preneur qui **entame un 10 sec** (sans l'as) au lieu de tirer atout, et le perd sous l'as
    (donnes 823 et 829 ; 25 fois en 200 donnes, dont environ un tiers vraiment coûteuses) ;
  - en 3e position, ne pas « monter » avec le 10 alors qu'il prenait le pli (donne 825).
- Dans les égalités parfaites, c'est le réseau qui choisit, au hasard pour un humain : 111 fois le
  bot donne un as ou un 10 à l'adversaire, presque toujours sans que ça change le résultat (la
  carte était perdue de toute façon), mais ça paraît étrange.

**Prises (185 contrats joués).** 33 chutes (18 %) : le bot prend beaucoup. Les prises au 2e tour
en dernière position rapportent peu (+9 points en moyenne, 5 chutes sur 17). Il prend parfois avec
deux atouts seulement (valet et 7). Vérifié par simulation (on joue la suite après « prendre » puis
après « passer », 1 500 donnes compatibles) : avec 8♠ D♥ A♥ R♦ 7♣ et le V♣ retourné, en
premier, prendre vaut −13 et passer −24 ; avec 9♠ 7♥ 7♦ D♦ V♣ et le V♥ retourné, −42 contre −55.
Le réseau de prise estime ces valeurs presque exactement : passer laisse les adversaires prendre
avec un bon jeu. En revanche, quand ses deux notes sont à égalité, il peut se tromper : 10♠ R♠ 7♥
D♦ 7♣ et R♦ retourné, notes −45,2 et −45,7, mais prendre coûte en fait 21 ± 7 points.

**Ce qui en sort** (branche `hybride-precis`) :
- **précision adaptative** (`refine_gap`, `refine_worlds` de `HybridAgent`) : si les deux
  meilleures cartes sont à moins de 4 points, 192 donnes imaginées de plus, et on refait la
  moyenne. Bot « Hybride (prise apprise, 64 mondes, précis) », environ 2,6 fois plus lent ;
- **égalités départagées comme un humain** (`human_ties`) : la carte préférée du bot à règles
  (garder ses as et ses 10, jouer petit). Ne change pas le résultat ; activé automatiquement face
  aux humains (`for_humans`) et dans le bot « précis ».

**Résultat** (duel chez Loris, 1 000 donnes) : « précis » contre « 64 mondes » : +0,4 ± 2,5, pas de
différence nette, pour un bot 2,6 fois plus lent. La précision adaptative n'est donc pas utilisée
par défaut ; les égalités départagées comme un humain restent activées face aux humains (sans
effet sur le score, plus naturel).

### 6.11 Essai : enrichir les entrées du réseau (14 décembre)

Le réseau reçoit 484 nombres (`engine/src/features.rs`) : ma main, les cartes jouées par chaque
joueur, le pli en cours, les cartes vues chez les autres, la carte retournée, la phase, le
donneur, le preneur, les passes, les annonces, l'avancement (points et plis), l'atout et les
couleurs coupées. Deux familles d'entrées ont été essayées en plus :
- **dérivées** (46 nombres) : mes cartes **maîtresses**, le nombre de cartes de chaque couleur
  encore chez les autres, **qui gagne le pli en cours** (mon partenaire ?), ses points et sa
  couleur. Le réseau pourrait les calculer lui-même, mais on les lui donne toutes prêtes ;
- **ordre** (200 nombres) : pour chaque pli terminé, qui a entamé, qui a gagné, la couleur et les
  points ; et les **défausses** de chaque joueur. Ces informations sont aujourd'hui perdues (on
  sait quelles cartes un joueur a jouées, pas dans quel pli).

Essai (dans le cloud) : 5 250 donnes jouées par l'hybride (prise apprise, 32 mondes), soit 101 682
décisions du jeu de la carte ; trois réseaux de même taille appris de zéro à l'imiter, sur les
mêmes données ; duels des réseaux seuls (même prise apprise pour tous), 20 000 donnes :

| Entrées | Précision d'imitation | Duel contre les entrées actuelles |
|---|---|---|
| actuelles (484) | 57,1 % | — |
| + dérivées (530) | 58,6 % | **+3,9 ± 0,6** |
| + dérivées + ordre (730) | 57,6 % | +2,7 ± 0,6 (−0,8 ± 0,6 contre « dérivées ») |

Les entrées dérivées aident le réseau à apprendre ; l'ordre des plis n'apporte rien avec si peu
de données (plus d'entrées, plus de « par cœur »). Limites : peu de données (les réseaux
apprennent vite par cœur), et c'est la force du **réseau seul** ; or un réseau plus fort seul ne
rendait pas l'hybride plus fort (6.4). Mettre les entrées dérivées dans le moteur oblige à tout
refaire : nouveau calcul des entrées en Rust, nouvelles données, réentraînement des réseaux de
jeu, de prise et de croyance.

### 6.12 Se mesurer à un autre programme : belote-cli (14 décembre)

Aucun bot de belote dont la force est publiée n'a été trouvé, ni aucune base de parties humaines
de belote téléchargeable (seulement pour des jeux cousins : Skat, Klaverjas). Les applications
annoncent une « IA de haut niveau » sans chiffres. Le seul programme récent, libre et utilisable
tel quel est **belote-cli** (https://github.com/ElysiumDisc/belote, licence MIT), un jeu de belote
en mode texte avec trois niveaux d'IA à règles.

`python/belote_ia/external.py` le branche sur notre moteur : à chaque décision, notre observation
est traduite dans sa représentation de la partie, et on lui demande sa carte ou son enchère. Pour
que ce soit juste, il ne voit pas la main de son partenaire (son jeu d'origine la lui montre), il
ne prend que dans une couleur (pas de « tout atout » ni « sans atout » chez nous), et nos règles
décident des annonces. Une seule différence de règles a été vue : quand le partenaire est maître,
belote-cli permet de couper avec un atout plus petit que le sien ; chez nous, si on coupe, il faut
monter. Notre bot à règles joue alors à sa place (moins d'une décision sur 1 000).

Installation : `pip install belote-cli` ; les bots « belote-cli (moyen) » et « belote-cli
(difficile) » apparaissent alors dans l'arène et les duels.

Résultats (cloud, donnes dupliquées) :

| Duel | Donnes | Écart |
|---|---|---|
| Règles contre belote-cli (difficile) | 3 000 | +34,1 ± 2,9 |
| belote-cli (difficile) contre belote-cli (moyen) | 2 000 | −24,9 ± 3,6 |
| Règles contre belote-cli (moyen) | 3 000 | +16,2 ± 2,8 |
| **Hybride (prise apprise) contre belote-cli (moyen)** | 600 | **+59,6 ± 5,7** |

Son niveau « difficile » prend beaucoup trop (74 % des donnes, 60 % de contrats réussis), d'où
un niveau plus faible que « moyen ». Notre bot à règles le bat déjà nettement, et l'hybride
l'écrase : environ 60 points par donne.

### 6.13 Importer une partie jouée ailleurs (14 décembre)

Pour apprendre comment jouent de vrais humains, on peut enregistrer des parties jouées ailleurs
(par exemple filmées sur une application), **sans aide pendant la partie** : on les analyse
seulement après coup, ce qui est permis partout.

`python/belote_ia/import_partie.py` lit un fichier texte qui décrit chaque donne vue de ma place
(ma main, la carte retournée, les enchères, mes cartes reçues, les cartes jouées pli par pli ;
format détaillé en tête du fichier), rejoue chaque donne dans le moteur pour la vérifier, puis
l'enregistre comme une partie « enregistrée ». À chacune de mes décisions, le bot calcule ce qu'il
aurait fait et ses notes. Commande :

```
python -m belote_ia.import_partie parties/belote-com-14-12.txt
```

Les parties apparaissent dans Laboratoire › Revoir les parties avec l'étiquette « Enregistrée » :
« comme le bot » ou « le bot aurait joué … » à chacune de mes décisions. Comme pour le Conseiller,
les mains des autres sont exactes (toutes leurs cartes ont été jouées), sauf la répartition entre
leurs 5 premières cartes et les suivantes ; et ces parties ne comptent pas dans les statistiques
des joueurs. Un coup impossible avec nos règles (règles différentes de l'application, ou erreur de
saisie) est signalé avec le numéro de la donne et du pli.

D'une vidéo au fichier : on extrait les images où l'écran change (`ffmpeg`, détection de
changement de scène), on lit les cartes sur ces images et on écrit le fichier texte.

### 6.14 Lire automatiquement une partie de belote.com (14 décembre)

Pour ne plus avoir à lire une vidéo à la main, `python/belote_ia/scan/` lit l'écran de
belote.com (vidéo d'écran du téléphone, ou captures en direct de la fenêtre « Lien avec
Windows ») et écrit le fichier texte de l'import (6.13). **Rien n'est affiché pendant la partie** :
on lit seulement l'écran ; l'avis du bot n'est calculé qu'après, à l'import.

**Ce qui est lu à l'écran** (images ramenées à 2340x1080, la taille de l'écran du téléphone) :
- chaque **pli** : le cadre « Dernier pli » en haut à gauche montre la carte de chaque joueur à
  sa place. Un nouveau pli = le cadre change puis reste immobile ; une nouvelle donne = le cadre
  se vide. Les **atouts** y sont dorés (`scan/cadre.py`) ;
- pendant les enchères (ma main a 5 cartes) : le badge **« 1er »** (qui commence), la **carte
  retournée** au centre et **mes 5 cartes** (les « index » en haut à gauche de chaque carte,
  `scan/index.py`). Comme ces lectures se répètent sur plusieurs images, on garde la réponse la
  plus fréquente (des « votes »), et pour ma main on ne choisit que parmi mes 8 cartes, connues
  à la fin par les plis.

**Ce qui est déduit** (`scan/texte.py`) : le preneur est celui qui a joué la carte retournée ;
les enchères découlent du premier joueur, du preneur et du tour (1er tour si l'atout est la
couleur retournée) ; les annonces des autres sont supposées faites quand ils en avaient une.

**Reconnaissance des cartes.** Le rang (en haut de la carte) et la couleur (le symbole) sont
comparés séparément à des exemples connus (« modèles », fichier `scan/belote_com.npz`, construit
à partir de la partie filmée du 14/12, lue à la main). Vérification honnête : chaque donne relue
avec des modèles tirés des trois autres seulement → 128 cartes sur 128 dans le cadre, 52 sur 52
pour les index de la main ; la vidéo complète relue → les 4 donnes, identiques à la lecture à la
main (mêmes scores). Images deux fois plus petites (fenêtre réduite) : plis tous justes, mais une
carte retournée mal lue (♣ et ♠ se ressemblent en petit) : il faut une **grande fenêtre**.

**Utilisation.**
- Dans le Laboratoire › Revoir les parties › « Importer une partie de belote.com » : déposer la
  vidéo, relire le texte proposé (les points douteux sont listés), corriger si besoin, importer.
- En ligne de commande : `python -m belote_ia.scan video.mp4 --importer`.
- En direct : fenêtre « Lien avec Windows » affichée en grand, puis
  `python -m belote_ia.scan --direct --importer` ; Ctrl+C à la fin de la partie (l'écran du jeu
  est retrouvé seul dans la capture, d'après le tapis turquoise ; sinon `--zone x,y,l,h`).
- Il faut `opencv-python` (et `mss` pour le direct) : `pip install opencv-python mss`.

Limites : réglé pour belote.com sur l'écran de ce téléphone (2340x1080, paysage) ; une donne
filmée en partie est ignorée ; le mode direct n'a pas encore été essayé sur un vrai PC.

### 6.15 Les entrées dérivées dans le moteur, et leur effet sur l'hybride (15 décembre)

Suite de 6.11 : les 46 entrées dérivées (mes cartes maîtresses, cartes restantes de chaque
couleur chez les autres, qui gagne le pli en cours et combien il vaut, couleur demandée) sont
maintenant calculées par le moteur Rust (`encode_derived`, `engine/src/features.rs`), pour
pouvoir servir dans la recherche hybride. Vérifié : mêmes valeurs que le calcul Python de
l'essai sur 9 885 décisions.

**Anciens et nouveaux réseaux cohabitent.** Un réseau « à entrées dérivées » a 530 entrées
(484 + 46). Le moteur regarde la taille de la première couche de chaque réseau et lui donne ce
qu'il attend (`encode_for`) ; côté Python, `net_input` fait de même, et chaque observation
contient `derived` à côté de `features`. Les réseaux de croyance et de prise restent à 484.

**Élargir un réseau** (`widen`, `neural/model.py`) : on ajoute 46 entrées dont les poids partent
de 0. Le réseau élargi joue exactement comme l'ancien, puis apprend à se servir des nouvelles
entrées pendant l'imitation : il garde tout ce qu'il savait.

**Essai, dans le cloud** (bots hybrides, prise apprise, 32 mondes, donnes dupliquées) :

| Duel | Réseaux seuls | Bots hybrides |
|---|---|---|
| Réseaux appris de zéro (6.11) : dérivées contre actuelles | +3,9 ± 0,6 | +0,3 ± 1,3 (4 000 donnes) |
| Réseau de Loris élargi puis imitation de l'hybride (comme un tour de la carte 5), contre le même sans élargir | −0,2 ± 0,6 | +0,8 ± 1,5 (3 000 donnes) |

**Conclusion : pas de gain mesurable.** Les entrées dérivées aident un réseau qui débute, mais un
réseau déjà bien entraîné a appris ces notions tout seul (précision d'imitation 62,2 % contre
62,0 %). Et, comme en 6.4, ce qui aide le réseau seul ne se retrouve pas dans l'hybride. Un
petit gain (moins d'un point) n'est pas exclu, mais on ne peut pas le distinguer du hasard.

**Pour essayer quand même chez soi** : carte 5 (itération experte), « Entrées du réseau : +
entrées dérivées » (`python -m belote_ia.neural.iterate --derivees`). Un tour coûte environ
25 minutes sur le PC de Loris ; le candidat n'est adopté que si le bot hybride gagne nettement
le duel de sélection, donc l'essai ne peut pas faire régresser le bot. Les données générées
depuis cette version contiennent toujours les entrées dérivées (« D ») ; les anciennes sont
ignorées pour un réseau à 530 entrées. L'imitation (`neural.train --derivees`) et le
renforcement acceptent aussi ces réseaux.

Au passage : le choix « Duel de sélection : réseaux seuls » de la carte 5 n'était pas transmis
(le duel se faisait toujours entre bots hybrides) ; corrigé.

### 6.16 Conseiller : donnes inachevées, et quasi-égalités jouées « naturellement » (15 décembre)

**Donnes inachevées.** Dès que le bot a pris une décision, la donne en cours est enregistrée au fil
de la saisie (chaque enregistrement remplace le précédent, puis la donne terminée remplace la
version inachevée). Si on la recommence avant la fin, elle reste dans Laboratoire › Revoir les
parties, avec le résultat « Inachevée » et 0 point (le score de la partie ne change pas). Pour la
rejouer, il faut une donne complète : les cartes jamais vues des autres joueurs sont inventées,
mais la relecture ne montre que les cartes vues (les leurs jouées ou montrées en annonce, la carte
retournée pour le preneur) et le pli en cours.

**Quasi-égalités.** Exemple vu en partie : notes D♣ −24, 9♣ −25, le bot jouait la dame sur un
pli perdu. Un point d'écart est moins que l'incertitude des notes (64 donnes imaginées) : pour le
bot, les deux se valent. Avec des humains (`for_humans`), deux cartes à moins d'un point
(`HUMAN_TIE_GAP`) sont maintenant départagées comme pour une égalité parfaite : la carte que
préfère le bot à règles (garder ses gros points, jouer petit). Le Conseiller l'indique sous les
notes. Effet sur la force : trop petit pour être mesuré (moins d'un point par choix concerné).

### 6.17 Lecture en direct : premier essai et corrections (15 décembre)

Premier essai sur le PC de Loris (« Lien avec Windows » en plein écran, 1920x1080) : le jeu est
bien trouvé et bien cadré (vérifié sur une capture : mêmes positions qu'en vidéo), mais les deux
donnes ont été ignorées (5 et 7 plis lus sur 8). Ce que l'essai a appris, et les corrections :

- **Le cadre « Dernier pli » se vide un court instant entre deux plis.** Avec plus de 3 images par
  seconde (essayé à 4 et 6, en simulation), ce vide était pris pour la fin de la donne, qui se
  retrouvait coupée en morceaux. Maintenant, la donne n'est finie que si le cadre reste vide 2
  secondes (6 images). Vérifié de 2 à 6 images par seconde : 4 donnes de 8 plis à chaque fois.
- **La vraie cause des plis perdus : la compression de l'image.** En relisant une vidéo
  compressée (comme l'image de « Lien avec Windows », qui arrive du téléphone en flux vidéo), les
  cartes à ♣ étaient lues justes mais avec trop peu d'écart avec le ♠ : le pli était rejeté. Les
  formes sont maintenant comparées en « encre douce » (de 0 à 1, au lieu de tout ou rien après un
  seuil) et le modèle contient aussi des copies réduites et compressées des exemples. Résultat
  (vidéo du 14/12 recompressée) : aux 3/4 de la taille, les 4 donnes identiques à la lecture à la
  main ; à la moitié, les 32 plis justes mais une carte retournée lue 10♠ au lieu de 10♣. Avant :
  6 plis sur 32 faux ou rejetés. Le seuil d'écart passe de 0,1 à 0,05 ; en contrepartie, un pli
  n'est accepté que si ses 4 cartes sont différentes et pas déjà jouées dans la donne, et un
  cadre assombri (écran de fin de donne) n'est plus lu.
- **La carte retournée** est choisie par vote des images (et plus par somme des notes).
- **Donnes redistribuées** (tout le monde passe, aucun pli) : leurs images d'enchères se
  mélangeaient à celles de la donne suivante (main et carte retournée fausses). Quand une autre
  main apparaît pendant les enchères, la lecture repart de zéro.
- **Annonces des autres** : elles ne sont plus supposées faites, mais écrites en commentaire
  (`# montre …`), à décommenter si elles l'ont été. Sur la partie du 15/12, les scores affichés
  par belote.com montraient qu'aucune n'avait été comptée.

- **Partie du 15/12 à 16 h 33** : le premier pli (8♥ V♥ D♥ R♥) est resté 3 secondes dans le
  cadre, mais le R♥ était lu avec un écart de 0,025 (sous le seuil de 0,05) : pli rejeté, et la
  reconstitution ne cherchait le pli manquant qu'à la fin. Maintenant, une lecture moins nette
  (écart d'au moins 0,015) est acceptée si elle est identique sur 3 images de suite, et le pli
  manquant est cherché à toutes les places.

- **Partie du 15/12 à 17 h** : rien n'a été lu. La zone du jeu avait été trouvée au lancement
  sur un autre écran de l'application (la vidéo gardée ne montre que le centre de la table, agrandi)
  et n'était plus jamais recherchée. Maintenant, la zone est recherchée en continu : si toutes
  les recherches trouvent une autre zone pendant 5 secondes, l'image est recadrée (message « jeu
  recadré » dans le terminal ; « jeu cadré » donne la zone choisie au départ). Cause trouvée sur
  l'essai de 17 h 17 : la lecture lancée sur l'écran de fin de donne (table assombrie) avait pris
  l'anneau turquoise d'un avatar pour la table. Une zone de moins de 600 pixels de large est
  désormais refusée.

Vérification sur une vidéo de l'écran du PC (partie du 15/12, 4 donnes jouées et 2 donnes
redistribuées) : 32 plis sur 32, mains et cartes retournées justes (contrôlées sur des images), et
les points des 3 premières donnes donnent exactement le score affiché par belote.com (289 à 217).
- **Une lecture incertaine est retentée** tant que le cadre reste immobile (avant, elle était
  abandonnée : une image d'écran en direct peut être floue juste après un changement).
- **Dernier pli non vu** (il disparaît parfois vite sous l'écran de fin de donne ou de partie) :
  ses 4 cartes sont celles qui n'ont pas été vues, une par joueur ; on garde une répartition que
  le moteur accepte. Souvent plusieurs conviennent (4 à 24 sur la vidéo du 14/12) : la remarque
  « à vérifier » le signale, car le gagnant du dernier pli (et donc les points) peut être faux.
- **Une donne commencée avant le lancement** reste ignorée (il manque les enchères), avec un
  message qui le dit.
- **Pour comprendre après coup** : le mode direct affiche chaque pli lu, l'heure de chaque
  donne, le nombre d'images par seconde, et garde une vidéo de ce qu'il a lu
  (`parties/lue-….mp4`, aux 3/4 de la taille ; `--sans-video` pour ne pas la garder). Cette vidéo
  se relit avec `python -m belote_ia.scan parties/lue-….mp4` (utile avec un lecteur amélioré).
- Options : `--ecran 2` (deuxième écran), `--ips` (images par seconde, 3 par défaut).

### 6.18 Revoir les parties : « Ce que le bot aurait fait à ma place » (15 décembre)

Pour les parties du Conseiller et les parties enregistrées (belote.com), la relecture d'une donne
commence par un tableau : pour chacune de mes décisions (prise, annonce, chaque pli), mon choix et
sa note, le choix du bot et sa note, et l'écart. La note d'un choix est l'écart de points espéré
pour mon équipe à la fin de la donne, selon le bot (moyenne sur des donnes imaginées). Un écart de
moins d'un point compte comme « presque pareil » : c'est du hasard. La liste des parties donne le
même résumé pour toute la partie (« Face au bot ») et l'écart de chaque donne (colonne « Écart /
bot »). Ce sont des points *espérés* : ce que le choix du bot aurait rapporté en moyenne, pas ce
qu'il aurait rapporté dans cette donne-là (les cartes cachées et les réponses des autres auraient pu
changer). Calcul : `stats.bot_summary`.

Corrigé au passage : la carte « Importer une partie de belote.com » s'affichait écrasée (elle
avait le style des cartes à jouer).

**Vérifier avec les vraies cartes** (bouton « Vérifier » sur chaque coup où je n'ai pas joué comme
le bot). Une fois la donne finie, toutes les cartes sont connues : la donne est rejouée à partir du
coup, une fois avec mon choix et une fois avec celui du bot, et la suite est jouée 24 fois par 4
bots (chacun ne voit que ses cartes, comme en vrai). On obtient l'écart moyen de points en fin de
donne pour chaque choix, *dans cette donne-là*, et la différence entre les deux avec sa marge
d'erreur (les mêmes tirages au hasard servent aux deux choix, pour une comparaison plus juste).
Exemple (15/12, donne 3, pli 4) : le bot préférait 10♠ de 3 points, mais tirer les atouts (9♦)
rapportait 9 points de plus (± 5) avec les vraies cartes. Les notes du bot sont des moyennes sur
des mains imaginées ; un écart de quelques points peut se retourner. Code : `verification.py`.
Pas de vérification pour une donne inachevée (les cartes des autres n'y sont pas toutes connues).

### 6.19 Points de belote.com, enchères redistribuées, et enchères dans le bilan (15 décembre)

Partie du 15/12 à 17 h 22, comparée au score affiché par belote.com donne par donne :
- **Donne 3 : règle du contrat différente.** Preneur avec 68 points de cartes, une cinquante et la
  belote, contre 94 : « réussi » pour le moteur (les annonces comptent pour le contrat), « dedans »
  sur belote.com (20 à 212 : la défense marque 162 et la cinquante, le preneur garde sa belote).
  Sur belote.com, les annonces ne comptent donc pas pour le contrat. Les fichiers lus portent
  maintenant la ligne `regles: belote.com` (`import_partie.RULESETS`), et l'import, les avis du
  bot et la relecture utilisent ces règles. (Belote comprise ou non dans le contrat : pas encore
  tranché, aucune donne ne permet de le voir.)
- **Donne 2 : enchères mélangées.** Deux donnes redistribuées juste avant, et une prise immédiate
  (peu d'images de la vraie donne) : la carte retournée et le preneur étaient faux. Maintenant,
  les enchères sont lues à chaque image tant qu'aucun pli n'est joué, s'arrêtent dès que ma main a
  ses 8 cartes, et seules les images de la dernière main (en remontant depuis la fin) servent.
- **Annonces** : la vérification est juste (donne 1 : ma tierce comptée, comme sur belote.com).

- **Partie de 17 h 52, donne 1 : enchères non lues**, parce qu'une de mes 5 cartes n'était jamais
  découpée (4 index sur 5 à chaque image). Le fichier contenait alors des enchères inventées. Les
  images à 4 index comptent maintenant (chaque carte reçoit une voix par image, les 5 qui en ont le
  plus sont gardées), et une donne dont les enchères restent illisibles est ignorée au lieu d'être
  importée avec des cartes inventées. Partie relue : les 3 premières donnes donnent le score de
  belote.com (162–0, 229–95, 278–208).

Avec ces corrections, les 3 donnes visibles en entier donnent le score de belote.com (136–46,
126–36, 20–212), et les autres vidéos sont relues comme avant.

Dans « Ce que le bot aurait fait à ma place », les lignes de prise montrent les notes de toutes
les options, et « Vérifier » y est toujours proposé : chaque option (prendre, passer, prendre à
une couleur) est rejouée avec les vraies cartes.

### 6.20 Quatre pistes après les parties de belote.com (15 décembre)

Après la partie de 17 h 52, quatre pistes pour que le bot fasse moins d'erreurs. Les données réelles
du moment : 5 parties de belote.com lues ou écrites (19 donnes, dossier `parties/`).

**1. Un banc d'essai sur les vraies parties** (`banc_reel.py`). Pour chaque décision des parties
enregistrées (les miennes : prise, annonces, cartes ; celles des autres joueurs : leurs cartes, leurs
mains étant connues à la fin), chaque bot comparé dit ce qu'il jouerait, en ne voyant que ce que le
joueur voyait. Là où les choix diffèrent, chacun est rejoué avec les vraies cartes et la suite est
jouée plusieurs fois par un bot de référence. Sur une décision, c'est jugé après coup ; en moyenne
sur beaucoup de décisions, c'est une mesure honnête du jeu dans de vraies situations. Commande :

    python -m belote_ia.banc_reel parties/*.txt --bots hybride_apprise,hybride_apprise_croyance

(options : `--places moi|toutes|prise|jeu`, `--suites 8`, `--suite-par hybride_apprise+m8` ; un bot
peut porter des options : `+p20` prudence à la prise, `+m8` 8 donnes imaginées). Les doublons
(même partie importée deux fois) ne comptent qu'une fois.

Premier essai (19 donnes, 413 décisions, 155 où les bots diffèrent) : toutes les différences
sont dans la marge d'erreur (par exemple hybride contre hybride + croyance : +5,4 ± 8,7 points là où
ils diffèrent). **Il faut beaucoup plus de parties** : la marge baisse comme 1/√(nombre de
décisions) ; une centaine de parties la ramènerait vers ± 2.

**2. Les règles de belote.com pour le bot** (`variantes.py`). Le bot hybride reçoit maintenant les
règles de la donne (import, Conseiller, « Vérifier », banc d'essai) : ses donnes imaginées sont
comptées comme sur belote.com. Avec les règles de belote.com, 9 % des donnes (bots entre eux)
changent de résultat, de 200 points en moyenne quand ça change. Le réseau de prise peut être appris
avec ces règles (carte 6, « Règles : celles de belote.com », ou `neural.bidnet --regles belote.com`,
réseau `prise_belotecom`, bot « Hybride (prise apprise, règles belote.com) », utilisé
automatiquement pour les parties de belote.com). Entraîné ici (3 tours de 300 000 donnes) :

| Duel de prise (60 000 donnes, réseau seul à la carte) | Écart |
|---|---|
| prise belote.com contre prise actuelle, règles de belote.com | +0,5 ± 0,3 |
| idem, avec un faux humain pour partenaire | +0,1 ± 0,4 |
| contrôle : mêmes réseaux, règles du projet | +0,3 ± 0,3 |

Le gain vient surtout d'un apprentissage plus long, pas des règles : la prise change peu (les
annonces ne décident du contrat que rarement). L'important était surtout que les analyses comptent
juste.

**3. Prudence à la prise réglée sur les vraies parties.** Le bot à prise apprise accepte une
prudence (`bid_margin` : prendre seulement si « prendre » vaut au moins X points de plus que
« passer »), réglable dans le Conseiller (« Prudence à la prise » : aucune, 10, 20, 30 points).
Sur les 16 décisions de prise réelles, une prudence de 10 à 30 points ne change **aucune** décision
du bot : rien à régler pour l'instant, le réglage reste à « aucune ». Le banc d'essai
(`--places prise --bots hybride_apprise,hybride_apprise+p10,hybride_apprise+p20`) donnera la
réponse quand il y aura plusieurs centaines de prises enregistrées.

**4. Mieux deviner les cartes cachées.** Le cas du pli 7 (17 h 52) : avec 2 cartes en main, le bot
ne devait deviner que la place de 3 cartes. Il compte bien les points du contrat dans chaque donne
imaginée (la fin est calculée exactement) ; ce qu'il ne savait pas, c'est qui avait le 10♠. En
donnant la même probabilité à chaque répartition, jouer 9♠ vaut mieux en moyenne (+47 contre +32
avec 4 096 donnes imaginées) ; avec les vraies cartes (10♠ chez le partenaire), A♠ valait 228 points
de plus. Ce n'était donc pas une faute de calcul, mais un pari. Deux enseignements :
- **Le hasard des donnes imaginées** : avec 64 donnes, ce coup était noté différemment selon le
  tirage (le bot choisissait l'A♠ une fois sur trois). Correction : en fin de donne (4 cartes ou
  moins), 512 donnes imaginées pour les tables avec humains et le Conseiller (`endgame_worlds`, coût
  0,3 s par coup au plus). Sur les 172 décisions réelles à 4 cartes ou moins, le choix changeait
  selon le tirage dans 24 cas, et dans 6 cas avec 512 donnes.
- **La déduction** (le preneur aurait-il ouvert la D♠ s'il avait le 10♠ ?) : les variantes
  existantes (réseau de croyance, modèle du partenaire) ne se distinguent pas sur le banc d'essai
  pour l'instant (+5,4 ± 8,7 et +1,8 ± 8,9 en faveur du bot sans elles). À reprendre avec plus de
  parties : c'est le banc d'essai réel qui dira si une déduction plus fine aide contre les joueurs
  de belote.com.


### 6.21 Plis manquants : un défaut de cadrage, pas belote.com (16 décembre)

Partie en direct du 16/12 : la lecture a ignoré les 3 donnes (5, 5 et 3 plis lus). J'avais
d'abord pensé que belote.com arrêtait les donnes avant la fin (« Vous êtes dedans », « Contrat
rempli ! »). **C'était faux** : en regardant la vidéo image par image, les 8 plis de chaque donne
sont bien joués et bien visibles dans le cadre « Dernier pli ».

**La vraie cause : le cadrage.** En direct, la fenêtre du jeu est retrouvée dans la capture d'écran
d'après le tapis turquoise. Ce jour-là, elle a été estimée environ 2 % trop petite : les cartes de
droite du cadre étaient lues 4 pixels à côté de leur vraie place. Le rang se reconnaît à sa forme
exacte : décalé, le R♦ était lu 9♦, le 7♥ lu 9♥… Le lecteur refusait alors le pli (carte en double,
ou pas assez nette), et la donne finissait avec trop peu de plis.

**Corrections :**
1. **Recadrage fin** (`cadre.aligned_crops`) : chaque carte du cadre est cherchée à ±4 pixels autour
   de sa place, et on garde la position où rang et couleur ressemblent le plus à un exemple connu.
   Les 3 donnes du 16/12 sont maintenant lues entières, et les points sont ceux de belote.com
   (0–162, 151–11, 215–17, soit 366 à 190). Les 6 autres vidéos sont relues à l'identique.
2. **La pastille d'atout** (`lecteur.read_chip`) : sous le nom du preneur, belote.com affiche
   l'atout pendant toute la donne. Elle est comparée à 8 images connues (une par couleur et par
   place). Quand elle a été vue, c'est elle qui donne le preneur et l'atout ; la carte retournée est
   alors cherchée parmi les cartes du preneur. Le 16/12, la carte retournée (petite, au centre)
   avait été mal lue à la 3e donne : sans la pastille, le preneur était faux (« dedans » au lieu de
   « contrat rempli »). Sur les 22 donnes des 6 parties filmées, la pastille donne toujours le bon preneur et
   le bon atout.
3. **Donne incomplète** : si une donne a moins de 7 plis lus (lecture arrêtée en cours de donne,
   partie quittée, plis illisibles), elle n'est plus perdue : mes 8 cartes sont lues dans ma main
   après la prise (avant le 1er pli), le preneur et l'atout sur la pastille, et la donne est écrite
   avec la ligne `arretee: oui`. L'import l'enregistre comme **inachevée** (comme une donne
   abandonnée du Conseiller) : on revoit mes décisions et l'avis du bot sur les plis joués, mais pas
   de « Vérifier » ni de points. Essai sur ces 22 donnes coupées après 1, 3, 5 ou 6 plis : mes 8 cartes
   sont justes 84 fois sur 88 ; les erreurs portent sur une carte non jouée, ♣ lue ♠ (les deux se
   ressemblent en petit) — une remarque le signale quand c'est douteux.

Une remarque « seulement N pli(s) lu(s) sur 8 » s'affiche à la fin de la lecture : si la donne
avait été jouée jusqu'au bout, c'est le signe d'un problème de lecture à me signaler.

### 6.22 Direct : lire la fenêtre « Lien avec Windows » seule (16 décembre)

Jusqu'ici, le mode direct prenait une capture de l'écran, puis y découpait le jeu. La vidéo ne
gardait que la zone du jeu, mais avec **ce qui y était affiché** : si une autre fenêtre passait
par-dessus (VS Code, le navigateur), c'est elle qui était lue et filmée (on la voit dans la vidéo
du 16/12), et le pli de ce moment-là était perdu.

Maintenant, sous Windows, le mode direct capture **la fenêtre du jeu seule** (`scan/fenetre.py`) :
on demande à Windows de dessiner cette fenêtre dans une image à part (fonction `PrintWindow`,
option « contenu complet »). Elle peut donc être **derrière d'autres fenêtres** ; elle ne doit
pas être **réduite** dans la barre des tâches (Windows ne la dessine plus du tout : la lecture
attend qu'elle revienne, et le dit). Rien à installer.

- La fenêtre est cherchée par son titre (« Lien avec Windows », « Phone Link ») ou par le
  programme qui l'affiche (ceux de « Lien avec Windows » : `PhoneExperienceHost.exe`, et
  `YourPhoneAppProxyHost.exe` pour l'écran du téléphone) : la
  fenêtre de l'écran du téléphone porte en effet le nom du téléphone (« A55 de Loris »). Elle est
  gardée seulement quand on y voit le tapis de jeu (en attendant, un message le dit). Autre
  fenêtre : `--fenetre "morceau du titre"` (si rien n'est trouvé, la liste des fenêtres ouvertes
  s'affiche).
- Si la capture reste noire (Windows refuse de dessiner certaines fenêtres à part), un message le
  dit : relancer avec `--ecran-entier` (l'ancienne façon, fenêtre visible à l'écran).
- La taille de la fenêtre compte toujours : plus elle est grande, plus les cartes sont nettes.
- Essai : `python -m belote_ia.scan.fenetre` dit quelles fenêtres conviennent, si leur image est
  correcte (pas noire) et si la table de jeu y est vue. Premier essai (16/12) : « A55 de Loris »,
  image correcte, table vue.

### 6.23 Recalage sur la table, et annonces renseignées en retard (16 décembre)

**Partie de 16 h 27 : 1 seule donne lue sur 5.** La fenêtre du téléphone était bien capturée, mais
le jeu y était retrouvé avec une petite erreur : environ 20 pixels de décalage (sur 2340) et 1 % de
taille. Le recadrage fin des cartes (± 4 pixels, 6.21) ne suffisait plus : presque tous les plis
étaient « illisibles ».

**Correction : recaler chaque image sur une table de référence** (`lecteur.table_warp`). Le modèle
contient maintenant une image de la table au quart de sa taille, faite de la médiane de nombreuses
images (seules les parties fixes restent : cadre central, bande noire de gauche, boutons), et
rien d'autre (pas de pseudos). Toutes les 3 secondes, l'image lue est comparée à cette référence
par la méthode « ECC » d'OpenCV (elle cherche le décalage et le zoom qui font le mieux coïncider
les deux images) ; on garde la médiane des 7 dernières estimations, pour ne pas trembler. L'image
recalée ne sert qu'au cadre « Dernier pli » (lu à une place fixe) ; ma main, la carte retournée et
la pastille sont cherchées dans l'image telle quelle. Le mode direct affiche
« image recalée : décalage … » quand le recalage change nettement.

Résultat : la partie de 16 h 27 est lue en entier (5 donnes de 8 plis) ; les 8 autres vidéos sont
relues à l'identique. Les points calculés sont ceux de belote.com, sauf deux annonces :
- donne 1 : l'import suppose que j'ai annoncé ma tierce (8, 9, 10♠) ; belote.com ne l'a pas
  comptée (ligne `annonce: non` à ajouter dans le fichier si je ne l'ai pas annoncée) ;
- donne 5 : la cinquante de l'adversaire (V, D, R, A♣), comptée par belote.com (322 points), est
  écrite en commentaire `# montre avant: …` : enlever le « # ».
Les annonces ne se lisent pas encore à l'écran.

**Conseiller : annonce d'un autre joueur renseignée en retard.** Dans « Annonce d'un autre
joueur », les cartes que ce joueur a déjà jouées sont maintenant cliquables (ainsi que la carte
retournée s'il a pris) : on peut renseigner sa tierce même après qu'il en a joué une carte.

### 6.24 Les annonces lues à l'écran (17 décembre)

Jusqu'ici, la lecture ne savait pas qui avait annoncé : les annonces des autres étaient écrites en
commentaire (`# montre …`) et la mienne supposée faite. D'où des points faux (partie du 16/12 à
16 h 27 : 2 donnes sur 5).

**Ce que montre belote.com.** Après le 1er pli, un message s'écrit au centre de la table :
« Vous marquez 20 pts », « Ils marquent 50 pts », ou « Égalité : aucune équipe ne remporte les
annonces ». Pas de message : personne n'a annoncé.

**Lecture** (`lecteur.read_message`) : le texte foncé du centre est comparé à trois modèles
(« Égalité », « Ils marquent », « Vous marquez ») ; le nombre est lu chiffre par chiffre (seuls 0,
2 et 5 sont connus pour l'instant : 20 et 50 sont les annonces les plus courantes ; sinon le nombre
reste inconnu). Le fichier lu contient alors :

    annonces vues: ils 50
    possible avant: V♣ D♣ R♣ A♣

**Qui a annoncé ?** Toutes les cartes sont connues à la fin de la donne, donc les annonces
possibles de chacun aussi. L'import (`import_partie.resolve_declarations`) essaie toutes les
façons d'annoncer (moi oui/non, chaque autre joueur oui/non) et garde celles qui donnent le message
vu ; s'il en reste plusieurs, celle où le plus de joueurs annoncent (c'est l'habitude). Si aucune
ne colle, un message le dit et les annonces sont ignorées.

**Règle de belote.com ajoutée** : à égalité d'annonces entre les deux équipes, personne ne marque
(variante « belote.com », écart `tie_nobody_scores`).

**Vérification** : les 7 parties filmées sont relues ; leurs points sont ceux de belote.com
(ou des fichiers vérifiés à la main), y compris la partie de 16 h 27 sans correction à la main
(138–24 … 0–322).

### 6.25 Un pli que le cadre « Dernier pli » n'a pas montré (17 décembre)

Partie du 17/12 à 14 h 44 : à la 1re donne, le pli 6 (tous à ♦) n'est jamais apparu dans le cadre
« Dernier pli » : belote.com a enchaîné le pli suivant si vite que le cadre est passé directement
du pli 5 au pli 7 (on voit pourtant le pli 6 joué au centre). Rien à voir avec la connexion.

La lecture reconstituait bien ce pli (les 4 cartes restantes), mais le plaçait au 1er rang : faux.
Maintenant, chaque fois qu'un pli est lu, on compte aussi les cartes de ma main (8 moins le
nombre de plis joués, à une près si j'ai déjà joué au pli suivant) ; le pli manquant est placé là
où ces comptes collent le mieux. Avec ce correctif, la donne 1 est placée au bon rang, et les points
des donnes 1 et 2 sont ceux de belote.com (262 à 82).

Donne incomplète avec un trou au milieu (2 plis non vus) : les plis lus après le trou ne peuvent
pas être rejoués (on ne sait plus qui commence) ; ils sont écartés, et la donne est importée comme
inachevée avec les plis d'avant le trou. Avant, une seule donne ainsi faisait échouer tout l'import.

### 6.26 Conseiller : choix des règles (17 décembre)

Le Conseiller jouait toujours avec les règles du projet (annonces comptées pour le contrat), même
pour une partie sur belote.com. Nouveau menu « Règles » : **belote.com** (par défaut : annonces hors
contrat, et personne ne marque à égalité d'annonces) ou **du projet**. Avec belote.com, le bot
« Hybride (prise apprise) » utilise sa version dont la prise a été apprise avec ces règles
(`hybride_apprise_belotecom`, GUIDE 6.20), si elle est installée. La partie est enregistrée avec
les règles choisies (Revoir les parties, « Vérifier »).

**Pourquoi le bot jette parfois un roi plutôt qu'un 7 sur un pli qui semble perdu ?** Exemple
vérifié (partie du 13/12, 1er pli : l'adversaire entame le 10 d'atout, le bot n'a pas d'atout) :
le bot notait R♥ +30 et 7♥ +19. Avec les vraies cartes, les deux se valent (−109 et −109, ± 8).
L'écart venait des donnes imaginées : le partenaire joue encore après, et dans certaines il a un
atout plus fort et gagne le pli (le roi lui donne alors 4 points) ; et un roi qui sera de toute
façon pris plus tard par l'as ou le 10 ne perd rien à être jeté tout de suite. Sur un pli vraiment
perdu, les deux cartes se valent : la différence affichée est surtout du hasard (64 donnes
imaginées).
