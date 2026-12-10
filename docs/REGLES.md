# Règles appliquées par le moteur

Belote classique à 4 joueurs, 2 équipes, 32 cartes, avec annonces.
Toutes les variantes sont des options dans `engine/src/rules.rs` (structure `Rules`).
Entre parenthèses : le nom de l'option et sa valeur par défaut dans le projet.

Sources : règles choisies avec Loris, vérifiées sur [Pagat](https://www.pagat.com/jass/belote.html).

## Places et équipes

Les places sont numérotées de 0 à 3 dans l'ordre de jeu. Les partenaires sont face à face :
équipe 0 = places 0 et 2, équipe 1 = places 1 et 3.

## Valeur des cartes

| Carte | Atout | Hors atout |
|---|---|---|
| Valet | 20 | 2 |
| 9 | 14 | 0 |
| As | 11 | 11 |
| 10 | 10 | 10 |
| Roi | 4 | 4 |
| Dame | 3 | 3 |
| 8, 7 | 0 | 0 |

Ordre de force : à l'atout V > 9 > A > 10 > R > D > 8 > 7 ; hors atout A > 10 > R > D > V > 9 > 8 > 7.
Total : 152 points de cartes + 10 de der (dernier pli) = **162**.

## Distribution et prise

1. Le donneur distribue 3 puis 2 cartes à chacun, en commençant par le joueur suivant,
   puis retourne la carte suivante.
2. **1er tour** : à partir du joueur suivant le donneur, chacun prend (atout = couleur retournée) ou passe.
3. **2e tour** : chacun peut prendre dans une **autre** couleur, ou passer.
4. Si tout le monde passe deux fois : **on redistribue** (le donneur suivant distribue).
5. Le preneur reçoit la carte retournée + 2 cartes, les autres 3 cartes.
6. Le joueur suivant le donneur entame le premier pli. Le donneur change à chaque donne.

## Jeu de la carte

- On doit **fournir** la couleur demandée.
- Si l'atout est demandé, on doit **monter** si on peut (`must_overtrump = true`).
- Si on ne peut pas fournir :
  - **partenaire maître** : on n'est pas obligé de couper (`must_trump_when_partner_winning = false`).
    Si on coupe alors qu'un atout est déjà posé, on doit monter si on le peut ;
  - **adversaire maître** : on doit couper ; si un atout est déjà posé, on doit surcouper si possible,
    sinon **pisser** (mettre un atout plus petit) (`must_undertrump = true`) ;
  - sans atout : on joue ce qu'on veut.

## Annonces (`declarations_enabled = true`)

| Annonce | Points |
|---|---|
| Tierce (3 cartes qui se suivent, même couleur) | 20 |
| Cinquante (4 cartes) | 50 |
| Cent (5 cartes) | 100 |
| Carré de valets | 200 |
| Carré de 9 | 150 |
| Carré d'as, de 10, de rois ou de dames | 100 |
| Carrés de 8 et de 7 | 0 |
| Belote-rebelote (roi + dame d'atout) | 20 |

- Ordre pour les suites : 7 8 9 10 V D R A. Une suite de plus de 5 cartes se découpe
  (8 cartes = cent + tierce). Une carte ne sert qu'à une seule annonce (sauf la belote-rebelote).
- **Quand** : au premier pli, au moment de jouer sa carte. Le joueur peut choisir de ne pas annoncer.
- **Qui marque** : seule l'équipe qui a la **plus forte annonce** marque **toutes** ses annonces.
  - un carré bat toute suite ; entre carrés : V > 9 > A > 10 > R > D ;
  - entre suites : la plus longue, puis la plus haute, puis celle à l'atout ;
  - égalité parfaite entre équipes : le premier joueur dans l'ordre de jeu l'emporte
    (`sequence_tie = FirstInPlayOrder`).
- Après le premier pli, les annonces de l'équipe gagnante sont dévoilées à tous.
- **Belote-rebelote** : toujours comptée pour son détenteur, annoncée automatiquement quand il joue
  le roi puis la dame d'atout (ou l'inverse). Elle est **imprenable**.

## Comptage

- **Contrat** : le preneur additionne ses points de cartes, ses annonces valides
  (`declarations_count_for_contract = true`) et sa belote (`belote_counts_for_contract = true`).
  Il doit avoir **strictement plus** que la défense (calculée de la même façon).
  - Exemple : la défense a un cinquante. Total = 162 + 50 = 212, le preneur doit faire au moins 107.
  - Exemple : le preneur a une tierce. Il lui faut au moins 72 de cartes (72 + 20 = 92 contre 90).
- **Contrat réussi** : chaque équipe marque ses points (cartes + annonces valides + belote).
- **Dedans** : la défense marque 162 + toutes les annonces valides (les siennes et celles du preneur)
  + sa belote. Le preneur ne garde que sa belote.
- **Litige** (égalité) : la défense marque ses points ; ceux du preneur sont mis en attente et
  vont à l'équipe qui gagne la donne suivante.
- **Capot** (une équipe fait les 8 plis) : **252** (`capot_points`) + toutes les annonces faites
  par les deux équipes (`capot_takes_all_declarations = true`) + sa belote. L'autre équipe ne garde
  que sa belote. Si c'est la défense qui fait capot, le preneur est dedans.
- **Fin de partie** : la première équipe à **501** points (`target_score`, modifiable) gagne. Si les deux
  dépassent 501 sur la même donne, la plus haute gagne ; en cas d'égalité on continue.

## Choix validés

- La belote-rebelote compte pour atteindre le contrat.
- Un joueur qui annonce déclare **toutes** ses annonces (la meilleure combinaison, une carte ne
  servant qu'une fois). C'est la règle habituelle : on n'annonce pas « une partie » de son jeu.
- La belote-rebelote est annoncée automatiquement (on ne peut pas « oublier » de la dire).
