# Glossaire

Les termes techniques du projet, expliqués simplement. Le glossaire grandit avec le projet.

## Programmation et outils

- **Rust** : langage de programmation très rapide (aussi rapide que le C/C++) et sûr. On l'utilise
  pour le moteur, qui doit simuler des millions de parties.
- **Python** : langage simple et très utilisé en IA. On l'utilisera pour les bots, l'entraînement et
  l'interface web.
- **Cargo** : l'outil de Rust qui compile le code, lance les tests et télécharge les bibliothèques.
- **Crate** : une bibliothèque ou un programme Rust. Notre moteur est la crate `belote_engine`.
- **Workspace (espace de travail)** : regroupe plusieurs crates dans un même projet.
- **Compiler** : transformer le code source (texte) en programme exécutable par l'ordinateur.
- **Mode release** : compilation avec toutes les optimisations (plus lente à compiler, beaucoup plus
  rapide à exécuter). Option `--release`.
- **Test unitaire** : petit programme qui vérifie automatiquement qu'une fonction fait ce qu'on attend.
- **Test d'intégration** : test qui vérifie plusieurs morceaux ensemble (ex. une donne entière).
  Dans Rust, ils sont dans le dossier `tests/`.
- **Invariant** : propriété qui doit toujours être vraie (ex. « 162 points distribués par donne »).
  On les vérifie sur des milliers de parties au hasard pour attraper les bugs rares.
- **Benchmark** : mesure de vitesse.
- **Clippy** : outil qui relit le code Rust et signale les maladresses.
- **Commit** : enregistrement d'une version du code dans l'historique Git.
- **Push** : envoi des commits sur GitHub. **Pull** : récupération des commits depuis GitHub.
- **PATH** : la liste des dossiers où Windows cherche les programmes quand on tape une commande.
- **Linker** : l'outil qui assemble les morceaux de code compilé en un programme exécutable.

## Structures du moteur

- **Moteur de jeu** : le programme qui connaît les règles et arbitre la partie. Il ne réfléchit pas.
- **Machine à états** : programme qui est toujours dans une « phase » précise (prise, jeu, terminé)
  et qui passe d'une phase à l'autre selon les actions.
- **Bitmask (masque de bits)** : façon de stocker un ensemble dans un nombre. Chaque bit (0 ou 1)
  dit si un élément est présent. Une main de belote tient dans un seul nombre de 32 bits.
- **Fonction pure** : fonction qui ne dépend que de ce qu'on lui donne et ne modifie rien d'autre.
  Facile à tester (ex. le calcul des points).
- **Graine (seed)** : nombre de départ d'un générateur pseudo-aléatoire. Même graine = même suite de
  « hasard » = même donne. Permet de rejouer exactement une partie.
- **Pseudo-aléatoire** : nombres qui ont l'air aléatoires mais sont calculés de façon déterministe.
- **Fisher-Yates** : méthode standard pour mélanger une liste de façon équitable.
- **Observation** : ce qu'un joueur voit de la partie (sa main + informations publiques).
- **Agent** : n'importe quel joueur (humain, bot, IA) qui reçoit une observation et choisit une action.
- **Information imparfaite** : chaque joueur ne voit pas tout (les mains des autres sont cachées),
  contrairement aux échecs.

## Intelligence artificielle (phases suivantes)

- **Heuristique** : règle pratique tirée de l'expérience (« je ne coupe pas mon partenaire maître »).
- **Rationalité imparfaite / température** : un bot qui choisit le plus souvent le meilleur coup,
  mais parfois un coup un peu moins bon. La température règle la fréquence de ces « erreurs ».
- **Donnes dupliquées** : chaque donne est jouée deux fois en échangeant les équipes, pour mesurer le
  talent plutôt que la chance.
- **Elo** : système de classement (celui des échecs). Battre un fort rapporte plus que battre un faible.
- **Monte-Carlo** : méthode qui estime une valeur en faisant beaucoup de tirages au hasard.
- **PIMC** (*Perfect Information Monte Carlo*) : imaginer de nombreuses répartitions possibles des
  cartes cachées, trouver le meilleur coup dans chacune, et jouer celui qui marche le mieux en moyenne.
- **Solveur à cartes visibles** : programme qui trouve le meilleur coup quand toutes les cartes sont
  connues.
- **Alpha-bêta** : algorithme qui explore l'arbre des coups possibles en évitant les branches inutiles.
- **Table de transposition** : mémoire des positions déjà calculées, pour ne pas refaire le calcul.
- **Réseau de neurones** : fonction mathématique avec beaucoup de paramètres réglables, qu'on ajuste
  à partir d'exemples pour qu'elle prenne de bonnes décisions.
- **Apprentissage par renforcement** : apprendre par essais et erreurs, en étant « récompensé » par
  les points gagnés.
- **Self-play** : l'IA s'entraîne en jouant contre elle-même.
- **Distillation** : un réseau apprend à imiter un autre bot (ex. le bot PIMC) pour démarrer avec un
  bon niveau.
- **Réseau de croyance** : réseau qui devine où sont les cartes cachées.
- **Valeur / politique** : la valeur estime combien une position va rapporter ; la politique indique
  quels coups ont l'air bons.
