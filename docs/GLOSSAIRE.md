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
- **PyO3** : bibliothèque Rust qui permet d'appeler du code Rust depuis Python.
- **maturin** : outil qui compile un projet PyO3 et l'installe comme paquet Python.
- **Paquet / module Python** : un ensemble de fichiers de code qu'on importe avec `import`.
  Notre paquet s'appelle `belote_ia` ; le moteur compilé en est le module `belote_ia._moteur`.
- **abi3** : mode de compilation qui produit un module compatible avec toutes les versions de
  Python à partir d'une version minimale (ici 3.10).
- **Environnement virtuel (venv)** : un dossier (`.venv`) qui contient une installation Python
  propre au projet, pour que ses bibliothèques ne se mélangent pas avec celles des autres projets.
- **pytest** : outil qui lance les tests écrits en Python.
- **Dictionnaire (Python)** : une table de correspondance clé → valeur, par exemple
  `{"trump": 1, "hand": [3, 12, 30]}`.

- **Serveur web** : programme qui attend les connexions des navigateurs et leur répond.
- **FastAPI** : bibliothèque Python pour écrire un serveur web. **uvicorn** : le programme qui le fait tourner.
- **WebSocket** : connexion entre le navigateur et le serveur qui reste ouverte, dans laquelle les
  deux côtés peuvent envoyer des messages à tout moment (contrairement à une page classique, où
  le navigateur doit redemander).
- **HTML / CSS / JavaScript** : les trois langages d'une page web : la structure, l'apparence, et
  le comportement (réagir aux clics, afficher l'état reçu).
- **localhost** : « ce PC-ci ». `http://localhost:8000` = le serveur qui tourne sur votre machine.
- **Adresse IP locale** : l'adresse de votre PC sur votre réseau Wi-Fi (ex. 192.168.1.20), que
  les autres appareils du même réseau utilisent pour le joindre.
- **API** : un ensemble d'adresses qu'un programme (ici la page web) appelle pour obtenir des
  données ou déclencher une action, sans passer par une page à afficher.
- **JSON** : format de texte structuré pour échanger des données (listes, dictionnaires, nombres).
- **Fil d'exécution (thread)** : une tâche qui tourne en parallèle du reste du programme ; ici,
  un duel long sans bloquer le jeu.
- **Port** : le numéro qui distingue les programmes à l'écoute sur une même machine (ici 8000).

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

## Bots et statistiques

- **Compter les cartes** : retenir les cartes tombées et en déduire ce que les autres ont encore.
- **Couleur coupée** : un joueur n'a plus de cartes de cette couleur (il ne peut plus fournir).
- **Carte maîtresse** : la plus forte carte restante d'une couleur.
- **Charger** : mettre une carte qui vaut des points dans un pli que son partenaire va gagner.
- **Note (score) d'une action** : nombre calculé par le bot pour dire à quel point une action est
  bonne (ici, en points espérés).
- **Softmax** : façon de choisir au hasard en favorisant les meilleures notes. La probabilité de
  chaque action est proportionnelle à e^(note / température).
- **Loi hypergéométrique** : le calcul de probabilité d'un tirage sans remise. Ici : « si ce
  joueur a 5 cartes parmi 12 inconnues, quelle chance qu'il ait au moins un des 2 atouts
  dangereux ? »
- **Marge d'erreur (intervalle de confiance à 95 %)** : un résultat « +5 ± 3 » veut dire que la
  vraie valeur est très probablement entre +2 et +8. Si la marge contient 0, on ne peut pas
  conclure qu'un bot est meilleur.
- **Base de données** : fichier organisé en tables (comme des feuilles de calcul) qu'on interroge
  avec le langage SQL.
- **SQLite** : base de données contenue dans un seul fichier, intégrée à Python.

- **Elo** : score de force ; la différence de score entre deux joueurs prédit la probabilité que
  l'un batte l'autre (200 points ≈ 76 %).
- **Modèle de Bradley-Terry** : méthode qui calcule la force de chaque joueur à partir de toutes
  les victoires et défaites d'un coup (l'Elo n'en est qu'une échelle).
- **Repère (ancre)** : le joueur dont on fixe le score (ici « Règles » = 1500) pour que les autres
  scores aient un sens.
- **Processus (en parallèle)** : un programme indépendant ; plusieurs processus peuvent tourner en
  même temps sur des cœurs différents du processeur.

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
- **Solveur à cartes visibles** (en anglais *double-dummy solver*) : programme qui trouve le
  meilleur coup quand toutes les cartes sont connues.
- **Minimax** : méthode de recherche où chaque camp choisit le coup le meilleur pour lui ; on
  explore l'arbre des coups possibles jusqu'à la fin de la donne.
- **Monde (déterminisation)** : une répartition imaginée des cartes cachées, cohérente avec tout
  ce qu'on sait.
- **Fusion de stratégies** : défaut du PIMC. En calculant chaque monde comme si on voyait toutes
  les cartes, on suppose qu'on saura jouer différemment selon la vraie répartition, alors qu'on
  ne la connaît pas.
- **Alpha-bêta** : algorithme qui explore l'arbre des coups possibles en évitant les branches inutiles.
- **Table de transposition** : mémoire des positions déjà calculées, pour ne pas refaire le calcul.
- **MTD(f)** : façon de trouver la valeur exacte d'une position par une suite de questions
  « oui/non » (« la valeur dépasse-t-elle X ? »), chacune très rapide, au lieu d'un seul calcul
  complet. Même résultat, moins de positions examinées.
- **Borne** : valeur dont on sait que le vrai résultat ne peut pas passer au-dessus (borne haute)
  ou en dessous (borne basse).
- **Réseau de neurones** : fonction mathématique avec beaucoup de paramètres réglables, qu'on ajuste
  à partir d'exemples pour qu'elle prenne de bonnes décisions.
- **Apprentissage par renforcement** : apprendre par essais et erreurs, en étant « récompensé » par
  les points gagnés.
- **Oubli (catastrophique)** : quand un réseau qui apprend une nouvelle tâche (ou avec une autre
  méthode) perd ce qu'il savait faire avant. Ici, le renforcement effaçait ce que l'imitation
  venait d'apprendre (GUIDE 6.4).
- **Cibles douces** : au lieu d'apprendre seulement « la bonne réponse », le réseau apprend une
  répartition de probabilités sur toutes les réponses (ici, d'après la note de chaque carte).
- **Regret** : ce qu'on perd en moyenne en jouant un coup au lieu du meilleur coup (ici, en
  points, d'après une recherche de référence très précise).
- **Self-play** : l'IA s'entraîne en jouant contre elle-même.
- **Distillation** : un réseau apprend à imiter un autre bot (ex. le bot PIMC) pour démarrer avec un
  bon niveau.
- **Couche, neurone** : un réseau est fait de couches successives ; chaque neurone calcule une
  somme pondérée de ses entrées puis la transforme. Les « poids » sont les paramètres appris.
- **Époque** : un passage complet sur toutes les données d'apprentissage.
- **Précision** : part des décisions où le réseau choisit la même action que le professeur.
- **Logit** : la note brute donnée par le réseau à une action, avant transformation en probabilité.
- **PyTorch** : bibliothèque Python pour créer et entraîner des réseaux de neurones, sur le
  processeur ou la carte graphique (CUDA).
- **CUDA** : la technologie de NVIDIA qui permet de calculer sur la carte graphique.
- **PPO** (*Proximal Policy Optimization*) : méthode d'apprentissage par renforcement qui ajuste
  les probabilités par petits pas pour rester stable.
- **Avantage** : à quel point le résultat d'une action a été meilleur (ou pire) que ce que le
  réseau prévoyait.
- **Banc d'essai réel** : comparer des bots sur les décisions de vraies parties enregistrées, en
  rejouant chaque choix avec les vraies cartes (voir GUIDE 6.20).
- **Variante de règles** : un petit écart aux règles du projet, par exemple celles de belote.com
  (annonces hors contrat).
- **Entrées dérivées** : informations calculées d'avance et données au réseau en plus de ce
  qu'il voit (mes cartes maîtresses, qui gagne le pli…), alors qu'il pourrait les déduire seul.
- **Élargir un réseau** : lui ajouter des entrées dont les poids valent 0 au départ ; il joue
  d'abord exactement comme avant, puis apprend à s'en servir.
- **Entropie** : mesure de l'hésitation du réseau ; élevée = il essaie beaucoup d'actions, basse =
  il est sûr de lui.
- **Pool d'adversaires** : ensemble varié de joueurs contre et avec lesquels le réseau s'entraîne.
- **Réseau de croyance** : réseau qui devine où sont les cartes cachées.
- **Valeur / politique** : la valeur estime combien une position va rapporter ; la politique indique
  quels coups ont l'air bons.
- **Cœurs P et cœurs E** : les processeurs Intel récents ont des cœurs « performance » (rapides) et
  des cœurs « efficacité » (environ deux fois plus lents). Un i5-13450HX en a 6 P et 4 E.
- **Hyperthreading (second fil)** : un cœur P peut faire tourner deux fils d'exécution à la fois,
  mais le second n'apporte qu'environ 20 % de vitesse en plus. Windows compte les fils, pas les
  cœurs : il annonce 16 « processeurs » pour 6 cœurs P + 4 cœurs E.
- **Processus** : un programme en cours d'exécution. Plusieurs processus tournent en même temps
  sur des cœurs différents ; ils ne partagent pas leur mémoire et s'échangent des données (ici,
  les poids du réseau et les décisions jouées).
- **numpy** : bibliothèque Python de calcul sur des tableaux de nombres (matrices), très rapide.
- **Calibration** : petite mesure de vitesse faite sur le PC lui-même (≈ 45 s), pour que les durées
  estimées collent à la réalité.
- **Réseau de croyance** : réseau de neurones qui estime, pour chaque carte cachée, la
  probabilité que chaque autre joueur l'ait (« ce que je crois de leurs mains »).
- **Export (.bin)** : copie des nombres appris par un réseau dans un format simple, lu par le
  moteur Rust sans passer par Python.
- **µs (microseconde)** : un millionième de seconde.
- **Itération experte** : boucle d'apprentissage où un « expert » (ici le bot hybride : réseau +
  recherche) joue, puis le réseau apprend à l'imiter ; le réseau devient meilleur, donc l'expert
  construit dessus aussi, et on recommence. C'est le principe d'AlphaZero.
- **Fin de donne calculée** : dans les donnes imaginées par le bot hybride, quand il ne reste
  que quelques cartes (5 par défaut), la suite n'est plus jouée par le réseau mais calculée
  exactement par le solveur, comme si toutes les cartes étaient visibles.
- **Valeur d'action (Q)** : le résultat moyen qu'on peut espérer en choisissant une action
  donnée dans une situation donnée. Le réseau de prise prédit la valeur de chaque enchère.
- **Exploration** : choisir parfois une action au hasard pendant la génération des données,
  pour apprendre aussi ce que rapportent les choix qu'on ne fait pas d'habitude.
- **Version d'un bot (arène)** : une étiquette qui change quand le bot change (par exemple la
  date du réseau qu'il utilise). Les résultats obtenus avec une ancienne version sont ignorés.
- **Modélisation du partenaire** : tenir compte de la façon dont joue le partenaire réel (un
  humain, pas une copie du bot) dans ses propres décisions.
- **Candidat** : nouveau réseau produit par un tour d'itération experte. Il ne remplace le réseau
  actuel que s'il le bat en duel (« sélection »).
- **Enchères par la recherche** : au lieu de laisser le réseau décider de prendre, le bot imagine
  des donnes complètes compatibles avec sa main et la carte retournée, joue chaque enchère
  possible jusqu'au bout avec le réseau, et garde celle qui rapporte le plus en moyenne.

- **Modèle (de reconnaissance)** : des exemples connus auxquels on compare ce qu'on voit à l'écran.
- **Vote** : garder la réponse la plus fréquente parmi plusieurs lectures.
- **Pastille d'atout** : sur belote.com, le petit rond sous le nom du preneur, avec le symbole de
  l'atout. La lecture s'en sert pour savoir qui a pris et à quelle couleur.
- **Recadrage fin** : chercher, à quelques pixels près, la position exacte d'une carte avant de la
  reconnaître, au lieu de la lire à une place fixe.
