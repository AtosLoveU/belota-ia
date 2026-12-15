"""Des donnes lues au fichier texte de l'import (`python -m belote_ia.import_partie`).

Ce qui n'est pas lu à l'écran est déduit :
- l'atout : la couleur des cartes dorées du cadre « Dernier pli » ;
- le preneur : celui qui a joué la carte retournée (le preneur la prend toujours) ;
- les enchères : au 1er tour si l'atout est la couleur retournée (tout le monde passe jusqu'au
  preneur), sinon au 2e tour (4 « passe », puis jusqu'au preneur) ;
- mes cartes reçues : mes 8 cartes (jouées dans les plis) moins mes 5 premières ;
- les annonces des autres : on suppose que chacun a annoncé sa meilleure annonce s'il en avait
  une (toutes leurs cartes sont connues à la fin). Seule la meilleure équipe marque, donc une
  annonce plus petite que celle de l'autre équipe ne change rien.
"""

import collections
import itertools

PLACES_ORDER = ["moi", "apres", "partenaire", "avant"]
SEQ=["7","8","9","10","V","D","R","A"]
CARRE={"V","9","A","10","R","D"}

def best_declaration(cards):
    """Meilleure annonce d'une main (cartes « 10♥ »…) : liste de cartes, ou [] s'il n'y en a pas."""
    best=[]; bestv=(0,0)
    for s in "♠♥♦♣":
        have=[r for r in SEQ if r+s in cards]
        run=[]
        for r in SEQ:
            if r in have: run.append(r)
            else:
                run=[]
            if len(run)>=3:
                v=(20 if len(run)==3 else 50 if len(run)==4 else 100, SEQ.index(run[-1]))
                if v>bestv: bestv=v; best=[x+s for x in run]
    for r in CARRE:
        if all(r+s in cards for s in "♠♥♦♣"):
            v=(200 if r=="V" else 150 if r=="9" else 100, 10)
            if v>bestv: bestv=v; best=[r+s for s in "♠♥♦♣"]
    return best

def read_hand(frames, mine):
    """Mes 5 premières cartes : à chaque image, chaque index lu est rapproché de la plus
    ressemblante de mes 8 cartes (jouées ensuite) ; chaque carte reçoit une voix par image, et
    les 5 cartes qui en ont le plus sont gardées. Une image où une carte est cachée ou mal
    découpée (4 index sur 5) compte quand même pour les 4 autres."""
    votes = collections.Counter(); score = collections.Counter()
    for idx in frames:
        left = set(mine)
        for sc in sorted(idx, key=lambda d: -max(d.get(c, -9) for c in mine)):
            if not left: break
            c = max(left, key=lambda c: sc.get(c, -9))
            votes[c] += 1; score[c] += sc.get(c, 0); left.discard(c)
    ranked = sorted(mine, key=lambda c: (votes[c], score[c]), reverse=True)
    if votes[ranked[4]] == 0 if len(ranked) > 4 else True:
        return None
    return sorted(ranked[:5])


def read_turned(frames, main, owner):
    """La carte retournée, parmi les cartes jouées qui ne sont pas dans mes 5 premières : la
    réponse la plus fréquente des images (un vote : quelques images floues, où ♣ et ♠ se
    ressemblent, ne l'emportent pas sur les autres), la somme des notes départageant."""
    if not frames: return None
    cand = [c for c in owner if c not in main]
    votes = collections.Counter(max(cand, key=lambda c: sc.get(c, -9)) for sc in frames)
    tot = {c: sum(sc.get(c, 0) for sc in frames) for c in cand}
    return max(cand, key=lambda c: (votes[c], tot[c]))


ALL_CARDS=[r+s for s in "♠♥♦♣" for r in ("7","8","9","10","V","D","R","A")]


def deal_to_text(d, number=0):
    """Renvoie (texte, remarques). d : une donne lue par Reader.

    Si un seul pli manque (le dernier disparaît parfois très vite sous l'écran de fin de donne, le
    premier peut être mal lu), il est reconstitué : ses 4 cartes sont celles qui n'ont pas été
    vues, une par joueur, à une place et dans une répartition que le moteur accepte."""
    tricks=d["tricks"]
    b=d["bid"]
    missing=[x for x,ok in (("mes 5 premières cartes",b["hand"]),("premier joueur",b["premier"]),
                            ("carte retournée",b["turned"])) if not ok]
    if missing:
        # Sans les enchères, la donne serait importée avec des cartes inventées : mieux vaut
        # l'ignorer (souvent : lecture lancée après le début de la donne).
        raise ValueError("enchères non lues ("+", ".join(missing)+") : donne commencée avant la lecture ?")
    if len(tricks)==7:
        rest=[c for c in ALL_CARDS if c not in {c for t in tricks for c in t.values()}]
        from ..import_partie import ImportError_, build_state, parse

        good=[]
        # Le pli manquant est le plus souvent le dernier, parfois le premier (lecture lancée
        # juste à temps) : on essaie toutes les places, en commençant par la fin.
        for pos in (7,0,*range(1,7)):
            for perm in itertools.permutations(rest):
                miss=dict(zip(PLACES_ORDER,perm, strict=True))
                try:
                    txt,notes=_deal_text(d,[*tricks[:pos],miss,*tricks[pos:]])
                    build_state("regles",parse("bot: regles\n"+txt)[1][0],number)
                except (ImportError_, ValueError, StopIteration):
                    continue
                good.append((pos,txt,notes))
            if good:
                break
        if not good:
            raise ValueError("7 plis lus au lieu de 8, et le pli manquant n'a pas pu être reconstitué")
        pos,txt,notes=good[0]
        notes=[*notes,f"pli {pos+1} non vu : reconstitué ({len(good)} répartition(s) possible(s)"
               + (", la première est prise : à vérifier" if len(good)>1 else "")+")"]
        return txt,notes
    if len(tricks)!=8:
        raise ValueError(f"{len(tricks)} plis lus au lieu de 8"
                         + (" (donne commencée avant le lancement de la lecture ?)" if len(tricks)<7 else ""))
    return _deal_text(d,tricks)


def _deal_text(d, tricks):
    notes=[]
    owner={c:p for t in tricks for p,c in t.items()}
    mine=[c for t in tricks for p,c in t.items() if p=="moi"]
    trump=max("♠♥♦♣",key=lambda s:d["gold"].get(s,0))
    b=d["bid"]
    premier=b["premier"].most_common(1)[0][0] if b["premier"] else None
    if premier is None: notes.append("premier joueur non lu"); premier="moi"
    main=read_hand(b["hand"], mine)
    if main is None: notes.append("mes 5 premières cartes non lues"); main=mine[:5]
    turned=read_turned(b["turned"], main, owner)
    if turned is None:
        notes.append("carte retournée non lue"); turned=next(c for c in owner if c[-1]==trump and c not in main)
    taker=owner[turned]
    order=PLACES_ORDER[PLACES_ORDER.index(premier):]+PLACES_ORDER[:PLACES_ORDER.index(premier)]
    upto=order.index(taker)
    if turned[-1]==trump:
        bids=["passe"]*upto+["prend"]
    else:
        bids=["passe"]*(4+upto)+["prend "+trump]
    received=[c for c in mine if c not in main and not (taker=="moi" and c==turned)]
    lines=["donne", f"# lue automatiquement ; atout {trump}, preneur : {taker}",
           f"premier: {premier}", "main: "+" ".join(main), f"retournee: {turned}",
           "encheres: "+" ".join(bids), "recu: "+" ".join(received)]
    # Annonces des autres : on ne les voit pas encore à l'écran. Sur belote.com (partie du 15/12),
    # les scores affichés montrent qu'elles n'avaient pas été faites : elles sont donc écrites en
    # commentaire, à décommenter (enlever le « # ») si elles ont été annoncées.
    possible=[]
    for p in ("apres","partenaire","avant"):
        cards=[c for c,o in owner.items() if o==p]
        dec=best_declaration(cards)
        if dec: possible.append(f"# montre {p}: "+" ".join(dec))
    if possible:
        lines.append("# annonces possibles (non comptées ; enlever le « # » si elles ont été faites) :")
        lines+=possible
    for t in tricks:
        lines.append("pli: "+" ".join(f"{p}={t[p]}" for p in ("moi","apres","partenaire","avant")))
    return "\n".join(lines), notes

