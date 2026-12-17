"""Des donnes lues au fichier texte de l'import (`python -m belote_ia.import_partie`).

Ce qui n'est pas lu à l'écran est déduit :
- l'atout : la couleur des cartes dorées du cadre « Dernier pli » ;
- le preneur : celui qui a joué la carte retournée (le preneur la prend toujours) ;
- les enchères : au 1er tour si l'atout est la couleur retournée (tout le monde passe jusqu'au
  preneur), sinon au 2e tour (4 « passe », puis jusqu'au preneur) ;
- mes cartes reçues : mes 8 cartes (jouées dans les plis) moins mes 5 premières ;
- le preneur et l'atout se lisent aussi sur la pastille d'atout (sous le nom du preneur) : quand
  elle a été vue, c'est elle qui compte (plus sûr que la carte retournée, lue en petit) ;
- donne incomplète (lecture arrêtée en cours de donne, partie quittée) : mes 8 cartes sont lues
  dans ma main après la prise ; la donne est écrite avec « arretee: oui » et importée comme
  inachevée ;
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


def read_full(frames, cand, played):
    """Mes 8 cartes, lues dans ma main après la prise (des images à 8 ou 7 cartes) : mes cartes
    jouées, plus celles qui ont le plus de voix parmi les candidates (les cartes qu'aucun autre
    joueur n'a jouées). Comme pour `read_hand`, chaque index lu d'une image va à une carte
    différente. Renvoie (mes 8 cartes, cartes douteuses), ou None s'il manque des cartes. Douteuse :
    une carte non jouée dont la jumelle de même rang et de même couleur d'encre (♣/♠, ♥/♦) a eu
    presque autant de voix (♣ et ♠ se ressemblent en petit)."""
    votes=collections.Counter(); score=collections.Counter()
    for idx in frames:
        left=set(cand)
        for sc in sorted(idx, key=lambda d: -max(d.get(c, -9) for c in cand)):
            if not left: break
            c=max(left, key=lambda c: sc.get(c, -9))
            votes[c]+=1; score[c]+=sc.get(c, 0); left.discard(c)
    others=sorted((c for c in cand if c not in played and votes[c]>0),
                  key=lambda c: (votes[c], score[c]), reverse=True)
    mine=[*played, *others[:8-len(played)]]
    if len(mine)!=8: return None
    twin={"♣":"♠","♠":"♣","♥":"♦","♦":"♥"}
    doubt=[c for c in others[:8-len(played)]
           if (t:=c[:-1]+twin[c[-1]]) in cand and t not in mine and votes[t]>=votes[c]/2]
    return mine, doubt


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
        # Le pli manquant (belote.com enchaîne parfois deux plis si vite que le cadre « Dernier
        # pli » saute l'un d'eux) : on essaie toutes les places.
        for pos in range(8):
            for perm in itertools.permutations(rest):
                miss=dict(zip(PLACES_ORDER,perm, strict=True))
                try:
                    txt,notes=_deal_text(d,[*tricks[:pos],miss,*tricks[pos:]])
                    build_state("regles",parse("bot: regles\n"+txt)[1][0],number)
                except (ImportError_, ValueError, StopIteration):
                    continue
                good.append((pos,txt,notes))
        if not good:
            raise ValueError("7 plis lus au lieu de 8, et le pli manquant n'a pas pu être reconstitué")
        # Quelle place ? Le nombre de cartes de ma main, compté quand chaque pli lu est apparu,
        # dit combien de plis étaient joués (à une carte près : j'ai pu jouer au pli suivant).
        hands=d.get("hands") or []
        def misfit(pos):
            err=0
            for i,h in enumerate(hands[:len(tricks)]):
                left=8-(i+1 if i<pos else i+2)
                err+=min(abs(h-left),abs(h-(left-1)))
            return err
        fit={pos:misfit(pos) for pos in {g[0] for g in good}}
        best=min(fit.values())
        places=sorted(pos for pos,e in fit.items() if e==best)
        pick=7 if 7 in places else places[-1]
        good=[g for g in good if g[0]==pick]
        pos,txt,notes=good[0]
        notes=[*notes,f"pli {pos+1} non vu : reconstitué ({len(good)} répartition(s) possible(s)"
               + (", la première est prise : à vérifier" if len(good)>1 else "")
               + (f" ; places possibles : {', '.join(str(p+1) for p in places)}" if len(places)>1 else "")+")"]
        return txt,notes
    if len(tricks)!=8:
        if d.get("chip") and b.get("full"):
            return _stopped_text(d, tricks)
        raise ValueError(f"{len(tricks)} plis lus au lieu de 8"
                         + (" (donne commencée avant le lancement de la lecture ?)" if len(tricks)<7 else ""))
    return _deal_text(d,tricks)


def _bids(premier, taker, turned, trump):
    """Les enchères, déduites : 1er tour si l'atout est la couleur retournée, sinon 2e tour."""
    order=PLACES_ORDER[PLACES_ORDER.index(premier):]+PLACES_ORDER[:PLACES_ORDER.index(premier)]
    upto=order.index(taker)
    if turned[-1]==trump:
        return ["passe"]*upto+["prend"]
    return ["passe"]*(4+upto)+["prend "+trump]


def _message(d):
    """Ce qui a été lu du message des annonces : « vous 20 », « ils 50 », « ils » (nombre pas
    lu), « egalite », ou « aucune » (rien vu)."""
    msg=d.get("msg")
    if not msg: return "aucune"
    kinds=collections.Counter()
    for (k,_n),c in msg.items(): kinds[k]+=c
    kind=kinds.most_common(1)[0][0]
    nums=collections.Counter({n:c for (k,n),c in msg.items() if k==kind and n is not None})
    return kind+(f" {nums.most_common(1)[0][0]}" if nums else "")


def _chip(d):
    """(preneur, atout) lus sur la pastille d'atout, ou None si elle n'a pas été assez vue."""
    if not d.get("chip"): return None
    (taker,trump),n=d["chip"].most_common(1)[0]
    return (taker,trump) if n>=3 else None


def _stopped_text(d, tricks):
    """Donne incomplète (moins de 8 plis lus : lecture arrêtée en cours de donne, partie quittée,
    plis illisibles) : on écrit ce qui a été vu (mes 8 cartes, les plis lus) ; la donne est
    importée comme inachevée."""
    b=d["bid"]; notes=[]
    chip=_chip(d)
    if chip is None:
        raise ValueError(f"{len(tricks)} plis lus, et le preneur n'a pas pu être lu (pastille d'atout)")
    taker,trump=chip
    owner={c:p for t in tricks for p,c in t.items()}
    played=[t["moi"] for t in tricks]
    got=read_full([*b["full"], *b["hand"]], [c for c in ALL_CARDS if owner.get(c,"moi")=="moi"], played)
    if got is None:
        raise ValueError(f"{len(tricks)} plis lus, et mes 8 cartes n'ont pas pu être lues")
    mine,doubt=got
    if doubt:
        notes.append("cartes non jouées peu sûres (♣/♠ ou ♥/♦ à vérifier) : "+" ".join(doubt))
    main=read_hand(b["hand"], mine)
    if main is None:
        raise ValueError(f"{len(tricks)} plis lus, et mes 5 premières cartes n'ont pas pu être lues")
    premier=b["premier"].most_common(1)[0][0]
    # La carte retournée est chez le preneur : jouée par lui, ou pas encore jouée.
    if taker=="moi":
        cand=[c for c in mine if c not in main]
    else:
        cand=[c for c in ALL_CARDS if owner.get(c)==taker or (c not in owner and c not in mine)]
    turned=read_turned(b["turned"], main, {c:None for c in cand})
    bids=_bids(premier, taker, turned, trump)
    received=[c for c in mine if c not in main and not (taker=="moi" and c==turned)]
    lines=["donne", f"# lue automatiquement ; atout {trump}, preneur : {taker}",
           f"# donne incomplète : {len(tricks)} pli(s) lu(s) sur 8, importée comme inachevée",
           "arretee: oui",
           f"premier: {premier}", "main: "+" ".join(main), f"retournee: {turned}",
           "encheres: "+" ".join(bids), "recu: "+" ".join(received)]
    # Un pli manquant au milieu rend la suite impossible (mauvais joueur qui commence) : on garde
    # les plis lus jusqu'au trou.
    from ..import_partie import ImportError_, build_state, parse

    keep=len(tricks)
    while keep>0:
        txt="\n".join([*lines,*("pli: "+" ".join(f"{p}={t[p]}" for p in PLACES_ORDER) for t in tricks[:keep])])
        try:
            build_state("regles",parse("bot: regles\n"+txt)[1][0],1)
            break
        except (ImportError_, ValueError):
            keep-=1
    if keep==0:
        raise ValueError(f"{len(tricks)} plis lus, impossibles à rejouer (pli manquant au début ?)")
    notes.append(f"seulement {len(tricks)} pli(s) lu(s) sur 8 (lecture arrêtée ? partie quittée ? plis"
                 " sautés par le cadre « Dernier pli » ?) : donne enregistrée comme inachevée"
                 + (f" ; un pli manque après le {keep}e : les {len(tricks)-keep} suivant(s) sont écartés"
                    if keep<len(tricks) else ""))
    return txt.replace(f"{len(tricks)} pli(s) lu(s) sur 8",f"{keep} pli(s) gardé(s) sur 8"), notes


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
    chip=_chip(d)
    if chip:
        # Preneur et atout lus sur la pastille : la carte retournée est une des cartes du preneur.
        taker,trump=chip
        theirs={c:p for c,p in owner.items() if p==taker and c not in main}
        turned=read_turned(b["turned"], main, theirs)
        if turned is None:
            notes.append("carte retournée non lue")
            turned=next((c for c in theirs if c[-1]==trump), next(iter(theirs)))
    else:
        turned=read_turned(b["turned"], main, owner)
        if turned is None:
            notes.append("carte retournée non lue"); turned=next(c for c in owner if c[-1]==trump and c not in main)
        taker=owner[turned]
    bids=_bids(premier, taker, turned, trump)
    received=[c for c in mine if c not in main and not (taker=="moi" and c==turned)]
    lines=["donne", f"# lue automatiquement ; atout {trump}, preneur : {taker}",
           f"premier: {premier}", "main: "+" ".join(main), f"retournee: {turned}",
           "encheres: "+" ".join(bids), "recu: "+" ".join(received)]
    # Annonces : belote.com écrit au centre, après le 1er pli, qui les remporte (« Vous marquez
    # 20 pts », « Ils marquent 50 pts », « Égalité… »). Les annonces possibles de chacun sont
    # connues (toutes les cartes le sont à la fin) ; l'import choisit qui a annoncé pour retrouver
    # ce message (« annonces vues »). Message pas vu alors que les deux premiers plis l'ont été :
    # personne n'a annoncé.
    seen=_message(d) if "msg" in d else None  # (lectures d'avant : pas de message lu)
    possible=[]
    for p in ("apres","partenaire","avant"):
        cards=[c for c,o in owner.items() if o==p]
        dec=best_declaration(cards)
        if dec: possible.append(f"possible {p}: "+" ".join(dec))
    if seen:
        lines.append("annonces vues: "+seen)
        lines+=possible
    elif possible:
        lines.append("# annonces possibles (non comptées ; enlever le « # » si elles ont été faites) :")
        lines+=["# montre "+x[len("possible "):] for x in possible]
    for t in tricks:
        lines.append("pli: "+" ".join(f"{p}={t[p]}" for p in ("moi","apres","partenaire","avant")))
    return "\n".join(lines), notes

