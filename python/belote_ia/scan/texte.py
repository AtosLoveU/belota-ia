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
    """Mes 5 premières cartes : à chaque image, les 5 cartes de mes 8 (jouées ensuite) qui
    ressemblent le plus aux 5 index lus ; puis la réponse la plus fréquente."""
    votes = {}
    for idx in frames:
        left = set(mine); got = []
        for sc in sorted(idx, key=lambda d: -max(d.get(c, -9) for c in mine)):
            c = max(left, key=lambda c: sc.get(c, -9)) if left else None
            if c is None: break
            got.append(c); left.discard(c)
        if len(got) == 5:
            k = tuple(sorted(got)); votes[k] = votes.get(k, 0) + 1
    return list(max(votes, key=votes.get)) if votes else None


def read_turned(frames, main, owner):
    """La carte retournée : la somme des notes sur toutes les images, parmi les cartes jouées
    qui ne sont pas dans mes 5 premières."""
    if not frames: return None
    cand = [c for c in owner if c not in main]
    tot = {c: sum(sc.get(c, 0) for sc in frames) for c in cand}
    return max(tot, key=tot.get)


def deal_to_text(d, number=0):
    """Renvoie (texte, remarques). d : une donne lue par Reader."""
    notes=[]
    tricks=d["tricks"]
    if len(tricks)!=8:
        raise ValueError(f"{len(tricks)} plis lus au lieu de 8 (donne filmée en partie ?)")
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
    for p in ("apres","partenaire","avant"):
        cards=[c for c,o in owner.items() if o==p]
        dec=best_declaration(cards)
        if dec: lines.append(f"montre {p}: "+" ".join(dec))
    for t in tricks:
        lines.append("pli: "+" ".join(f"{p}={t[p]}" for p in ("moi","apres","partenaire","avant")))
    return "\n".join(lines), notes

