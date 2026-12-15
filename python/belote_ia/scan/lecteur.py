"""Lecture d'une partie belote.com image par image : les plis (cadre « Dernier pli ») et le début
de chaque donne (qui commence, la carte retournée, mes 5 premières cartes).

On donne au lecteur les images dans l'ordre, environ 3 par seconde (vidéo ou captures d'écran),
déjà ramenées à 2340x1080. Il repère un nouveau pli quand le cadre « Dernier pli » change puis
reste immobile, et une nouvelle donne quand ce cadre se vide. Pendant les enchères (ma main a 5
cartes), il compte ses lectures (« votes ») : le badge « 1er », la carte retournée, ma main.
"""

import collections

import cv2
import numpy as np

from .cadre import BOX, is_gold, slot_crops
from .cadre import classify as classify_box
from .index import find_center_index, find_indices
from .index import scores as corner_scores

BADGES={"partenaire":(1377,19),"avant":(2253,336),"moi":(220,815),"apres":(116,336)}
PLACES=["moi","apres","partenaire","avant"]
#: Écart minimal entre la meilleure carte et la suivante pour accepter une lecture du cadre (en
#: dessous : image floue, cadre assombri par l'écran de fin de donne, animation…).
MIN_MARGIN=0.05
#: Une lecture moins nette (écart d'au moins LOW_MARGIN) est acceptée si elle est identique sur
#: SAME_READS images de suite, cadre immobile et non assombri : une erreur, elle, varie d'une image
#: à l'autre (premier pli du 15/12 : R♥ lu avec un écart de 0,025, mais trois fois de suite).
LOW_MARGIN=0.015
SAME_READS=3

def is_empty(box):
    hsv=cv2.cvtColor(box,cv2.COLOR_BGR2HSV); h,s,v=cv2.split(hsv)
    card=((s<60)&(v>170))|((h>10)&(h<35)&(v>120))
    return card.mean()<0.05

class Reader:
    """On lui donne les images une par une (2340x1080), dans l'ordre, environ 3 par seconde."""
    def __init__(self, model, log=None):
        self.m=model; self.prev=None; self.changed=True; self.quiet=0; self.n=0
        self.deals=[]; self.cur=None; self.last=None; self.bid=self._new_bid()
        self.log=log or (lambda msg: None)  # messages au fil de la lecture (mode direct)
        self.doubt=0  # images où le cadre était immobile mais illisible (pour les messages)
        self.empty_run=0  # images de suite où le cadre est vide
        self.pending=(None,0)  # lecture moins nette, et combien de fois de suite elle a été faite
    def _new_bid(self):
        # On garde les notes de chaque lecture (pas seulement la meilleure carte) : à la fin de la
        # donne, on connaît mes 8 cartes, ce qui permet de choisir parmi elles seulement.
        return {"premier":collections.Counter(),"turned":[],"hand":[],"frames":0,"tops":[],"strange":0}
    def _bidding(self, fr):
        """Pendant les enchères (ma main a 5 cartes) : qui commence, carte retournée, ma main."""
        idx=find_indices(fr,740,960)
        if len(idx)!=5: return
        hand=[corner_scores(fr,r,s,self.m["corner"]) for r,s in idx]
        top={max(sc,key=sc.get) for sc in hand}
        # Une autre main que celle des images précédentes (donne redistribuée : tout le monde a
        # passé, aucun pli n'a été joué) → on repart de zéro, pour ne pas mélanger deux donnes.
        known=collections.Counter(c for t in self.bid["tops"] for c in t)
        usual={c for c,_ in known.most_common(5)}
        if len(self.bid["tops"])>=3 and len(top&usual)<=2:
            self.bid["strange"]+=1
            if self.bid["strange"]>=3:
                self.bid=self._new_bid()
                self.log("nouvelle main (donne redistribuée ?)")
        else:
            self.bid["strange"]=0
        b=self.bid; b["frames"]+=1; b["tops"].append(top)
        b["hand"].append(hand)
        g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
        r=cv2.matchTemplate(g,self.m["badge"],cv2.TM_CCOEFF_NORMED); _,mx,_,loc=cv2.minMaxLoc(r)
        if mx>0.6:
            who=min(BADGES,key=lambda k:(BADGES[k][0]-loc[0])**2+(BADGES[k][1]-loc[1])**2)
            if (BADGES[who][0]-loc[0])**2+(BADGES[who][1]-loc[1])**2<80**2: b["premier"][who]+=1
        ci=find_center_index(fr)
        if ci:
            b["turned"].append(corner_scores(fr,*ci,self.m["corner"]))
    def feed(self, fr):
        self.n+=1
        box=fr[BOX[1]:BOX[1]+240, BOX[0]:BOX[0]+300]
        g=cv2.cvtColor(cv2.resize(box,(150,120)),cv2.COLOR_BGR2GRAY).astype(np.int16)
        d=np.abs(g-self.prev).mean() if self.prev is not None else 99
        self.prev=g
        empty=is_empty(box)
        self.empty_run=self.empty_run+1 if empty else 0
        if (empty or self.cur is None) and self.n%3==0:
            self._bidding(fr)
        if d>4: self.changed=True; self.quiet=0; self.doubt=0; self.pending=(None,0); return
        self.quiet+=1
        if not self.changed or self.quiet<2: return
        if empty:
            # Entre deux plis, le cadre se vide un court instant : la donne n'est finie que s'il
            # reste vide au moins 2 secondes (6 images ; entre deux donnes, il l'est bien plus).
            if self.empty_run<6: return
            self.changed=False
            if self.cur is not None:
                self.log(f"fin de la donne {len(self.deals)} ({len(self.cur['tricks'])} plis lus)")
            self.cur=None; self.last=None; return
        trick={}; low=1.0; gold={}; dim=255
        for k,crop in slot_crops(fr).items():
            c,g2=classify_box(crop,self.m["box"]); trick[k]=c; low=min(low,g2); gold[k]=is_gold(crop)
            dim=min(dim,float(np.median(crop.max(axis=2))))
        if dim<160:
            # Cadre assombri (écran de fin de donne ou de partie par-dessus) : pas un nouveau pli.
            self.changed=False; return
        seen={c for t in (self.cur["tricks"] if self.cur and trick!=self.last else []) for c in t.values()}
        valid=len(set(trick.values()))==4 and not seen & set(trick.values())
        if valid and LOW_MARGIN<=low<MIN_MARGIN:
            same=self.pending[1]+1 if self.pending[0]==trick else 1
            self.pending=(trick,same)
            if same>=SAME_READS: low=MIN_MARGIN  # lue pareil plusieurs fois : acceptée
        else:
            self.pending=(None,0)
        if low<MIN_MARGIN or not valid:
            # Lecture incertaine : on réessaie aux images suivantes tant que le cadre reste immobile
            # (une image d'écran en direct est souvent floue juste après un changement, puis nette).
            self.doubt+=1
            if self.doubt==6: self.log("cadre « Dernier pli » immobile mais illisible (masqué ? flou ?)")
            return
        self.changed=False; self.doubt=0; self.pending=(None,0)
        if trick==self.last: return
        if self.cur is None:
            self.cur={"tricks":[],"gold":collections.Counter(),"bid":self.bid,"sure":1.0}
            self.deals.append(self.cur); self.bid=self._new_bid()
            self.log(f"donne {len(self.deals)}")
        self.cur["tricks"].append(trick); self.last=trick
        self.log(f"  pli {len(self.cur['tricks'])} : "+", ".join(f"{k} {trick[k]}" for k in PLACES))
        self.cur["sure"]=min(self.cur["sure"],low)
        for k,c in trick.items():
            self.cur["gold"][c[-1]]+=1 if gold[k] else 0
            self.cur["gold"].setdefault(c[-1],0)
