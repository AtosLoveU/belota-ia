"""Lecture d'une partie belote.com image par image : les plis (cadre « Dernier pli ») et le début
de chaque donne (qui commence, la carte retournée, mes 5 premières cartes).

On donne au lecteur les images dans l'ordre, environ 3 par seconde (vidéo ou captures d'écran),
déjà ramenées à 2340x1080. Il repère un nouveau pli quand le cadre « Dernier pli » change puis
reste immobile, et une nouvelle donne quand ce cadre se vide. Pendant les enchères (ma main a 5
cartes), il compte ses lectures (« votes ») : le badge « 1er », la carte retournée, ma main.
Après la prise (ma main a 8 cartes), il lit mes 8 cartes ; pendant toute la donne, la pastille
d'atout sous le nom du preneur. Ces deux lectures servent quand belote.com arrête la donne avant
le 8e pli (résultat joué d'avance : « Vous êtes dedans », « Contrat rempli ! ») : des cartes ne
sont alors jamais jouées.
"""

import collections

import cv2
import numpy as np

from .cadre import BOX, aligned_crops, is_gold
from .cadre import classify as classify_box
from .index import find_center_index, find_indices
from .index import scores as corner_scores

BADGES={"partenaire":(1377,19),"avant":(2253,336),"moi":(220,815),"apres":(116,336)}
#: Centre de la pastille d'atout (sous le nom de chaque joueur), dans l'image 2340x1080.
CHIPS={"partenaire":(1240,144),"moi":(294,1031),"apres":(242,610),"avant":(2180,610)}
#: Ressemblance minimale avec une image connue de la pastille, et écart minimal avec la meilleure
#: autre couleur (une carte posée là, avec son symbole, ressemble moins : pas de bord turquoise).
CHIP_MIN, CHIP_MARGIN = 0.8, 0.02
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

#: Recalage de l'image sur la table de référence (voir `table_warp`).
ALIGN_SCALE=0.25      # l'image est comparée au quart de sa taille
ALIGN_EVERY=9         # une estimation toutes les 9 images (3 secondes)
ALIGN_MIN=0.9         # ressemblance minimale pour croire l'estimation (sinon : autre écran, menu…)

def table_warp(fr, model, init=None):
    """Petit décalage et zoom de l'image par rapport à la table de référence, ou None si la table
    n'est pas reconnue. Si le jeu a été un peu mal cadré (fenêtre retrouvée à quelques pixels
    près), tout est décalé : les cartes du dernier pli ne sont plus là où on les lit. On compare
    les parties fixes de la table (cadre central, bande noire, boutons) à celles de la référence
    (méthode « ECC » d'OpenCV : elle cherche la transformation qui fait le mieux coïncider les deux
    images). Renvoie une matrice 2x3 (pixels de l'image 2340x1080)."""
    ref,mask=model["align"]
    small=cv2.resize(fr,(ref.shape[1],ref.shape[0]),interpolation=cv2.INTER_AREA)
    g=cv2.GaussianBlur(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY),(0,0),1).astype(np.float32)
    w=np.eye(2,3,dtype=np.float32) if init is None else init.copy()
    if init is not None: w[:,2]*=ALIGN_SCALE
    r=cv2.GaussianBlur(ref,(0,0),1).astype(np.float32)
    try:
        cc,w=cv2.findTransformECC(r,g,w,cv2.MOTION_AFFINE,
                                  (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,100,1e-5),mask,5)
    except cv2.error:
        return None
    # Un recadrage plausible : zoom proche de 1, pas de rotation, décalage modéré.
    if (cc<ALIGN_MIN or abs(w[0,0]-1)>0.08 or abs(w[1,1]-1)>0.08 or abs(w[0,1])>0.01 or abs(w[1,0])>0.01
            or abs(w[0,2])>40 or abs(w[1,2])>40):
        return None
    w[:,2]/=ALIGN_SCALE
    return w

#: Zone du centre de la table où belote.com écrit le résultat des annonces, après le 1er pli.
MSG_ZONE=(820,200,1630,690)
MSG_MIN=0.6

def _glyphs(line):
    """Les signes d'une ligne de texte (colonnes d'encre séparées par du vide) : [(x0, x1)]."""
    cols=(line>0).sum(0)>0; out=[]; x=0
    while x<len(cols):
        if cols[x]:
            s=x
            while x<len(cols) and cols[x]: x+=1
            if x-s>=8: out.append((s,x))
        else: x+=1
    return out

def _glyph(g):
    ys=np.where(g.sum(1)>0)[0]
    return cv2.resize(g[ys.min():ys.max()+1],(24,40),interpolation=cv2.INTER_AREA)

def read_message(fr, model):
    """Le message des annonces écrit au centre après le 1er pli : ("vous", N), ("ils", N),
    ("egalite", None), ou None s'il n'y en a pas. N est None s'il n'a pas pu être lu (seuls les
    chiffres 0, 2 et 5 sont connus : 20 et 50 sont les annonces les plus courantes)."""
    x0,y0,x1,y1=MSG_ZONE
    hsv=cv2.cvtColor(fr[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
    ink=(hsv[...,2]<120).astype(np.uint8)*255  # le texte est gris foncé sur le tapis clair
    best=None
    for kind in ("egalite","ils","vous"):
        t=model["msg"][kind]
        _,sc,_,loc=cv2.minMaxLoc(cv2.matchTemplate(ink,t,cv2.TM_CCOEFF_NORMED))
        if best is None or sc>best[1]: best=(kind,sc,loc,t.shape)
    kind,sc,(x,y),(h,w)=best
    if sc<MSG_MIN: return None
    if kind=="egalite": return ("egalite",None)
    # Le nombre, sur la ligne suivante : « 50 pts » ; les 3 derniers signes sont « pts ».
    line=ink[y+h+15:y+2*h+30, max(0,x-20):x+w+20]
    gs=_glyphs(line)
    if len(gs)<4: return (kind,None)
    digits=""
    for a,b in gs[:-3]:
        g=_glyph(line[:,a:b])
        sc={d[-1]:float(cv2.matchTemplate(g,t,cv2.TM_CCOEFF_NORMED)[0,0])
            for d,t in model["msg"].items() if d.startswith("chiffre")}
        d=max(sc,key=sc.get)
        if sc[d]<0.8: return (kind,None)
        digits+=d
    return (kind,int(digits))

def read_chip(fr, model):
    """(place du preneur, atout) d'après la pastille d'atout, ou None si on ne la voit pas (ou à
    plusieurs places : image de transition)."""
    found=[]
    for p,(x,y) in CHIPS.items():
        win=fr[max(0,y-45):y+45, x-70:x+70]
        if win.shape[0]<model["chip"][0][1].shape[0]: continue
        best={}
        for suit,img in model["chip"]:
            sc=cv2.minMaxLoc(cv2.matchTemplate(win,img,cv2.TM_CCOEFF_NORMED))[1]
            best[suit]=max(best.get(suit,-1.0),sc)
        top=sorted(best.values())
        s=max(best,key=best.get)
        if top[-1]>=CHIP_MIN and top[-1]-top[-2]>=CHIP_MARGIN: found.append((p,s))
    return found[0] if len(found)==1 else None

class Reader:
    """On lui donne les images une par une (2340x1080), dans l'ordre, environ 3 par seconde."""
    def __init__(self, model, log=None):
        self.m=model; self.prev=None; self.changed=True; self.quiet=0; self.n=0
        self.deals=[]; self.cur=None; self.last=None; self.bid=self._new_bid()
        self.log=log or (lambda msg: None)  # messages au fil de la lecture (mode direct)
        self.doubt=0  # images où le cadre était immobile mais illisible (pour les messages)
        self.empty_run=0  # images de suite où le cadre est vide
        self.pending=(None,0)  # lecture moins nette, et combien de fois de suite elle a été faite
        self.chips=collections.Counter()  # (preneur, atout) lus sur la pastille, depuis la fin de la donne précédente
        self.msgs=collections.Counter()   # messages d'annonces lus (même avant le 1er pli lu : ils s'affichent en même temps)
        self.warp=None  # recalage de l'image sur la table de référence (None : pas de recalage)
        self.warps=[]  # les dernières estimations (on garde leur médiane : moins de tremblement)
        self.said_warp=None
    def _new_bid(self):
        # Chaque lecture pendant les enchères est gardée (avec les notes de chaque carte, pas
        # seulement la meilleure) : à la fin de la donne, on connaît mes 8 cartes, ce qui permet de
        # choisir parmi elles seulement. « reads » : une entrée par image lue. « full » : mes 8
        # cartes après la prise (une liste de notes par index lu, une entrée par image).
        return {"reads":[],"full":[]}
    def _bidding(self, fr):
        """Pendant les enchères (ma main a 5 cartes) : qui commence, carte retournée, ma main."""
        idx=find_indices(fr,740,960)
        if len(idx)>=6:
            # Ma main a ses 8 cartes : les enchères sont finies. On ne lit plus que ma main jusqu'au
            # premier pli (sinon, les cartes jouées au centre passeraient pour la carte retournée).
            # 7 cartes (j'ai joué au 1er pli) : les 7 lues sont toujours à moi.
            self.bid["closed"]=True
            self.bid["full"].append([corner_scores(fr,r,s,self.m["corner"]) for r,s in idx])
            return
        if self.bid.get("closed"): return
        if len(idx) not in (4,5): return  # (4 : une de mes cartes mal découpée, les autres comptent)
        hand=[corner_scores(fr,r,s,self.m["corner"]) for r,s in idx]
        read={"top":{max(sc,key=sc.get) for sc in hand},"hand":hand,"premier":None,"turned":None}
        g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY)
        r=cv2.matchTemplate(g,self.m["badge"],cv2.TM_CCOEFF_NORMED); _,mx,_,loc=cv2.minMaxLoc(r)
        if mx>0.6:
            who=min(BADGES,key=lambda k:(BADGES[k][0]-loc[0])**2+(BADGES[k][1]-loc[1])**2)
            if (BADGES[who][0]-loc[0])**2+(BADGES[who][1]-loc[1])**2<80**2: read["premier"]=who
        ci=find_center_index(fr)
        if ci:
            read["turned"]=corner_scores(fr,*ci,self.m["corner"])
        self.bid["reads"].append(read)
    def _last_hand(self):
        """Les lectures des enchères de la donne qui commence : en partant de la dernière image, on
        remonte tant que c'est la même main (au moins 3 cartes en commun ; une image isolée
        différente est tolérée). Les images d'avant appartiennent à des donnes redistribuées (tout
        le monde a passé, aucun pli joué), qu'il ne faut pas mélanger à celle-ci."""
        reads=self.bid["reads"]
        if not reads: return {"premier":collections.Counter(),"turned":[],"hand":[],"frames":0,"full":self.bid["full"]}
        # La main de référence : la dernière lecture confirmée par une des deux précédentes (une
        # lecture isolée, par exemple sur la main de 8 cartes après la prise, ne compte pas).
        last=len(reads)-1
        for i in range(len(reads)-1,0,-1):
            if any(len(reads[i]["top"]&reads[j]["top"])>=4 for j in range(max(0,i-2),i)):
                last=i; break
        ref=reads[last]["top"]; keep=[]; miss=0
        for rd in reversed(reads[:last+1]):
            if len(rd["top"]&ref)>=3:
                keep.append(rd); miss=0
            else:
                miss+=1
                if miss>=2: break
        if len(keep)<len(reads):
            self.log(f"enchères : {len(reads)-len(keep)} image(s) d'une donne précédente écartée(s) (redistribuée ?)")
        keep.reverse()
        return {"premier":collections.Counter(rd["premier"] for rd in keep if rd["premier"]),
                "turned":[rd["turned"] for rd in keep if rd["turned"]],
                "hand":[rd["hand"] for rd in keep],"frames":len(keep),"full":self.bid["full"]}
    def _align(self, fr):
        """L'image recalée sur la table de référence (si elle est décalée d'au moins un demi-pixel).
        Elle ne sert qu'au cadre « Dernier pli », lu à une place fixe ; ma main, la carte retournée,
        le badge et la pastille sont cherchés dans l'image, qui reste telle quelle (le recalage la
        rendrait un peu plus floue)."""
        if "align" not in self.m: return fr
        if self.n%ALIGN_EVERY==1 or self.warp is None and self.n%3==1:
            w=table_warp(fr,self.m,self.warp)
            if w is not None:
                self.warps=[*self.warps,w][-7:]
                w=np.median(np.stack(self.warps),axis=0).astype(np.float32)
                self.warp=w
                key=(round(float(w[0,2])),round(float(w[1,2])),round(float(w[0,0])*100),round(float(w[1,1])*100))
                last=self.said_warp or (0,0,100,100)
                if max(abs(key[0]-last[0]),abs(key[1]-last[1]))>=5 or max(abs(key[2]-last[2]),abs(key[3]-last[3]))>=1:
                    self.log(f"image recalée : décalage {key[0]:+d}, {key[1]:+d} pixels, taille {key[2]} % x {key[3]} %")
                    self.said_warp=key
        w=self.warp
        if w is None or (abs(w[0,2])<0.5 and abs(w[1,2])<0.5 and abs(w[0,0]-1)<5e-4 and abs(w[1,1]-1)<5e-4):
            return fr
        return cv2.warpAffine(fr,w,(fr.shape[1],fr.shape[0]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    def feed(self, fr):
        self.n+=1
        raw,fr=fr,self._align(fr)
        box=fr[BOX[1]:BOX[1]+240, BOX[0]:BOX[0]+300]
        g=cv2.cvtColor(cv2.resize(box,(150,120)),cv2.COLOR_BGR2GRAY).astype(np.int16)
        d=np.abs(g-self.prev).mean() if self.prev is not None else 99
        self.prev=g
        empty=is_empty(box)
        self.empty_run=self.empty_run+1 if empty else 0
        if self.cur is None:
            self._bidding(raw)  # à chaque image : quand je prends tout de suite, les enchères sont courtes
        if "chip" in self.m:
            ch=read_chip(raw,self.m)
            if ch: self.chips[ch]+=1
        if "msg" in self.m and (self.cur is None or len(self.cur["tricks"])<=2):
            ms=read_message(raw,self.m)
            if ms: self.msgs[ms]+=1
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
                self.chips=collections.Counter(); self.msgs=collections.Counter()
            self.cur=None; self.last=None; return
        trick={}; low=1.0; gold={}; dim=255
        for k,crop in aligned_crops(fr,self.m["box"]).items():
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
            # La pastille : lue depuis la fin de la donne précédente, et jusqu'à la fin de celle-ci.
            self.cur={"tricks":[],"gold":collections.Counter(),"bid":self._last_hand(),"sure":1.0,
                      "chip":self.chips,"msg":self.msgs}
            self.deals.append(self.cur); self.bid=self._new_bid()
            self.log(f"donne {len(self.deals)}")
        self.cur["tricks"].append(trick); self.last=trick
        # Cartes dans ma main à ce moment (8 moins le nombre de plis joués, ou une de moins si j'ai
        # déjà joué au pli suivant) : sert à placer un pli que le cadre n'a pas montré.
        self.cur.setdefault("hands",[]).append(len(find_indices(raw,740,960)))
        self.log(f"  pli {len(self.cur['tricks'])} : "+", ".join(f"{k} {trick[k]}" for k in PLACES))
        self.cur["sure"]=min(self.cur["sure"],low)
        for k,c in trick.items():
            self.cur["gold"][c[-1]]+=1 if gold[k] else 0
            self.cur["gold"].setdefault(c[-1],0)
