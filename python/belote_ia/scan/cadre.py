"""Cartes du cadre « Dernier pli » de belote.com (image ramenée à 2340x1080).

Le cadre en haut à gauche montre le dernier pli : la carte de chaque joueur à sa place (moi en
bas, mon partenaire en haut, l'adversaire qui joue après moi à gauche, celui qui joue avant moi à
droite). Le rang (en haut de la carte) et la couleur (le symbole en bas) sont reconnus
séparément, en comparant leurs formes à celles d'exemples connus (« modèles ») : chaque rang a
ainsi 4 fois plus d'exemples que chaque carte. Les atouts y sont dorés.
"""

import cv2
import numpy as np

BOX=(110,0)
SLOTS={"apres":(48,80),"partenaire":(122,26),"moi":(122,125),"avant":(196,79)}
W,H=52,78
def _masks(card):
    """Encre « douce » (entre 0 et 1) plutôt que tout ou rien : une image d'écran en direct ou une
    vidéo compressée a des bords flous, qu'un seuil net déforme (le ♣ y devenait proche du ♠)."""
    c=card.astype(np.float32); b,g,r=c[...,0],c[...,1],c[...,2]
    red=np.clip((r-np.maximum(g,b)-40)/80,0,1)
    dark=np.clip((170-c.max(axis=2))/110,0,1)*(1-red)
    ink=np.clip(red+dark,0,1)
    return cv2.GaussianBlur(ink,(0,0),1.0), cv2.GaussianBlur(red,(0,0),1.0)
def _vec(m,size):
    f=cv2.resize(m,size,interpolation=cv2.INTER_AREA).ravel(); f=f-f.mean(); n=np.linalg.norm(f); return f/n if n else f
def features(card):
    ink,red=_masks(card)
    rank=_vec(ink[4:36,8:44],(18,16))
    suit=_vec(ink[36:74,8:44],(18,19))
    isred=float(red.sum()/(ink.sum()+1e-6))
    return rank,suit,isred
def slot_crops(frame):
    x0,y0=BOX
    return {k:frame[y0+y:y0+y+H, x0+x:x0+x+W] for k,(x,y) in SLOTS.items()}
#: Décalages essayés autour de la place prévue de chaque carte (en pixels de l'image 2340x1080).
SHIFTS=[(dx,dy) for dx in range(-4,5,2) for dy in range(-4,5,2)]
def aligned_crops(frame, model):
    """Comme `slot_crops`, mais chaque carte est recadrée au mieux (à quelques pixels près) : si le
    jeu a été cadré un peu trop grand ou trop petit (partie en direct du 16/12 : 2 % d'écart), les
    cartes de droite sont décalées de 4 pixels, et le rang, lu sur sa forme exacte, n'est plus
    reconnu (R♦ lu 9♦). On garde le décalage où rang et couleur ressemblent le plus à un exemple."""
    if "_mats" not in model:  # tous les exemples empilés : une seule multiplication par essai
        model["_mats"]=(np.stack([t for _,t in model["rank"]]),np.stack([t for _,t in model["suit"]]))
    R,S=model["_mats"]
    x0,y0=BOX; out={}
    for k,(x,y) in SLOTS.items():
        best=None
        for dx,dy in SHIFTS:
            X,Y=x0+x+dx,y0+y+dy
            if X<0 or Y<0: continue
            crop=frame[Y:Y+H, X:X+W]
            rank,suit,_=features(crop)
            sc=float((R@rank).max()+(S@suit).max())
            if best is None or sc>best[0]: best=(sc,crop)
        out[k]=best[1]
    return out
RANKS=["7","8","9","10","V","D","R","A"]; SUITS="♠♥♦♣"
def _nearest(f,T):
    best={}
    for c,t in T:
        best[c]=max(best.get(c,-1),float(f@t))
    r=sorted(best.items(),key=lambda x:-x[1]); return r[0][0], r[0][1]-(r[1][1] if len(r)>1 else 0)
def classify(card, model):
    rank,suit,isred=features(card)
    r,gr=_nearest(rank,model["rank"])
    cand=[(c,t) for c,t in model["suit"] if (c in "♥♦")==(isred>0.4)]
    s,gs=_nearest(suit,cand or model["suit"])
    return r+s, min(gr,gs)
def build(samples):
    """samples : liste (image de carte, nom de carte comme « 10♥ »)."""
    m={"rank":[],"suit":[]}
    for img,name in samples:
        rank,suit,_=features(img); m["rank"].append((name[:-1],rank)); m["suit"].append((name[-1],suit))
    return m


def is_gold(card):
    """Carte dorée dans le cadre « Dernier pli » : un atout (ou la carte gagnante)."""
    hsv=cv2.cvtColor(card,cv2.COLOR_BGR2HSV); h,s,v=cv2.split(hsv)
    return float(((h>=12)&(h<=35)&(s>70)&(v>120)).mean())>0.25
