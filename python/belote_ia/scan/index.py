"""Les « index » des grandes cartes (rang et petit symbole en haut à gauche de chaque carte) :
ma main en éventail en bas de l'écran, et la carte retournée au centre pendant les enchères.
Image ramenée à 2340x1080.
"""

import cv2
import numpy as np


def ink(im):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); h,s,v=cv2.split(hsv)
    red=(((h<10)|(h>165))&(s>110)&(v>110))
    black=(v<90)
    return (red|black).astype(np.uint8), red

def find_indices(im, y0, y1, x0=0, x1=None):
    """Repère les index (rang au-dessus du symbole) dans la bande [y0,y1) ; renvoie des
    rectangles (x, y, w, h) du rang et du symbole, de gauche à droite."""
    x1=x1 or im.shape[1]
    band=im[y0:y1, x0:x1]
    m,_=ink(band)
    _n,_lab,st,_=cv2.connectedComponentsWithStats(m)
    comps=[(int(x)+x0,int(y)+y0,int(w),int(h)) for (x,y,w,h,a) in st[1:] if a>60]
    ranks=[c for c in comps if 38<=c[3]<=56 and 8<=c[2]<=45]
    # « 10 » : deux morceaux côte à côte à la même hauteur (le « 1 » étroit à gauche)
    ranks.sort(); used=set(); merged=[]
    for i,a in enumerate(ranks):
        if i in used: continue
        if a[2]<26:
            for j,b in enumerate(ranks):
                if j!=i and j not in used and abs(b[1]-a[1])<10 and -2<=b[0]-(a[0]+a[2])<14:
                    used.add(j)
                    y=min(a[1],b[1]); a=(a[0],y,b[0]+b[2]-a[0],max(a[1]+a[3],b[1]+b[3])-y)
                    break
        used.add(i); merged.append(a)
    out=[]
    for r in merged:
        rb=r[1]+r[3]; rc=r[0]+r[2]/2
        below=[c for c in comps if 2<=c[1]-rb<=28 and abs(c[0]+c[2]/2-rc)<22 and 22<=c[2]<=48 and 22<=c[3]<=52]
        if below:
            s=min(below,key=lambda c:c[1]); out.append((r,s))
    # un index par carte : on écarte les doublons trop proches
    # un index par carte (au moins ~100 px entre deux cartes) : entre deux candidats trop
    # proches, on garde le plus haut (l'index est tout en haut de la carte ; un dessin du
    # personnage, plus bas, peut ressembler à un index)
    out.sort(); res=[]
    for r,s in out:
        if res and r[0]-res[-1][0][0]<100:
            if r[1]<res[-1][0][1]: res[-1]=(r,s)
            continue
        res.append((r,s))
    return res

def _vec(m,size):
    f=cv2.resize(m.astype(np.float32),size,interpolation=cv2.INTER_AREA).ravel(); f=f-f.mean(); n=np.linalg.norm(f); return f/n if n else f

def features(im, r, s):
    m,red=ink(im)
    x,y,w,h=r; rank=_vec(m[y:y+h, x:x+w],(20,28))
    x2,y2,w2,h2=s; suit=_vec(m[y2:y2+h2, x2:x2+w2],(24,24))
    isred=float(red[y2:y2+h2, x2:x2+w2].mean()/(m[y2:y2+h2, x2:x2+w2].mean()+1e-6))
    return rank, suit, isred

def build(samples):
    """samples : liste (image, rect rang, rect symbole, nom de carte)."""
    mod={"rank":[],"suit":[]}
    for im,r,s,name in samples:
        a,b,_=features(im,r,s); mod["rank"].append((name[:-1],a)); mod["suit"].append((name[-1],b))
    return mod

def scores(im, r, s, mod):
    """Note de chaque carte possible (rang × couleur)."""
    a,b,isred=features(im,r,s)
    rk={}; su={}
    for n,t in mod["rank"]: rk[n]=max(rk.get(n,-1),float(a@t))
    for n,t in mod["suit"]:
        if (n in "♥♦")==(isred>0.5): su[n]=max(su.get(n,-1),float(b@t))
    return {r_+s_: rk[r_]+su[s_] for r_ in rk for s_ in su}


def find_center_index(im):
    """Index de la grande carte posée seule au centre (la carte retournée pendant les enchères)."""
    x0,y0=1060,280
    band=im[y0:y0+130, x0:x0+140]
    m,_=ink(band)
    _n,_lab,st,_=cv2.connectedComponentsWithStats(m)
    comps=[(int(x)+x0,int(y)+y0,int(w),int(h)) for (x,y,w,h,a) in st[1:] if a>40]
    ranks=sorted(c for c in comps if 26<=c[3]<=42 and 8<=c[2]<=40 and c[1]<y0+60)
    if not ranks: return None
    r=ranks[0]
    for c in ranks[1:]:
        if abs(c[1]-r[1])<6 and 0<=c[0]-(r[0]+r[2])<10:
            r=(r[0],min(r[1],c[1]),c[0]+c[2]-r[0],max(r[1]+r[3],c[1]+c[3])-min(r[1],c[1]))
    rb=r[1]+r[3]; rc=r[0]+r[2]/2
    below=[c for c in comps if 2<=c[1]-rb<=20 and abs(c[0]+c[2]/2-rc)<18 and 16<=c[2]<=36 and 15<=c[3]<=36]
    if not below: return None
    return r, min(below,key=lambda c:c[1])
