"""
exp_dialogo_n2n.py — igual que exp_dialogo.py PERO SIN ENTRENAR NADA (nodo-a-nodo directo).
En vez del encoder aprendido, usa el matching set-to-set crudo de eval_unificado.py (learned=False):
  cada nodo-query -> mejor similitud con algun nodo de cada libro -> MEDIA -> ranking.
Objetivo: comprobar que, incluso sin encoder (sin atencion aprendida sobre nodos-nombre),
las palabras de DIALOGO NO identifican el libro -> confirma CONTENIDO, no trazo.
Lee las paginas del dataset compartido /data/123-1/datasets/AnyScript/binarized.
Uso: CUDA_VISIBLE_DEVICES=6 python3 exp_dialogo_n2n.py     (NSHARD/SHARD/VOL_* como exp_dialogo)
"""
import sys, pickle, glob, os, random
sys.path.insert(0,'/home/msiles/project/ODAOCR')
import numpy as np
import torch
import torchvision.transforms as TT
from PIL import Image
from collections import Counter, defaultdict
from sklearn.preprocessing import normalize
from constructors import prepare_model
from kraken import blla
from kraken.lib import vgsl

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
IMG_DIR='/data/123-1/datasets/AnyScript/binarized'
SEG_MODEL='/data/113-1/users/msiles/envs/vllm/lib/python3.11/site-packages/kraken/blla.mlmodel'
CKPT=f'{_ROOT}/models/hw_expert_from_funsd.pt'
DEV='cuda:0'; MAXP=6
MAXW=int(os.environ.get('MAXW','15'))
SHARD=int(os.environ.get('SHARD','0')); NSHARD=int(os.environ.get('NSHARD','1'))
VOL_DESDE=int(os.environ.get('VOL_DESDE','0')); VOL_HASTA=int(os.environ.get('VOL_HASTA','0'))
MIN_W=45; MIN_TINTA=120; MIN_H=18; GAP=10
def pn(p): return int(p.split('_')[-1].split('.')[0])

# ---------- ViTSTR (re-extraer palabras) : IDENTICO a exp_dialogo ----------
print('Cargando ViTSTR...',flush=True)
vit=prepare_model(5344,device=DEV,load_checkpoint=True,checkpoint_name=CKPT); vit.eval()
_to=TT.Compose([TT.PILToTensor(), lambda x:(x-x.min())/max(float(x.max()-x.min()),0.01)])
_hk={}; vit.encoder.register_forward_hook(lambda m,i,o:_hk.__setitem__('f',o['features'].detach().cpu()))
@torch.no_grad()
def extract(pil):
    im=pil.convert('L'); r=min(200/im.width,50/im.height)
    w=max(1,int(im.width*r)); h=max(1,int(im.height*r)); im=im.resize((w,h),Image.LANCZOS)
    cv=Image.new('L',(200,50),255); cv.paste(im,(0,0)); cv=cv.resize((224,224)).convert('RGB')
    vit({'full_images':_to(cv)[None].to(DEV)}); return _hk['f'].squeeze(1).flatten().numpy().astype(np.float32)

# ---------- kraken -> palabras : IDENTICO a exp_dialogo ----------
print('Cargando kraken...',flush=True)
segm=vgsl.TorchVGSLModel.load_model(SEG_MODEL)
def palabras_de_pagina(img):
    try: seg=blla.segment(img,model=segm,device=DEV)
    except Exception: return []
    out=[]
    for l in seg.lines:
        try: pts=np.array(l.boundary); x0,y0=pts.min(0); x1,y1=pts.max(0)
        except Exception: continue
        x0,y0,x1,y1=int(x0),int(y0),int(x1),int(y1)
        if x1-x0<MIN_W or y1-y0<MIN_H: continue
        crop=img.crop((x0,y0,x1,y1)); a=np.asarray(crop); cols=(a<128).sum(0)>0
        ini=None; bl=0; seg_=[]
        for x,c in enumerate(cols):
            if c:
                if ini is None: ini=x
                bl=0
            else:
                if ini is not None:
                    bl+=1
                    if bl>=GAP:
                        if x-bl-ini>=MIN_W: seg_.append((ini,x-bl))
                        ini=None
        if ini is not None and len(cols)-ini>=MIN_W: seg_.append((ini,len(cols)))
        for a0,a1 in seg_:
            w=crop.crop((a0,0,a1,crop.height))
            if int((np.asarray(w)<128).sum())>=MIN_TINTA: out.append(w)
    return out

# ---------- datos (NO se entrena nada) ----------
def load(path):
    gs=pickle.load(open(path,'rb')); out=[]
    for g in gs:
        nod=np.asarray(g['nodos'],np.float32); nod=normalize(nod) if len(nod) else nod
        out.append(dict(vol=g['vol'],nod=nod.astype(np.float32)))
    return out
print('Cargando grafos...',flush=True)
train=load(f'{G}/train_graphs.pkl')
lib_vol=np.array([g['vol'] for g in train]); n_lib=len(train); libs_por_vol=Counter(lib_vol)
def p10n(t10,v):
    R=libs_por_vol.get(v,0); return int((t10==v).sum())/min(10,R) if R>0 else 0.0

# ---------- galeria train (todos los nodos) + match nodo-a-nodo SIN entrenar ----------
gal=[]; gid=[]
for li,g in enumerate(train):
    for nd in g['nod']: gal.append(nd); gid.append(li)
GN=torch.tensor(np.stack(gal),device=DEV); libid=torch.tensor(gid,device=DEV)
print(f'  galeria: {GN.shape[0]} nodos de {n_lib} libros (SIN encoder, SIN entrenar)',flush=True)

@torch.no_grad()
def match(nod):
    Qn=torch.as_tensor(nod,device=DEV); sims=Qn@GN.T                       # cada nodo-query vs cada nodo galeria
    best=torch.full((Qn.shape[0],n_lib),-1.0,device=DEV)
    best.scatter_reduce_(1,libid.unsqueeze(0).expand(Qn.shape[0],-1),sims,'amax')  # mejor nodo por libro
    sn=best.mean(0)                                                        # MEDIA simple (baseline, sin agregador)
    return lib_vol[torch.argsort(sn,descending=True)[:10].cpu().numpy()]

# ---------- paginas de test por volumen (idéntico a exp_dialogo) ----------
print('Seleccionando volumenes y mapeando sus paginas de test...',flush=True)
by_book=set(lib_vol.tolist())
cand=[os.path.basename(d.rstrip('/')) for d in sorted(glob.glob(f'{B}/0*/'))]
cand=[v for v in cand if v in by_book]
if VOL_HASTA>0: cand=cand[VOL_DESDE:VOL_HASTA]
elif VOL_DESDE>0: cand=cand[VOL_DESDE:]
cand=[v for i,v in enumerate(cand) if i%NSHARD==SHARD]
test_pages={}
for v in cand:
    fp=f'{B}/{v}/feats_encoder.pkl'
    if not os.path.exists(fp): continue
    try: pages=pickle.load(open(fp,'rb'))['pages']
    except Exception: continue
    uniq=sorted(set(pages),key=pn)
    if len(uniq)<12: continue
    test_pages[v]=set(pn(p) for p in uniq[5::10])
print(f'  volumenes a procesar (shard {SHARD}/{NSHARD}): {len(test_pages)}',flush=True)

# ---------- eval leyendo del dataset compartido ----------
rng=random.Random(1234)
pt1=pp10=ptot=0; gt1=gp10=gtot=0; nvol=0
def eval_volumen(v, paginas_feats, grp):
    global pt1,pp10,ptot,gt1,gp10,gtot
    for pgnum,fl in paginas_feats.items():
        if len(fl)<2: continue
        nod=normalize(np.asarray(fl,np.float32)).astype(np.float32)
        t10=match(nod); ptot+=1; pt1+=int(t10[0]==v); pp10+=p10n(t10,v)
    if len(grp)>=2:
        nod=normalize(np.asarray(grp,np.float32)).astype(np.float32)
        t10=match(nod); gtot+=1; gt1+=int(t10[0]==v); gp10+=p10n(t10,v)

print(f'Procesando carpetas ({IMG_DIR})...',flush=True)
for vol in sorted(test_pages):
    vdir=f'{IMG_DIR}/{vol}'
    if not os.path.isdir(vdir): continue
    pag_feats=defaultdict(list); grp_feats=[]
    for fn in sorted(glob.glob(f'{vdir}/{vol}_*.png')):
        try: num=int(os.path.basename(fn).split('_')[-1].split('.')[0])
        except Exception: continue
        if num not in test_pages[vol]: continue
        try: img=Image.open(fn).convert('L')
        except Exception: continue
        words=palabras_de_pagina(img)
        if len(words)>MAXW: words=rng.sample(words,MAXW)
        for w in words:
            f=extract(w); pag_feats[num].append(f); grp_feats.append(f)
    eval_volumen(vol, pag_feats, grp_feats); nvol+=1
    if nvol%50==0: print(f'  {nvol} vols | pag {ptot} grupo {gtot}',flush=True)

print(f'\n===== TRAZO vs NOMBRES — DIALOGO, NODO-A-NODO (SIN entrenar) =====',flush=True)
print(f'GRUPO   | Queries {gtot:5d} | Top-1 {gt1/max(gtot,1):.1%} | P@10n {gp10/max(gtot,1):.1%}',flush=True)
print(f'PAGINA  | Queries {ptot:5d} | Top-1 {pt1/max(ptot,1):.1%} | P@10n {pp10/max(ptot,1):.1%}',flush=True)
print('FIN',flush=True)