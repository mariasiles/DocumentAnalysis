"""
demo_matriz_atencion.py — Figuras (calidad paper) de la MATRIZ DE ATENCION en estrella (diagonal).
Entrena el encoder KEEPER (igual que train_encoder_ap, seed 0), saca los PESOS de atencion por
nodo para los volumenes de VOLS y construye la matriz DIAGONAL N×N: peso en la diagonal
(importancia del nodo), ceros fuera (sin interaccion nodo-nodo). Cachea los pesos.
Salidas: attn_matrix_{vol}.pdf/.png (individual) y attn_matrix_all*.png (combinada).
Uso: CUDA_VISIBLE_DEVICES=2 python3 demo_matriz_atencion.py
"""
import pickle, glob, os, random
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
DEV='cuda:0'; TAU=0.01; N_BOOKS=12; EPOCHS=15; LR=1e-3; DIM=512; MAXP=6; SEED=0; TAG='tridis_a0.50_t0.30'
VOLS=['0000051088','0000064418','0000098549','0000100623','0000100698']
CACHE='demo_pesos_cache.pkl'
OUT_ALL='attn_matrix_all.png'
def norm1(v): return v/(np.linalg.norm(v)+1e-6)

# ============ 1) obtener pesos (con cache para no reentrenar al iterar el diseno) ============
if os.path.exists(CACHE):
    print('Cargando pesos de cache...',flush=True)
    data=pickle.load(open(CACHE,'rb'))
else:
    import torch, torch.nn as nn
    from collections import defaultdict
    from sklearn.preprocessing import normalize
    def load(path):
        gs=pickle.load(open(path,'rb')); out=[]
        for g in gs:
            nod=np.asarray(g['nodos'],np.float32); nod=normalize(nod) if len(nod) else nod
            out.append(dict(vol=g['vol'],nod=nod.astype(np.float32)))
        return out
    print('Cargando grafos...',flush=True)
    train=load(f'{G}/train_graphs.pkl'); DIN=train[0]['nod'].shape[1]
    by_book=defaultdict(list)
    for g in train:
        if len(g['nod'])>=1: by_book[g['vol']].append(g)
    for v,lst in pickle.load(open(f'{G}/_cache_pagegraphs_MAXP{MAXP}.pkl','rb')).items():
        if v in by_book:
            for nod in lst: by_book[v].append(dict(vol=v,nod=nod))
    books=[b for b,l in by_book.items() if len(l)>=2]
    random.seed(SEED); random.shuffle(books)
    def T_nod(g): return torch.as_tensor(g['nod'],device=DEV)
    bkeys=[b for b in books if len(by_book[b])>=2]; bv=[]
    for b in bkeys: bv.append(norm1(np.concatenate([g['nod'] for g in by_book[b]],0).mean(0)))
    BV=torch.tensor(np.stack(bv).astype(np.float32),device=DEV)
    def hard_batch(a):
        idx=torch.topk(BV@BV[a],min(N_BOOKS,len(bkeys))).indices.cpu().numpy(); return [bkeys[i] for i in idx]
    class GraphEnc(nn.Module):
        def __init__(s,din,d):
            super().__init__(); s.proj=nn.Linear(din,d); s.att=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
        def forward(s,X):
            h=s.proj(X); a=torch.softmax(s.att(h),0); v=(a*h).sum(0); return v/(v.norm()+1e-6)
        def pesos(s,X):
            h=s.proj(X); a=torch.softmax(s.att(h),0); return a.squeeze(-1)
    def smooth_ap_loss(V,bid):
        M=V.shape[0]; S=V@V.T; same=(bid.view(-1,1)==bid.view(1,-1)); eye=torch.eye(M,dtype=torch.bool,device=DEV)
        pos=same&~eye; Gm=torch.sigmoid((S.unsqueeze(1)-S.unsqueeze(2))/TAU); ar=torch.arange(M,device=DEV)
        keep=torch.ones(M,M,M,device=DEV); keep[:,ar,ar]=0; keep[ar,:,ar]=0; Gm=Gm*keep
        ra=1+Gm.sum(2); rp=1+(Gm*pos.unsqueeze(1).float()).sum(2); pf=pos.float(); den=pf.sum(1); val=den>0
        if val.sum()==0: return None
        return 1-(((rp/ra)*pf).sum(1)/(den+1e-6))[val].mean()
    print('Entrenando encoder (AP + hard-neg + grafos-pagina)...',flush=True)
    torch.manual_seed(SEED); enc=GraphEnc(DIN,DIM).to(DEV); opt=torch.optim.Adam(enc.parameters(),lr=LR)
    for ep in range(EPOCHS):
        random.shuffle(bkeys)
        for _ in range(max(1,len(bkeys)//N_BOOKS)):
            bks=hard_batch(random.randrange(len(bkeys)))
            if len(bks)<2: continue
            gs=[]; bid=[]
            for bi,b in enumerate(bks):
                for g in by_book[b]: gs.append(T_nod(g)); bid.append(bi)
            V=torch.stack([enc(g) for g in gs]); Ll=smooth_ap_loss(V,torch.tensor(bid,device=DEV))
            if Ll is None: continue
            opt.zero_grad(); Ll.backward(); opt.step()
    print('  encoder listo',flush=True)
    tg={g['vol']:g for g in train}
    def nombres_de(v):
        c=pickle.load(open(f'{B}/{v}/centroids_train_{TAG}_named.pkl','rb'))
        names=list(c.keys()); C=normalize(np.stack([c[n] for n in names]).astype(np.float32))
        nod=tg[v]['nod']; idx=(nod@C.T).argmax(1); return [names[i] for i in idx]
    data={}
    for v in VOLS:
        with torch.no_grad():
            w=enc.pesos(torch.as_tensor(tg[v]['nod'],device=DEV)).cpu().numpy()
        data[v]=(nombres_de(v),w.astype(np.float32))
    pickle.dump(data,open(CACHE,'wb')); print('  pesos cacheados',flush=True)

# ============ 2) estilo paper ============
plt.rcParams.update({
    'font.family':'serif', 'font.serif':['DejaVu Serif','Times New Roman'],
    'font.size':9, 'axes.titlesize':10, 'mathtext.fontset':'cm',
    'pdf.fonttype':42, 'ps.fonttype':42,
})
CMAP='cividis'
def cap(s): return s.upper()

def build_M(names,w):
    N=len(names); M=np.full((N,N),np.nan)         # NaN = fuera de la diagonal (sin interaccion)
    for i in range(N): M[i,i]=w[i]                 # SOLO diagonal: importancia individual del nodo
    return M

def draw(ax,names,w,title=None):
    N=len(names); M=build_M(names,w); labels=[cap(n) for n in names]
    vmax=float(np.nanmax(M)); masked=np.ma.masked_invalid(M)
    cmap=plt.get_cmap(CMAP).copy(); cmap.set_bad('#f2f2f2')
    im=ax.imshow(masked,cmap=cmap,vmin=0,vmax=vmax)
    ax.set_xticks(np.arange(-.5,N,1),minor=True); ax.set_yticks(np.arange(-.5,N,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1.2); ax.tick_params(which='minor',length=0)
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xticklabels(labels,rotation=45,ha='right',fontsize=8)
    ax.set_yticklabels(labels,fontsize=8)
    for i in range(N):
        for j in range(N):
            if not np.isnan(M[i,j]):
                col='white' if M[i,j]<0.55*vmax else '#1a1a1a'
                ax.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',fontsize=8,color=col)
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title,pad=6)
    return im

# ============ 3) figuras individuales ============
for v in VOLS:
    names,w=data[v]; N=len(names)
    fig,ax=plt.subplots(figsize=(0.7*(N+1)+1.6,0.7*(N+1)+1.4))
    im=draw(ax,names,w)
    cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04); cb.set_label('Attention weight',fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(f'attn_matrix_{v}.png',dpi=200,bbox_inches='tight')
    plt.close(fig)

# ============ 4) figura combinada (rejilla) ============
ncol=5; nrow=(len(VOLS)+ncol-1)//ncol
fig=plt.figure(figsize=(3.0*ncol,3.0*nrow))
gs=gridspec.GridSpec(nrow,ncol,wspace=0.55,hspace=0.6)
for k,v in enumerate(VOLS):
    names,w=data[v]; ax=fig.add_subplot(gs[k//ncol,k%ncol])
    im=draw(ax,names,w,title=f'({chr(97+k)}) vol {v}')
fig.savefig(OUT_ALL,dpi=200,bbox_inches='tight'); plt.close(fig)

for v in VOLS:
    names,w=data[v]; print(f'{v} | '+' '.join(f'{cap(n)}={p:.2f}' for n,p in sorted(zip(names,w),key=lambda t:-t[1])),flush=True)
print('FIN',flush=True)
