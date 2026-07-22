"""
attn_vector_fig.py — Figura (calidad paper) que sustituye a la matriz de atencion NxN.
En vez de una matriz (enganosa: el pooling es una estrella, sin self-attention), mostramos:
  (a) cada NODO (personaje) con su PONDERACION de atencion  -> barras horizontales
  (b) el VECTOR RESUMEN 512-d resultante (suma ponderada)   -> tira de calor
Carga el modelo guardado encoder_ap.pt (clustered, Book 87.2) y hace forward. No reentrena.
Salidas en /data/.../graficos_new/: attn_vector_{vol}.png/.pdf + attn_vector_all.png
"""
import pickle, os
import numpy as np
import torch, torch.nn as nn
from sklearn.preprocessing import normalize
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; G=f'{_ROOT}/grafos'
OUT=f'{_ROOT}/graficos_new'; os.makedirs(OUT,exist_ok=True)
TAG='tridis_a0.50_t0.30'
VOLS=['0000100623','0000051088','0000064418','0000098549','0000100698']
NAME_FIX={'clar':'clara','filis':'filip','ysab':'isabel','canta':'carla'}   # correcciones de nombres truncados/mal leidos (solo display)
GOLD='#DDAA33'; BLUE='#33488E'

# ---- modelo ----
class GraphEnc(nn.Module):
    def __init__(s,din,d):
        super().__init__(); s.proj=nn.Linear(din,d); s.att=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(s,X):
        h=s.proj(X); a=torch.softmax(s.att(h),0); v=(a*h).sum(0); return v/(v.norm()+1e-6)
    def pesos(s,X):
        h=s.proj(X); a=torch.softmax(s.att(h),0); return a.squeeze(-1)

ck=torch.load(f'{_ROOT}/models/encoder_ap.pt',map_location='cpu',weights_only=False)
enc=GraphEnc(ck['DIN'],ck['DIM']); enc.load_state_dict(ck['state_dict']); enc.eval()

# ---- datos ----
train=pickle.load(open(f'{G}/train_graphs.pkl','rb'))
tg={g['vol']:g for g in train}
def nod_of(v):
    nod=np.asarray(tg[v]['nodos'],np.float32); return normalize(nod).astype(np.float32)
def names_of(v):
    c=pickle.load(open(f'{B}/{v}/centroids_train_{TAG}_named.pkl','rb'))
    names=list(c.keys()); C=normalize(np.stack([c[n] for n in names]).astype(np.float32))
    nod=normalize(np.asarray(tg[v]['nodos'],np.float32)); idx=(nod@C.T).argmax(1)
    return [names[i] for i in idx]

# ---- estilo paper ----
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif','Times New Roman'],
                     'font.size':9,'axes.titlesize':10,'pdf.fonttype':42,'ps.fonttype':42})

def draw_one(v, ax_bar):
    X=torch.as_tensor(nod_of(v))
    with torch.no_grad():
        w=enc.pesos(X).numpy()
    names=names_of(v)
    order=np.argsort(-w)                       # mayor->menor (izq a der)
    names=[NAME_FIX.get(names[i],names[i]).upper() for i in order]; w=w[order]
    N=len(w)
    # TIRA 1D: un vector de longitud = nº de personajes, color = peso (mucho/poco)
    im=ax_bar.imshow(w.reshape(1,-1), aspect='equal', cmap='cividis', vmin=0, vmax=w.max())
    ax_bar.set_yticks([0]); ax_bar.set_yticklabels(['512-d book\ndescriptor'], fontsize=8)
    ax_bar.set_xticks(range(N))
    ax_bar.set_xticklabels(names, rotation=0, ha='center', fontsize=8)
    ax_bar.tick_params(length=0)
    # rejilla fina blanca entre celdas
    ax_bar.set_xticks(np.arange(-.5,N,1),minor=True); ax_bar.set_yticks([-.5,.5],minor=True)
    ax_bar.grid(which='minor',color='white',linewidth=1.4); ax_bar.tick_params(which='minor',length=0)
    for i,val in enumerate(w):                 # valor del peso dentro de cada celda
        col='#1a1a1a' if val>0.55*w.max() else 'white'
        ax_bar.text(i,0,f'{val:.2f}',ha='center',va='center',fontsize=7,color=col)
    for s in ax_bar.spines.values(): s.set_visible(False)
    ax_bar.set_title(f'attention weight per character node ($a_i$)', fontsize=9, pad=6)
    return im

# ---- figuras individuales ----
for v in VOLS:
    try:
        fig,ax=plt.subplots(figsize=(6.2,1.3))
        im=draw_one(v, ax)
        lo,hi=im.get_clim()
        cb=fig.colorbar(im,ax=ax,fraction=0.025,pad=0.02,ticks=[lo,hi])
        cb.set_ticklabels([f'{lo:.2f}',f'{hi:.2f}']); cb.ax.tick_params(labelsize=7); cb.set_label('attention weight',fontsize=7)
        cb.outline.set_visible(False)
        fig.savefig(f'{OUT}/attn_vector_{v}.png',dpi=300,bbox_inches='tight')
        fig.savefig(f'{OUT}/attn_vector_{v}.pdf',bbox_inches='tight')
        plt.close(fig); print('OK',v,flush=True)
    except Exception as e:
        print('SKIP',v,repr(e),flush=True)

# ---- combinada 1x3 (las 3 primeras que existan) ----
ok=[v for v in VOLS if os.path.exists(f'{OUT}/attn_vector_{v}.png')][:3]
if ok:
    fig=plt.figure(figsize=(5.0*len(ok),1.4))
    og=gridspec.GridSpec(1,len(ok),wspace=0.2)
    for k,v in enumerate(ok):
        im=draw_one(v, fig.add_subplot(og[k]))
    lo,hi=im.get_clim()
    cb=fig.colorbar(im,ax=fig.axes,fraction=0.012,pad=0.02,ticks=[lo,hi])
    cb.set_ticklabels([f'{lo:.2f}',f'{hi:.2f}']); cb.ax.tick_params(labelsize=7); cb.set_label('attention weight',fontsize=7)
    cb.outline.set_visible(False)
    fig.savefig(f'{OUT}/attn_vector_all.png',dpi=300,bbox_inches='tight'); plt.close(fig)
    print('combinada OK',ok,flush=True)
print('FIN — figuras en',OUT,flush=True)