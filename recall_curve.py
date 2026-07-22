"""Curva Recall@k (Top-k accuracy) sobre el test, con la galeria guardada.
Verifica Top-1 ~ 86.8 (Book) y dibuja Recall@k. Salida: recall_at_k.png/.pdf"""
import pickle, numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
GOLD='#DDAA33'; GOLDd='#b8860b'; BLUE='#33488E'; INK='#1b1b1b'
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                     'figure.facecolor':'white','savefig.facecolor':'white'})
_ROOT='/data/113-1/users/msiles'; DEV='cpu'
class GraphEnc(nn.Module):
    def __init__(s,din,d):
        super().__init__(); s.proj=nn.Linear(din,d); s.att=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(s,X):
        h=s.proj(X); a=torch.softmax(s.att(h),0); v=(a*h).sum(0); return v/(v.norm()+1e-6)
ck=torch.load(f'{_ROOT}/models/encoder_nocluster.pt',map_location=DEV)
ENC=GraphEnc(ck['DIN'],ck['DIM']); ENC.load_state_dict(ck['state_dict']); ENC.eval()
gal=pickle.load(open(f'{_ROOT}/models/gallery_nocluster.pkl','rb'))
PHI=torch.tensor(gal['PHI']); LIB=np.array(gal['lib_vol'])
test=pickle.load(open(f'{_ROOT}/grafos/test_graphs.pkl','rb'))
print('test graphs:',len(test),'| gallery vecs:',PHI.shape[0])

ranks=[]
with torch.no_grad():
    for g in test:
        nod=np.asarray(g['nodos'],np.float32)
        if nod.ndim!=2 or len(nod)<1: continue
        qv=ENC(torch.as_tensor(nod)); sims=(PHI@qv).cpu().numpy()
        order=np.argsort(-sims); seen=[]
        for i in order:                       # dedup por libro (max sobre sus grafos)
            b=LIB[i]
            if b not in seen: seen.append(b)
        v=g['vol']
        ranks.append(seen.index(v)+1 if v in seen else 10**9)
ranks=np.array(ranks); n=len(ranks)
Kmax=20
rec=[ (ranks<=k).mean()*100 for k in range(1,Kmax+1) ]
print(f'N={n} | Recall@1={rec[0]:.1f}  @5={rec[4]:.1f}  @10={rec[9]:.1f}  @20={rec[19]:.1f}')

fig,ax=plt.subplots(figsize=(7.2,4.6))
ks=np.arange(1,Kmax+1)
ax.plot(ks,rec,'-o',color=BLUE,lw=2,ms=5,zorder=3)
for k in (1,5,10):
    ax.plot([k,k],[0,rec[k-1]],ls=':',color='#bbb',lw=1)
    if k==1:
        ax.text(k+0.35,rec[k-1]-1.6,f'@{k}: {rec[k-1]:.1f}%',ha='left',fontsize=9,color='#555')
    else:
        ax.text(k,rec[k-1]+1.5,f'@{k}: {rec[k-1]:.1f}%',ha='center',fontsize=9,color='#555')
ax.set_xlabel('k (rank cutoff)',fontsize=11); ax.set_ylabel('Recall@k  (%)',fontsize=11)
ax.set_title('Book retrieval — Recall@k on held-out test',fontsize=13,fontweight='bold')
ax.set_xticks([1,5,10,15,20]); ax.set_ylim(min(rec)-4,100.5); ax.set_xlim(0.5,Kmax+0.5)
ax.grid(axis='y',color='#e6e5df',lw=.8); ax.set_axisbelow(True)
ax.spines[['top','right']].set_visible(False)
ax.text(Kmax,min(rec)-2.5,f'{n} test groups · gallery {PHI.shape[0]} graphs',ha='right',fontsize=8,color='#999')
fig.tight_layout(); fig.savefig('recall_at_k.png',dpi=300,bbox_inches='tight'); fig.savefig('recall_at_k.pdf',bbox_inches='tight')
print('guardado recall_at_k')