"""
Figura CUALITATIVA de retrieval (estilo paper top):
 query real -> top-5 libros recuperados con imagenes reales + borde VERDE (correcto) / ROJO (fallo).
Salida: retrieval_qualitative.png/.pdf
"""
import os, pickle, glob
import numpy as np, torch, torch.nn as nn
from PIL import Image
from sklearn.preprocessing import normalize
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'
IMG='/data/123-1/datasets/AnyScript/binarized'; DEV='cpu'; MAXNODES=40
VOL='0000208340'; PAGE=39; K=5
OK='#2e8b57'; BAD='#b23b3b'; INK='#1b1b1b'
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                     'figure.facecolor':'white','savefig.facecolor':'white'})
def pn(p): return int(p.split('_')[-1].split('.')[0])

class GraphEnc(nn.Module):
    def __init__(s,din,d):
        super().__init__(); s.proj=nn.Linear(din,d); s.att=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(s,X):
        h=s.proj(X); a=torch.softmax(s.att(h),0); v=(a*h).sum(0); return v/(v.norm()+1e-6)

ck=torch.load(f'{_ROOT}/models/encoder_nocluster.pt',map_location=DEV)
ENC=GraphEnc(ck['DIN'],ck['DIM']); ENC.load_state_dict(ck['state_dict']); ENC.eval()
gal=pickle.load(open(f'{_ROOT}/models/gallery_nocluster.pkl','rb')); PHI=torch.tensor(gal['PHI']); LIB=gal['lib_vol']
feats=pickle.load(open(f'{B}/{VOL}/feats_encoder.pkl','rb'))
F=np.asarray(feats['features'],np.float32); pages=feats['pages']
idxs=[i for i,p in enumerate(pages) if pn(p)==PAGE][:MAXNODES]
Fp=normalize(F[idxs]).astype(np.float32)
with torch.no_grad():
    qv=ENC(torch.as_tensor(Fp)); sims=(PHI@qv).cpu().numpy()
booksim={}
for i in range(len(sims)):
    b=LIB[i]; booksim[b]=max(booksim.get(b,-9.0),float(sims[i]))
rank=sorted(booksim.items(),key=lambda x:-x[1])[:K]
print('top-5:',rank)

def page_thumb(vol,num=None,size=(240,340)):
    d=f'{IMG}/{vol}'
    files=sorted(glob.glob(f'{d}/{vol}_*.png')+glob.glob(f'{d}/{vol}_*.jpg'),key=lambda p:pn(os.path.basename(p)))
    if not files: return None
    if num is not None:
        f=[x for x in files if pn(os.path.basename(x))==num]; f=f[0] if f else files[len(files)//2]
    else:
        f=files[len(files)//2]                                   # pagina representativa (medio)
    im=Image.open(f).convert('L'); im.thumbnail(size); return im

GOLD='#DDAA33'; GOLDd='#b8860b'
def cube_badge(ax,txt='512-d',fc=GOLD):
    """mini cubo en la esquina inf-izq de la miniatura = 'esto es un vector 512-d'."""
    import matplotlib.patches as mp
    x0,y0,w,h=0.04,0.04,0.13,0.11; d=0.05
    ax.add_patch(mp.Rectangle((x0,y0),w,h,transform=ax.transAxes,facecolor=fc,edgecolor=GOLDd,lw=1,zorder=10,clip_on=False))
    for ax1,ay1,ax2,ay2 in [(x0,y0+h,x0+d,y0+h+d),(x0+w,y0+h,x0+w+d,y0+h+d),(x0+w,y0,x0+w+d,y0+d)]:
        ax.plot([ax1,ax2],[ay1,ay2],transform=ax.transAxes,color=GOLDd,lw=.9,zorder=10,clip_on=False)
    ax.text(x0+w+d+0.03,y0+h/2+0.02,txt,transform=ax.transAxes,fontsize=7,va='center',color=GOLDd,fontweight='bold',zorder=10)

# ---- FIGURA ----
fig=plt.figure(figsize=(15,5.0))
gs=fig.add_gridspec(1,K+2,width_ratios=[1.25,0.25]+[1]*K,wspace=0.12)
# query
axq=fig.add_subplot(gs[0,0]); q=page_thumb(VOL,PAGE)
axq.imshow(q,cmap='gray'); axq.set_xticks([]); axq.set_yticks([])
for s in axq.spines.values(): s.set_edgecolor(INK); s.set_linewidth(2)
axq.set_title('QUERY',fontsize=13,fontweight='bold')
axq.set_xlabel(f'{VOL} · page {PAGE}\n→ 512-d vector',fontsize=9)
cube_badge(axq)
# separador / flecha
axa=fig.add_subplot(gs[0,1]); axa.axis('off')
axa.annotate('',xy=(0.9,0.5),xytext=(0.0,0.5),xycoords='axes fraction',
             arrowprops=dict(arrowstyle='-|>',color='#666',lw=2))
axa.text(0.45,0.60,'cosine vs',ha='center',fontsize=8.5,style='italic',color='#666')
axa.text(0.45,0.50,'book vectors',ha='center',fontsize=8.5,style='italic',color='#666')
# top-k (cada entrada de galeria = 1 vector 512-d por LIBRO; la pagina es solo su avatar)
for r,(b,c) in enumerate(rank):
    ax=fig.add_subplot(gs[0,2+r]); im=page_thumb(b)
    if im is not None: ax.imshow(im,cmap='gray')
    ax.set_xticks([]); ax.set_yticks([])
    correct=(b==VOL); col=OK if correct else BAD
    for s in ax.spines.values(): s.set_edgecolor(col); s.set_linewidth(3.5)
    ax.set_title(f'#{r+1}  ·  cos {c:.2f}',fontsize=11,color=col,fontweight='bold')
    ax.set_xlabel(f'book {b}  {"✓" if correct else "✗"}',fontsize=9,color=col,
                  fontweight='bold' if correct else 'normal')
    cube_badge(ax)
fig.suptitle('Qualitative book retrieval — query → cosine vs 512-d book vectors  (green = correct book, red = wrong)',
             fontsize=13,fontweight='bold',y=1.05)
fig.text(0.5,-0.04,'Gallery entries are 512-d vectors, one per book; the page shown is only a representative avatar of each book (matching is vector-to-vector, not page-to-page).',
         ha='center',fontsize=8.5,style='italic',color='#777')
fig.savefig('retrieval_qualitative.png',dpi=300,bbox_inches='tight')
fig.savefig('retrieval_qualitative.pdf',bbox_inches='tight')
print('guardado retrieval_qualitative')