"""
Figuras de estadisticas del dataset + esquema del split test/train.
Estilo paper: serif, paleta dorado/azul, salida PNG (300dpi) + PDF vectorial.
Uso: python3 dataset_stats_figs.py
"""
import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

GOLD='#DDAA33'; BLUE='#33488E'; INK='#1b1b1b'; SOFT='#f4f3ef'; LINE='#d9d8d1'; BAD='#b23b3b'
plt.rcParams.update({
    'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
    'font.size':11,'axes.edgecolor':'#555','axes.linewidth':.8,
    'axes.titlesize':12,'axes.titleweight':'bold','figure.facecolor':'white',
    'savefig.facecolor':'white','axes.grid':True,'grid.color':LINE,'grid.linewidth':.7,
})
S=json.load(open('/tmp/claude-12042/-home-msiles-project/b26da5ce-9216-4a37-b976-00a20f555c22/scratchpad/ds_stats.json'))

def clean(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True); ax.grid(axis='x',visible=False)

def med_line(ax,v,txt=True):
    ax.axvline(v,color=BAD,ls='--',lw=1.3,zorder=5)
    if txt: ax.text(v,ax.get_ylim()[1]*.94,f' median {v:g}',color=BAD,fontsize=9,va='top')

# ================= FIGURA 1: panel de estadisticas del dataset =================
fig,axs=plt.subplots(2,3,figsize=(13.5,7.4)); fig.subplots_adjust(hspace=.42,wspace=.28,top=.9)
fig.suptitle('Dataset statistics — 19th-century manuscript plays (BNE)',
             fontsize=15,fontweight='bold',y=.975)

# (a) paginas por libro
ax=axs[0,0]; d=np.array(S['pages_per_book'])
ax.hist(d,bins=np.arange(0,d.max()+8,8),color=GOLD,edgecolor='white')
med_line(ax,int(np.median(d))); clean(ax)
ax.set_title('(a) Pages per book'); ax.set_xlabel('pages'); ax.set_ylabel('# books')

# (b) tamano del reparto (personajes por libro)
ax=axs[0,1]; d=np.array(S['chars'])
ax.hist(d,bins=np.arange(0,d.max()+2,1),color=BLUE,edgecolor='white')
med_line(ax,int(np.median(d))); clean(ax)
ax.set_title('(b) Cast size (characters per book)'); ax.set_xlabel('# characters (nodes)'); ax.set_ylabel('# books')

# (c) aristas de co-ocurrencia por libro
ax=axs[0,2]; d=np.array(S['edges'])
ax.hist(d,bins=np.arange(0,d.max()+3,3),color=GOLD,edgecolor='white')
med_line(ax,int(np.median(d))); clean(ax)
ax.set_title('(c) Co-occurrence edges per book'); ax.set_xlabel('# edges'); ax.set_ylabel('# books')

# (d) libritos por libro (dist del txt)
ax=axs[1,0]
ld={int(k):v for k,v in S['lib_dist'].items()}; xs=sorted(ld); ys=[ld[k] for k in xs]
ax.bar(xs,ys,color=BLUE,edgecolor='white',width=.8)
clean(ax); ax.set_title("(d) 5-page booklets per book"); ax.set_xlabel('# booklets'); ax.set_ylabel('# books')

# (e) grafos por libro en la galeria
ax=axs[1,1]
gp={int(k):v for k,v in S['graphs_per_book'].items()}; xs=sorted(gp); ys=[gp[k] for k in xs]
ax.bar(xs,ys,color=GOLD,edgecolor='white',width=.8)
clean(ax); ax.set_title('(e) Page-graphs per book (gallery)'); ax.set_xlabel('# graphs'); ax.set_ylabel('# books')

# (celda vacía: panel (f) eliminado)
axs[1,2].axis('off')

# nota con totales
fig.text(.5,.005,f"{S['n_books']} books · {sum(S['pages_per_book'])} pages · median {int(np.median(S['pages_per_book']))} pages/book · "
                 f"median cast {int(np.median(S['chars']))} characters/book",
         ha='center',fontsize=10,color='#666')
fig.savefig('dataset_stats.png',dpi=300,bbox_inches='tight')
fig.savefig('dataset_stats.pdf',bbox_inches='tight')
print('guardado dataset_stats.png / .pdf')

# ================= FIGURA 2: esquema del split test/train =================
fig2,ax=plt.subplots(figsize=(12,2.3)); ax.set_axis_off()
N=40  # paginas ejemplo de un volumen
# regla real: uniq[5::10] -> indices 5,15,25,35 son test (1 de cada 10, empezando en el 6º)
test_idx=set(range(5,N,10))
cw=1.0
for i in range(N):
    ist=i in test_idx
    ax.add_patch(plt.Rectangle((i*cw,0),cw*.9,1,facecolor=(GOLD if ist else SOFT),
                 edgecolor=('#b8860b' if ist else LINE),lw=1.1))
    if ist: ax.text(i*cw+cw*.45,.5,'T',ha='center',va='center',fontsize=9,fontweight='bold',color='white')
ax.set_xlim(-.5,N*cw+.5); ax.set_ylim(-1.05,1.75)
ax.text(0,1.35,'One volume — pages in reading order',fontsize=12,fontweight='bold')
ax.annotate('', xy=(N*cw,-.3),xytext=(0,-.3),arrowprops=dict(arrowstyle='-|>',color='#888'))
ax.text(N*cw/2,-.62,'page index →',ha='center',fontsize=10,color='#666')
leg=[Patch(facecolor=GOLD,edgecolor='#b8860b',label='TEST  (unique pages [5::10] — 1 of every 10)'),
     Patch(facecolor=SOFT,edgecolor=LINE,label='TRAIN (all the rest → gallery)')]
ax.legend(handles=leg,loc='upper center',bbox_to_anchor=(.5,-.28),ncol=2,frameon=False,fontsize=10)
ax.set_title('Test / train split  —  no leakage: test pages are held out per volume',
             fontsize=13,fontweight='bold',pad=10)
fig2.savefig('split_scheme.png',dpi=300,bbox_inches='tight')
fig2.savefig('split_scheme.pdf',bbox_inches='tight')
print('guardado split_scheme.png / .pdf')
