"""
plot_shuffle_decay.py — Figura (calidad paper) del experimento de TIRAS BARAJADAS.
Muestra como cae el Top-1 al partir cada recorte de nombre en N tiras verticales y barajarlas
(conserva el trazo, rompe la palabra). Mas tiras -> mas caida -> el modelo depende de la PALABRA.
Datos de exp_shuffle.log. Solo matplotlib (sin GPU). Salida: shuffle_decay.pdf/.png
"""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---- estilo paper (mismo que attn_matrix) ----
plt.rcParams.update({
    'font.family':'serif', 'font.serif':['DejaVu Serif','Times New Roman'],
    'font.size':10, 'axes.titlesize':11, 'mathtext.fontset':'cm',
    'pdf.fonttype':42, 'ps.fonttype':42,
})

# ---- datos (exp_shuffle.log) ----
N     = [0, 2, 4, 6]                      # 0 = intacto (baseline)
grupo = [82.6, 69.0, 45.9, 36.5]
pagina= [61.8, 45.8, 30.0, 24.4]

C_GRP='#DDAA33'   # dorado (cividis-ish)
C_PAG='#33488E'   # azul oscuro

fig,ax=plt.subplots(figsize=(5.2,3.6))
ax.plot(N,grupo,'-o',color=C_GRP,lw=2,ms=7,label='Group',zorder=3)
ax.plot(N,pagina,'-s',color=C_PAG,lw=2,ms=6,label='Page',zorder=3)

# anotaciones de valor
for x,y in zip(N,grupo): ax.annotate(f'{y:.1f}',(x,y),textcoords='offset points',xytext=(0,8),ha='center',fontsize=8,color=C_GRP)
for x,y in zip(N,pagina): ax.annotate(f'{y:.1f}',(x,y),textcoords='offset points',xytext=(0,-14),ha='center',fontsize=8,color=C_PAG)

ax.set_xticks(N); ax.set_xticklabels(['0\n(intact)','2','4','6'])
ax.set_xlabel('Number of shuffled vertical strips')
ax.set_ylabel('Top-1 retrieval accuracy (%)')
ax.set_ylim(15,90)
ax.grid(axis='y',color='0.9',lw=0.8,zorder=0)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.legend(frameon=False,loc='upper right')
ax.set_title('Shuffling name strips destroys retrieval\n(stroke preserved, word order broken)')
fig.tight_layout()
fig.savefig('shuffle_decay.pdf',bbox_inches='tight'); fig.savefig('shuffle_decay.png',dpi=200,bbox_inches='tight')
print('-> shuffle_decay.pdf / .png')
