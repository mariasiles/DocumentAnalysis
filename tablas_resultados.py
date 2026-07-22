"""Tablas de resultados como IMAGENES estilo booktabs (paper). PNG+PDF en graficos/."""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
GOLD='#DDAA33'; GOLDbg='#fbf1d6'; INK='#1b1b1b'
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                     'figure.facecolor':'white','savefig.facecolor':'white'})
os.makedirs('graficos',exist_ok=True)

def table(fname,title,xs,aligns,header,rows,groups=None,highlight=None,note=None,figw=8.6):
    n=len(rows); rowh=0.62
    header_block = 1.55 if groups else 0.70
    H = 1.15 + header_block + 0.45 + n*rowh + (0.60 if note else 0.35)
    fig,ax=plt.subplots(figsize=(figw,H*0.42)); ax.set_axis_off()
    ax.set_xlim(0,1); ax.set_ylim(0,H)
    x0,x1=0.03,0.98
    y=H-0.5
    ax.text(0.5,y,title,ha='center',fontsize=13,fontweight='bold'); y-=0.95   # titulo cerca de la tabla
    ax.plot([x0,x1],[y,y],color=INK,lw=1.7); y-=0.44          # top rule -> mas aire a la cabecera
    if groups:
        y-=0.10
        for lab,ca,cb in groups:
            ax.text((ca+cb)/2,y,lab,ha='center',fontsize=11.5,fontweight='bold')
            ax.plot([ca,cb],[y-0.26,y-0.26],color=INK,lw=1.0) # cmidrule
        y-=0.86                                               # + interlineado Book/Page -> Top-1/P@10n
    for (x,a,h) in zip(xs,aligns,header):
        ax.text(x,y,h,ha={'l':'left','c':'center','r':'right'}[a],fontsize=11,fontweight='bold')
    y-=0.34
    ax.plot([x0,x1],[y,y],color=INK,lw=1.0); y-=0.52          # mid rule
    for ri,row in enumerate(rows):
        if highlight is not None and ri==highlight:
            ax.add_patch(Rectangle((x0,y-0.18),x1-x0,rowh-0.02,facecolor=GOLDbg,edgecolor='none',zorder=0))
        bold = (highlight is not None and ri==highlight)
        for (x,a,cell) in zip(xs,aligns,row):
            ax.text(x,y,cell,ha={'l':'left','c':'center','r':'right'}[a],fontsize=10.8,
                    fontweight='bold' if bold else 'normal',
                    color=GOLD if (bold and a!='l') else INK, zorder=2)
        y-=rowh
    y+=rowh-0.20
    ax.plot([x0,x1],[y,y],color=INK,lw=1.7)                   # bottom rule
    if note:
        ax.text(x0,y-0.42,note,fontsize=8.8,style='italic',color='#777',va='top')
    fig.savefig(f'graficos/{fname}.png',dpi=300,bbox_inches='tight')
    fig.savefig(f'graficos/{fname}.pdf',bbox_inches='tight'); plt.close(fig)
    print('ok',fname)

# columnas numericas CENTRADAS y alineadas cabecera<->numeros
# 4 columnas numericas: centros b1,b2 (Book) | p1,p2 (Page)
B1,B2,P1,P2 = 0.50,0.64,0.79,0.93
GB=(0.43,0.71); GP=(0.72,0.985)
NUMXS=[B1,B2,P1,P2]; NAL=['c','c','c','c']

# ---------- 1) ABLATION ----------
table('tabla_ablation','Ablation study — book / page retrieval accuracy (%)',
    xs=[0.03]+NUMXS, aligns=['l']+NAL,
    header=['Variant','Top-1','P@10n','Top-1','P@10n'], groups=[('Book',*GB),('Page',*GP)],
    rows=[
        ['Node-to-node (no training)','71.1','70.7','66.8','65.3'],
        ['Encoder + AP','62.9','64.4','39.1','40.5'],
        [' + hard negatives','56.5','58.0','38.2','39.1'],
        [' + page-graphs','83.0','84.7','63.4','64.1'],
        [' + hard neg. + page-graphs','84.0','85.4','64.2','65.3'],
    ], highlight=4,
    note='Base config (MAXP=6). Page-graphs give the main jump; hard negatives help only with them.', figw=9.0)

# ---------- 2) MAXP SWEEP ----------
table('tabla_maxp','Effect of the number of page-graphs per book (MAXP)',
    xs=[0.05]+NUMXS, aligns=['l']+NAL,
    header=['MAXP','Top-1','P@10n','Top-1','P@10n'], groups=[('Book',*GB),('Page',*GP)],
    rows=[
        ['6','84.0','85.4','64.2','65.3'],
        ['10','85.9','86.3','68.0','68.6'],
        ['15','86.1','86.7','69.8','70.6'],
        ['20','86.1','86.9','70.3','71.0'],
        ['30','87.2','88.2','71.6','72.6'],
        ['50','86.5','87.7','71.6','72.6'],
        ['all','87.1','87.6','71.9','72.8'],
    ], highlight=4,
    note='Config: AP + hard-neg + page-graphs. Saturates around MAXP=30 (sweet spot).', figw=9.0)

# ---------- 3) CLUSTER vs NO-CLUSTER ----------
table('tabla_cluster','Character clustering vs. one node per crop',
    xs=[0.03]+NUMXS, aligns=['l']+NAL,
    header=['Graph nodes','Top-1','P@10n','Top-1','P@10n'], groups=[('Book',*GB),('Page',*GP)],
    rows=[
        ['Character centroids (clustering)','87.2','88.2','71.6','72.6'],
        ['One node per crop (no cluster)','86.8','87.6','74.8','74.8'],
    ], highlight=1,
    note='Trade-off: clustering wins Book by 0.4; no-cluster wins Page by 3.2 (best all-rounder).', figw=9.4)

# ---------- 4) MULTISCALE (group size) ----------
table('tabla_multiscale','Page-graph group size (multi-scale)',
    xs=[0.03]+NUMXS, aligns=['l']+NAL,
    header=['Group sizes','Top-1','P@10n','Top-1','P@10n'], groups=[('Book',*GB),('Page',*GP)],
    rows=[
        ['1 page','87.9','88.0','70.0','70.7'],
        ['2 pages','86.3','86.9','68.2','68.5'],
        ['3 pages','84.8','85.5','65.9','67.1'],
        ['4 pages','84.7','85.2','65.9','65.9'],
        ['5 pages','84.6','84.1','63.1','63.6'],
    ], highlight=0,
    note='Single-page graphs are best; larger groups degrade monotonically.', figw=9.0)

# ---------- 5) DISTILLATION ----------
table('tabla_destilacion','Distillation experiments (single vector + node-to-node teacher)',
    xs=[0.03]+NUMXS, aligns=['l']+NAL,
    header=['Variant','Top-1','P@10n','Top-1','P@10n'], groups=[('Group',*GB),('Page',*GP)],
    rows=[
        ['AP only','82.2','83.1','62.1','63.1'],
        ['JOIN + AP + nDCG','66.2','66.9','58.0','58.7'],
        ['nDCG only','59.5','60.4','53.4','52.9'],
    ], highlight=0,
    note='DIM=512, hard-neg, train page-graphs. 973 books (943 train / 30 val). Combining metrics does not help; plain AP is best.', figw=9.4)

# ---------- 6) CONTENT vs HANDWRITING (dialogue) ----------
table('tabla_dialogo','Content vs. handwriting: retrieval on random words (not names)',
    xs=[0.03,0.44,0.60,0.76,0.90], aligns=['l','c','c','c','c'],
    header=['Method','Level','Queries','Top-1','P@10n'],
    rows=[
        ['Graph encoder (attention)','group','974','0.70%','1.45%'],
        ['Graph encoder (attention)','page','3571','1.05%','1.50%'],
        ['Node-to-node','group','974','1.2%','1.1%'],
        ['Node-to-node','page','3571','1.5%','1.6%'],
    ],
    note='Using dialogue words instead of cast names collapses to chance (~0.2%): the model relies on name CONTENT, not handwriting.', figw=8.8)