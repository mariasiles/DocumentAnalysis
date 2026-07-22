"""
demo_server.py — DEMO web VISUAL del pipeline de retrieval (modelo guardado encoder_ap.pt).
Muestra TODO el procedimiento con imagenes reales: pagina -> recortes de personajes -> grafo query
-> grafo del libro predicho -> matching visual nodo-a-nodo (coseno) -> veredicto.
Solo libreria estandar (http.server). Uso: CUDA_VISIBLE_DEVICES=5 python3 demo_server.py
Tunel:  ssh -p 22345 -L 7788:localhost:7788 msiles@158.109.8.116   -> http://localhost:7788
"""
import sys, pickle, glob, os, json, io, base64, re, urllib.parse
sys.path.insert(0,'/home/msiles/project/ODAOCR')
import numpy as np, torch, torch.nn as nn
from collections import Counter
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image

_ROOT='/data/113-1/users/msiles'; B=f'{_ROOT}/teatro_results'; IMG='/data/123-1/datasets/AnyScript/binarized'
DEV='cpu'; THRESH=0.30; ALPHA=0.50; TAG='tridis_a0.50_t0.30'; PORT=8123
torch.set_num_threads(4)
def pn(p): return int(p.split('_')[-1].split('.')[0])
def norm1(v): return v/(np.linalg.norm(v)+1e-6)
def ntxt(s): return re.sub(r'[^a-záéíóúñ .]','',s.lower().strip())
def lev(a,b):
    if a==b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]
        for j,cb in enumerate(b,1): cur.append(min(prev[j]+1,cur[j-1]+1,prev[j-1]+(ca!=cb)))
        prev=cur
    return prev[-1]
def sdm(s):
    n=len(s); D=np.zeros((n,n),np.float32)
    for i in range(n):
        for j in range(i+1,n):
            m=max(len(s[i]),len(s[j])); D[i,j]=D[j,i]=lev(s[i],s[j])/m if m else 0.0
    return D
def b64(im):
    im=im.convert('L'); im.thumbnail((150,90)); buf=io.BytesIO(); im.save(buf,'PNG')
    return base64.b64encode(buf.getvalue()).decode()

def cluster_page(F,S):
    """devuelve por cluster: centroide(norm), nombre-tridis, indice del recorte representativo."""
    if len(F)<2: return None
    D=ALPHA*cosine_distances(normalize(F))+(1-ALPHA)*sdm(S)
    lab=AgglomerativeClustering(n_clusters=None,metric='precomputed',linkage='average',distance_threshold=THRESH).fit_predict(D)
    sz=Counter(lab); valid=[l for l in sorted(set(lab)) if sz[l]>=2]
    if not valid: return None
    out=[]
    Fn=normalize(F)
    for l in valid:
        mem=[i for i in range(len(F)) if lab[i]==l]
        cen=norm1(F[mem].mean(0))
        rep=mem[int(np.argmax(Fn[mem]@norm1(F[mem].mean(0))))]           # recorte mas cercano al centroide
        ss=[ntxt(S[i]) for i in mem if len(ntxt(S[i]))>=2]
        nm=Counter(ss).most_common(1)[0][0] if ss else '?'
        out.append(dict(cen=cen.astype(np.float32),name=nm,rep=rep))
    return out

class GraphEnc(nn.Module):
    def __init__(s,din,d):
        super().__init__(); s.proj=nn.Linear(din,d); s.att=nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))
    def forward(s,X):
        h=s.proj(X); a=torch.softmax(s.att(h),0); v=(a*h).sum(0); return v/(v.norm()+1e-6)
    def pesos(s,X):
        h=s.proj(X); a=torch.softmax(s.att(h),0); return a.squeeze(-1)

print('Cargando modelo SIN CLUSTER + galeria...',flush=True)
MAXNODES=40
ck=torch.load(f'{_ROOT}/models/encoder_nocluster.pt',map_location=DEV)
ENC=GraphEnc(ck['DIN'],ck['DIM']).to(DEV); ENC.load_state_dict(ck['state_dict']); ENC.eval()
gal=pickle.load(open(f'{_ROOT}/models/gallery_nocluster.pkl','rb')); PHI=torch.tensor(gal['PHI'],device=DEV); LIB=gal['lib_vol']
INDEX=json.load(open('demo_index.json'))
print(f'  listo. galeria {PHI.shape[0]} grafos / {len(set(LIB))} libros. {len(INDEX)} paginas. dev={DEV}',flush=True)

def book_nodes(vol):
    """personajes del libro predicho: nombre, centroide, recorte representativo (de paginas de TRAIN)."""
    try: c=pickle.load(open(f'{B}/{vol}/centroids_train_{TAG}_named.pkl','rb'))
    except: return []
    feats=pickle.load(open(f'{B}/{vol}/feats_encoder.pkl','rb'))
    F=np.asarray(feats['features'],np.float32); imgs=feats['imgs']; pages=feats['pages']
    uniq=sorted(set(pages),key=pn); test=set(uniq[5::10])
    tr=[i for i,p in enumerate(pages) if p not in test]
    Ftr=normalize(F[tr]); out=[]
    for nm,cen in c.items():
        cen=norm1(np.asarray(cen,np.float32))
        j=tr[int(np.argmax(Ftr@cen))]
        out.append(dict(name=ntxt(nm),cen=cen.astype(np.float32),img=b64(imgs[j])))
    return out

def book_edges(vol,bn):
    """aristas REALES del grafo guardado (co-ocurrencia de personajes), mapeadas a indices de bn por nombre."""
    idx={b['name']:i for i,b in enumerate(bn)}
    g=None
    for fn in (f'{B}/{vol}/graph_{TAG}.json',f'{B}/{vol}/graph_{TAG}_named.json'):
        if os.path.exists(fn):
            try: g=json.load(open(fn)); break
            except: pass
    if not g: return []
    out=[]
    for e in g.get('edges',[]):
        i=idx.get(ntxt(e.get('a',''))); j=idx.get(ntxt(e.get('b','')))
        if i is not None and j is not None and i!=j:
            out.append([i,j,int(e.get('weight',1))])
    return out

def retrieve(vol,num):
    feats=pickle.load(open(f'{B}/{vol}/feats_encoder.pkl','rb')); strings=pickle.load(open(f'{B}/{vol}/strings_tridis.pkl','rb'))
    F=np.asarray(feats['features'],np.float32); imgs=feats['imgs']; pages=feats['pages']
    idxs=[i for i,p in enumerate(pages) if pn(p)==num]
    if len(idxs)<2: return {'error':'La pagina tiene menos de 2 recortes.'}
    # SIN CLUSTER: cada recorte = 1 nodo (normalizado). Tope MAXNODES.
    if len(idxs)>MAXNODES:
        sel=list(np.random.RandomState(0).choice(len(idxs),MAXNODES,replace=False)); idxs=[idxs[i] for i in sel]
    Fp=normalize(F[idxs]).astype(np.float32); Sp=[strings[i] for i in idxs]; crops=[imgs[i] for i in idxs]
    with torch.no_grad():
        X=torch.as_tensor(Fp,device=DEV); qv=ENC(X); w=ENC.pesos(X).cpu().numpy(); sims=(PHI@qv).cpu().numpy()
    order=np.argsort(-sims); seen=[]
    for i in order:
        b=LIB[i]
        if b not in [s[0] for s in seen]: seen.append((b,float(sims[i])))
        if len(seen)>=5: break
    pred=seen[0][0]
    bn=book_nodes(pred)
    # matching visual: cada recorte-query -> personaje mas parecido del libro (coseno)
    qnodes=[]
    for k in range(len(crops)):
        best=None
        if bn:
            cos=[float(Fp[k]@b['cen']) for b in bn]
            j=int(np.argmax(cos)); best={'name':bn[j]['name'],'cos':round(cos[j],2),'idx':j}
        qnodes.append(dict(img=b64(crops[k]),name=ntxt(Sp[k]) or '?',w=round(float(w[k]),3),match=best))
    qnodes.sort(key=lambda d:-d['w'])
    return dict(vol=vol,page=[p for p in set(pages) if pn(p)==num][0],pred=pred,correct=pred==vol,
                top=[{'book':b,'score':round(sc,3)} for b,sc in seen],
                qnodes=qnodes,booknodes=[{'name':b['name'],'img':b['img']} for b in bn],
                bookedges=book_edges(pred,bn),nnodes=len(crops))

def img_page(vol,num,maxsize=(460,660)):
    for ext in ['png','jpg']:
        p=f'{IMG}/{vol}/{vol}_{num}.{ext}'
        if os.path.exists(p):
            im=Image.open(p).convert('L')
            if maxsize: im.thumbnail(maxsize)
            buf=io.BytesIO(); im.save(buf,'PNG')
            return base64.b64encode(buf.getvalue()).decode()
    return ''

HTML=open('demo_page.html').read() if os.path.exists('demo_page.html') else '<h1>falta demo_page.html</h1>'
class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def _s(self,code,body,ct='application/json'):
        self.send_response(code); self.send_header('Content-Type',ct); self.end_headers()
        self.wfile.write(body if isinstance(body,bytes) else body.encode())
    def do_GET(self):
        u=urllib.parse.urlparse(self.path); q=urllib.parse.parse_qs(u.query)
        if u.path=='/': return self._s(200,HTML,'text/html; charset=utf-8')
        if u.path=='/index': return self._s(200,json.dumps(INDEX))
        if u.path=='/img': return self._s(200,json.dumps({'b64':img_page(q['vol'][0],int(q['num'][0]))}))
        if u.path=='/imgfull': return self._s(200,json.dumps({'b64':img_page(q['vol'][0],int(q['num'][0]),maxsize=None)}))
        if u.path=='/retrieve':
            try: return self._s(200,json.dumps(retrieve(q['vol'][0],int(q['num'][0]))))
            except Exception as e: return self._s(200,json.dumps({'error':str(e)}))
        self._s(404,'{}')
if __name__=='__main__':
    print(f'Servidor en http://localhost:{PORT}',flush=True)
    ThreadingHTTPServer(('0.0.0.0',PORT),H).serve_forever()
