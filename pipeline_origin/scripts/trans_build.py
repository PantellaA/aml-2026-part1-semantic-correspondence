"""Supervisione transitiva: dalle corrispondenze date nel train ricavo le classi d'identità dei keypoint (a livello di concetto)
dentro ogni componente connessa di immagini, e da queste TUTTE le coppie ordinate (a,b) con le loro query e i loro target."""
import json, numpy as np, pandas as pd, networkx as nx, itertools
D='/home/claude/data'
TR=pd.read_csv(f'{D}/train.csv'); TR['id']=TR.id.astype(str)
TRP={p['pair_id']:p for p in json.load(open(f'{D}/train_pairs.json'))['pairs']}
FOLDS=json.load(open('/home/claude/v18/inputs/v18_folds.json'))
def sxy(p): v=p['source_xy']; return np.asarray(json.loads(v) if isinstance(v,str) else v,float).reshape(-1,2)
SIZE={}; NODES={}                       # immagine -> lista di punti (coordinate) ; nodo = (immagine, indice)
def node(img,pt):
    L=NODES.setdefault(img,[])
    for i,q in enumerate(L):
        if abs(q[0]-pt[0])<0.75 and abs(q[1]-pt[1])<0.75: return (img,i)
    L.append((float(pt[0]),float(pt[1]))); return (img,len(L)-1)
for p in TRP.values():
    SIZE[p['source_image']]=list(map(int,p['source_size'])); SIZE[p['target_image']]=list(map(int,p['target_size']))
    for pt in sxy(p): node(p['source_image'],pt)
G=nx.Graph(); IG=nx.Graph(); IMG_FOLD={}
for r in TR.itertuples():
    p=TRP[r.pair_id]; a=node(p['source_image'],(r.source_x,r.source_y)); G.add_node(a); IG.add_edge(p['source_image'],p['target_image'])
    IMG_FOLD[p['source_image']]=FOLDS[r.pair_id]; IMG_FOLD[p['target_image']]=FOLDS[r.pair_id]
    for t in np.array(json.loads(r.target_points),float).reshape(-1,2): G.add_edge(a,node(p['target_image'],t))
cls={}
for ci,c in enumerate(nx.connected_components(G)):
    for n in c: cls[n]=ci
# --- controllo di coerenza sulle coppie dirette: i target derivati coincidono con quelli dati? ---
same=0; bigger=0; tot=0
for r in TR.itertuples():
    p=TRP[r.pair_id]; a=node(p['source_image'],(r.source_x,r.source_y)); b=p['target_image']
    der={i for i in range(len(NODES[b])) if cls.get((b,i))==cls[a]}
    giv={node(b,t)[1] for t in np.array(json.loads(r.target_points),float).reshape(-1,2)}
    tot+=1; same+= der==giv; bigger+= (der>giv)
print(f'coppie dirette: target derivati == dati in {same}/{tot} query; derivati più numerosi in {bigger}')
# --- tutte le coppie ordinate dentro ogni componente ---
direct={(p['source_image'],p['target_image']):pid for pid,p in TRP.items()}
out=[]; stats={'direct':0,'reverse':0,'trans':0}
for comp in nx.connected_components(IG):
    comp=sorted(comp); fold=IMG_FOLD[comp[0]]; assert all(IMG_FOLD[c]==fold for c in comp)
    for a,b in itertools.permutations(comp,2):
        if (a,b) in direct: kind='direct'
        elif (b,a) in direct: kind='reverse'
        else: kind='trans'
        qs=[]
        for i,pt in enumerate(NODES[a]):
            c=cls.get((a,i))
            if c is None: continue
            tg=[NODES[b][j] for j in range(len(NODES[b])) if cls.get((b,j))==c]
            if tg: qs.append({'s':pt,'t':tg})
        # keypoint noti di b che non appartengono a nessuna classe: potrebbero essere altre istanze non collegate -> da ignorare nella loss
        ign=[list(NODES[b][j]) for j in range(len(NODES[b])) if cls.get((b,j)) is None] if kind!='direct' else []
        if kind=='direct' or len(qs)>=3:
            out.append({'a':a,'b':b,'kind':kind,'fold':fold,'comp':comp[0],'pair_id':direct.get((a,b),''),'q':qs,'ign':ign}); stats[kind]+=1
nq={k:sum(len(o['q']) for o in out if o['kind']==k) for k in stats}
print('coppie',stats,'| query',nq,'| per fold',pd.Series([o['fold'] for o in out]).value_counts().sort_index().to_dict())
json.dump({'pairs':out,'sizes':SIZE},open('/home/claude/v19/trans_pairs.json','w'))
import os; print('file',round(os.path.getsize('/home/claude/v19/trans_pairs.json')/1e6,2),'MB')
