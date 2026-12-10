import json,gzip,numpy as np
R0='/home/crw/Programming/DepthEmbedding/'
meta=json.load(open(R0+'build/vsrc/d/meta.json'))
vj=json.load(open(R0+'site/assets/primer/views/depth-modes.json'))
N=meta['n']; step=64000
info={n['id']:n for n in meta['stnets']['nets']}
def load(nid):
    if nid=='r20s0': root=R0+'build/vsrc/d/st'; C=6; K=16; L=12; c=3
    else: n=info[nid]; root=R0+'build/vsrc/d/stn/'+nid; C=n['variants'][0]['C']; K=n['K']; L=len(n['sites']); c=0 if C==1 else n['fidx'].index(3)
    b=np.frombuffer(gzip.open(f'{root}/{step}_own.bin.gz').read(),dtype=np.int8)
    v=b[:C*K*L*N].reshape(C,K,L,N)[c].astype(float)   # K,L,N
    w=np.array(json.load(gzip.open(f'{root}/{step}.json.gz'))['variants']['own']['weight'])[c]  # K,L
    return v,w
def buildG(nid,K,norm=True):
    v,w=load(nid); L=v.shape[1]; G=[]
    for l in range(L):
        u=v[:K,l,:]; nr=np.sqrt((u**2).sum(1)); nr[nr==0]=1
        g=(np.sqrt(np.maximum(w[:K,l],0))/nr)[:,None]*u   # K,N
        g=g.T.copy()
        if norm: g/=np.linalg.norm(g) or 1
        G.append(g)
    return G
def rowsAt(G,b):
    L=len(G); l0=max(0,min(L-2,int(np.floor(b)))); a=max(0,min(1,b-l0))
    return G[l0] if a==0 else (1-a)*G[l0]+a*G[l0+1]
def polar(M):
    U,s,Vt=np.linalg.svd(M); return U@Vt
ids=[n['id'] for n in vj['nets']]; ref=vj['ref']; maps={n['id']:n['map'] for n in vj['nets']}
def fit(K):
    G={i:buildG(i,K) for i in ids}; La=len(G[ref]); n=len(ids); ri=ids.index(ref)
    X=[G[i] if i==ref else [rowsAt(G[i],maps[i][a]) for a in range(La)] for i in ids]
    M=[[None]*n for _ in range(n)]
    for d in range(n):
        for e in range(d+1,n):
            S=sum(X[d][a].T@X[e][a] for a in range(La)); M[d][e]=S; M[e][d]=S.T
    R=[np.eye(K) if d==ri else polar(M[d][ri]) for d in range(n)]
    for it in range(200):
        for d in range(n):
            A=sum(M[d][e]@R[e] for e in range(n) if e!=d); R[d]=polar(A)
        tot=sum(np.trace(R[d].T@M[d][e]@R[e]) for d in range(n) for e in range(n) if e!=d)
        if it and abs(tot-prev)<=1e-10*abs(tot): break
        prev=tot
    R=[r@R[ri].T for r in R]
    return G,{i:R[k] for k,i in enumerate(ids)}
def run(K,check=False):
    G,R=fit(K); La=len(G[ref]); out={}; rng=np.random.default_rng(0)
    perm=rng.permutation(N); sh={}
    for i in ids:
        if i==ref: continue
        dis=[];proj=[];shp=[]
        for a in range(La):
            A=G[ref][a]; B=rowsAt(G[i],maps[i][a])
            Y=A@R[ref]; Yd=B@R[i] if False else rowsAt([g@R[i] for g in G[i]],maps[i][a])
            dis.append(float(((Yd-Y)**2).sum()/(Y**2).sum()))
            def pd(A,B):
                aa=np.linalg.norm(A.T@A)**2; bb=np.linalg.norm(B.T@B)**2; ab=np.linalg.norm(A.T@B)**2
                return float((aa+bb-2*ab)/(aa+bb))
            proj.append(pd(A,B)); shp.append(pd(A,B[perm]))
        out[i]={'dis_check':dis,'proj':proj}; sh[i]=shp
    out['shuffled_proj']=[float(np.mean([sh[i][a] for i in sh])) for a in range(La)]
    out['shuffled_proj_by_net']=sh
    return out
res={'sites':vj['sites'] if isinstance(vj['sites'][0],str) else meta['sites']}
res['K8']=run(8); res['K16']=run(16)
for i in ids[1:]:
    e=np.array(res['K8'][i]['dis_check'])-np.array([n for n in vj['nets'] if n['id']==i][0]['dis'])
    print(i,'max abs diff',abs(e).max())
for i in ids[1:]: print(i,np.round(res['K8'][i]['proj'],3).tolist())
print('shuf',np.round(res['K8']['shuffled_proj'],3).tolist())
for i in ids[1:]: print('K16',i,np.round(res['K16'][i]['proj'],3).tolist())
print('shuf16',np.round(res['K16']['shuffled_proj'],3).tolist())
for k in ('K8','K16'):
    for i in ids[1:]: 
        if k=='K16': res[k][i].pop('dis_check')
res['notes']='variant own, step 64000, coupling idx c=3 (factor 1.0; r20s0 slice 3 of 6, others single slice fidx=[3]), norm=site (each site G/|G|_F), K first K modes, rows sqrt(weight)*u/|u| (int8 u, norm recomputed), align=gpa over [r20s0,r32s0,r56s0,v16s0] with ref r20s0 gauge, stored map from depth-modes.json, row interpolation linear. K16 uses same stored (K=8) maps and refits GPA at K=16 (dis_check removed there). shuffled_proj = mean over 3 nets of D with one fixed random permutation of B images; per-net in shuffled_proj_by_net.'
json.dump(res,open(__file__.replace('lineup_curves.py','lineup_curves.json'),'w'),indent=1)
