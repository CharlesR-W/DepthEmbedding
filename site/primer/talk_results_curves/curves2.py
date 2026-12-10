"""Per-layer curves for talk slides t-data and t-objective (and t-lineup, merged from the viewer decode).
D_l = |A A^T - B B^T|_F^2 / (|A A^T|_F^2 + |B B^T|_F^2), A = Phi^ref_l / |Phi^ref_l|_F (2000 x 16), B likewise (no Q).
R_l = |A - B Q|_F^2 / |A|_F^2 on the same site-normalised rows, one Q in O(16) fitted over all layers and all images."""
import gzip, json, sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/crw/Programming/DepthEmbedding'); OPS = ROOT/'data/sitex/ops'
def modes(name):
    op = json.loads((OPS/name/'op.json').read_text()); k = op['kinds']['joint']
    dt = np.int8 if k['dtype']=='i8' else np.int16
    q = np.frombuffer(gzip.decompress((OPS/name/k['file']).read_bytes()), dt).reshape(k['shape'])
    G = q.astype(np.float64)*np.asarray(k['scale'])[:, None, :]
    return G / np.linalg.norm(G, axis=(1,2), keepdims=True), op['chain']
def proj(A, B):
    out=[]
    for a,b in zip(A,B):
        aa=a.T@a; bb=b.T@b; ab=a.T@b; na=(aa**2).sum(); nb=(bb**2).sum()
        out.append((na+nb-2*(ab**2).sum())/(na+nb))
    return np.array(out)
def resid(A, B):
    u,_,vt = np.linalg.svd(B.reshape(-1,B.shape[-1]).T @ A.reshape(-1,A.shape[-1])); Q=u@vt
    return ((A-B@Q)**2).sum((1,2))/(A**2).sum((1,2))
r3 = lambda x: [round(float(v),4) for v in x]
rng = np.random.default_rng(0)
out = {}
for slide, ref, others in [
    ('data', 'x1-c10-s0-trunk', [('c10-s1','x1-c10-s1-trunk'),('in32-s0','x1-in32-s0-trunk'),('c100-s0','x1-c100-s0-trunk'),('svhn-s0','x1-svhn-s0-trunk'),('init-s0','x1-init-s0-trunk')]),
    ('objective', 'pre-vitb-sup-deit-free', [('vitb-dino','pre-vitb-dino-free'),('vitb-mae','pre-vitb-mae-free'),('vitb-init','pre-vitb-init-free')])]:
    A, chain = modes(ref); lines = []
    for nid, name in others:
        B,_ = modes(name); lines.append(dict(id=nid, proj=r3(proj(A,B)), resid=r3(resid(A,B))))
        print(slide, nid, 'D', np.round(proj(A,B),3), 'R', np.round(resid(A,B),3))
    sp, sr = [], []
    for name in [n for _, n in others][:3]:
        B,_ = modes(name); p = rng.permutation(B.shape[1]); sp.append(proj(A,B[:,p])); sr.append(resid(A,B[:,p]))
    lines.append(dict(id='shuffled', proj=r3(np.mean(sp,0)), resid=r3(np.mean(sr,0))))
    print(slide,'shuffled D',np.round(np.mean(sp,0),3),'R',np.round(np.mean(sr,0),3))
    out[slide] = dict(sites=chain, ref=ref, K=16, lines=lines)
Path(sys.argv[1]).write_text(json.dumps(out))
