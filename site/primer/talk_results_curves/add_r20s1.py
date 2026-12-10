import json,numpy as np,runpy,sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    m=runpy.run_path('lineup_curves.py')
buildG,polar,N=m['buildG'],m['polar'],m['N']
K=8;A=buildG('r20s0',K);B=buildG('r20s1',K);L=12
M=sum(B[a].T@A[a] for a in range(L)); R=polar(M)
dis=[float(((B[a]@R-A[a])**2).sum()/(A[a]**2).sum()) for a in range(L)]
def pd(X,Y):
    aa=np.linalg.norm(X.T@X)**2;bb=np.linalg.norm(Y.T@Y)**2;ab=np.linalg.norm(X.T@Y)**2
    return float((aa+bb-2*ab)/(aa+bb))
proj=[pd(A[a],B[a]) for a in range(L)]
perm=np.random.default_rng(0).permutation(N)
sh=[pd(A[a],B[a][perm]) for a in range(L)]
J=json.load(open('lineup_curves.json'))
J['K8']['r20s1']={'dis_check':dis,'proj':proj,'shuffled_proj':sh,'note':'identity map; Procrustes of r20s1 onto r20s0 only (not GPA); dis_check = that residual'}
json.dump(J,open('lineup_curves.json','w'),indent=1)
print(np.round(proj,3).tolist());print(np.round(dis,3).tolist());print(np.round(sh,3).tolist())
