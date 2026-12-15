"""Which "information kept by a clustering" says that a clustering coarse-grains the network's computation?

The computational-mechanics construction.  A hidden microstate Z (the image) is drawn uniformly; the network maps it
exactly.  A read of layer l is X_l ~ P_l^t(Z, .), where P_l is layer l's lazy 15-NN Sinkhorn walk as stored (symmetric,
doubly stochastic, half its mass on staying put) and t sets the noise.  Reads of different layers are independent given Z
("measurement noise"), so the joint of (X_l, X_m) is Q / n with Q = P_l^t P_m^t.  B is a partition made at layer l, C one
used at layer m.

  (a) instantaneous   I(X;Y) - I(B(X);Y)          X = Z exactly, Y a read of layer l: Q = P_l^t     (the talk's game)
  (b) closure         I(X_l; C(X_m)) - I(B(X_l); C(X_m))   both terms saved: "step, then cluster" told the point or its cluster
  one-sided           I(B(X_l); X_m)              the future left unclustered (prescience of B)
  class               I(B(X_l); class(Z))         the class of the image as the relevance variable

Chi-squared information (sum J^2 / (p q) - 1), with Shannon (nats) beside it.  With uniform marginals the chi-squared loss
I(X;Y) - I(B(X);Y) = ||(1 - Pi_B) Q||_F^2 = the mean squared distance from each row of Q to its cluster's mean row, so the
best partition is k-means on the rows of Q ("fut").  Random groups: balanced random partitions, R draws (one fixed draw is
"random"; the mean of the draws is the null, which equals (k-1) I(X;Y) / (n-1) in expectation).  Coherent Modes: k-means
(best of 8 starts by k-means inertia, not by any score) on the 9 leading nontrivial eigenvectors of a walk, scaled by their
eigenvalues.

Also a 2-D toy (synthetic, ground truth known): four blobs and five maps between two "layers".

Writes site/assets/x/info-defs.data.json.  A few minutes on a laptop:
    uv run --with numpy --with scipy --with pillow python info_defs.py
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.sparse.linalg import svds

ROOT = Path(__file__).parent
OUT = ROOT / 'site/assets/x/info-defs.data.json'
SLICES = ['stem', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'pool', 'logits']
NL, N, K = 12, 2000, 10
R = 20                                   # random partitions in the null


# ---------------------------------------------------------------- information of a joint law
def chi2(j):
    """Chi-squared information of a joint law J (rows x cols, sums to 1): sum J^2/(p q) - 1."""
    p, q = j.sum(1), j.sum(0)
    return float((j ** 2 / p[:, None] / q[None, :]).sum() - 1)


def shannon(j):
    p, q = j.sum(1), j.sum(0)
    m = j > 0
    return float((j[m] * np.log(j[m] / (p[:, None] * q[None, :])[m])).sum())


def both(j):
    return {'chi2': chi2(j), 'shannon': shannon(j)}


def ind(a, k=None):
    """n x k indicator of a labelling."""
    k = k or int(a.max()) + 1
    e = np.zeros((len(a), k))
    e[np.arange(len(a)), a] = 1
    return e[:, e.sum(0) > 0]


def game(q, a, b):
    """The four scores of the transition game with joint Q/n, B = a (rows), C = b (columns)."""
    n = q.shape[0]
    ea, eb = ind(a), ind(b)
    qb = q @ eb / n                    # joint of (X, C(Y))
    return {'trans': both(ea.T @ qb), 'half_r': both(qb), 'half': both(ea.T @ q / n)}


def target(pt, lab, a):
    """I(B(X); class(Z)), X = t steps from Z: joint (B(X), class) = E_B^T P^T E_lab / n."""
    n = pt.shape[0]
    jx = pt.T @ ind(lab) / n
    return both(ind(a).T @ jx), jx


# ---------------------------------------------------------------- clusterings
def kmeans(phi, k, seed, starts=8):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        c, l_ = kmeans2(phi, k, minit='++', seed=int(rng.integers(1 << 30)))
        if len(np.unique(l_)) < k:
            continue
        inertia = float(((phi - c[l_]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, l_)
    return relabel(best[1])


def relabel(a):
    """Labels 0..k-1 in order of first appearance (so that saved labellings compare)."""
    _, first, inv = np.unique(a, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    return order[inv]


def coherent_modes(w, k, seed):
    ev, evec = np.linalg.eigh(w)
    o = np.argsort(-ev)
    return kmeans(evec[:, o[1:k]] * ev[o[1:k]], k, seed)


def balanced_random(n, k, rng):
    return rng.permutation(np.arange(n) % k)


# ---------------------------------------------------------------- futures and the k-means on them
def lloyd(q, a, it=200):
    """Lloyd iterations on the rows of Q (exact chi-squared objective: squared distance between futures)."""
    sq = (q ** 2).sum(1)
    for _ in range(it):
        e = ind(a)
        c = (e.T @ q) / e.sum(0)[:, None]
        b = (sq[:, None] - 2 * q @ c.T + (c ** 2).sum(1)[None]).argmin(1)
        if (b == a).all():
            break
        a = relabel(b)
    return a


def futures_kmeans(j, k, seed):
    """k-means on the futures: the rows of M = J / sqrt(p q^T) (= Q itself when both marginals are uniform), whose squared
    distances are chi-squared distances between the laws of the future. Spectral start (k-means on sigma_r u_r(x), r = 1..k-1,
    the leading nontrivial singular vectors of M), then Lloyd on the full rows. X is uniform, so every row weighs the same.
    Returns labels and the chi-squared bound sum_{r=1}^{k-1} sigma_r^2."""
    q = j / np.sqrt(np.outer(j.sum(1), j.sum(0)))
    if min(q.shape) > 64:
        u, s, _ = svds(q, k=k)
        o = np.argsort(-s)
        u, s = u[:, o], s[o]
    else:
        u, s, _ = np.linalg.svd(q, full_matrices=False)
    assert abs(s[0] - 1) < 1e-6, s[0]
    a = kmeans(u[:, 1:k] * s[1:k], k, seed)
    return lloyd(q, a), float((s[1:k] ** 2).sum())


# ---------------------------------------------------------------- the network
PARTS = {
    'own': "Coherent Modes of layer l: k-means on the 9 leading nontrivial eigenvectors of P_l, scaled by their eigenvalues",
    'pair': "Coherent Modes of layers l and l+1: the same on the average walk (P_l + P_{l+1}) / 2",
    'stem': "the stem's Coherent Modes, used at every layer",
    'logits': "the logits' Coherent Modes, used at every layer",
    'class': 'grouped by class (the 10 CIFAR-10 classes, 200 images each)',
    'random': 'random groups: one fixed balanced random partition into 10 groups of 200',
    'fut': 'k-means on the futures: spectral start (k-means on f_r v_r), then Lloyd on the rows of Q, i.e. on the chi-squared loss itself',
}
LAZY_T = [0, 0.5, 1, 2, 4, 8, 16, 32]   # steps of the stored (lazy) walk; fractional steps through the eigenvalues
PLAIN_T = [1, 2, 4]                     # steps of the walk without its lazy half-step, W = 2P - I
TARGETS = [3, 9, 27, 81]                # matched scale: per layer, the t at which I(X;Y) of the talk's game equals this


def walks():
    return [np.array(np.load(ROOT / f'data/r20s0b/ops/operators_64000_{si}.npy', mmap_mode='r')[0], dtype=float) for si in range(NL)]


def power(p, t):
    if t == 0:
        return np.eye(len(p))
    out, cur = None, p
    while t:
        if t & 1:
            out = cur if out is None else out @ cur
        t >>= 1
        if t:
            cur = cur @ cur
    return out


def spec_w(v, a):
    """||Pi_B v_r||^2 for every eigenvector v_r: the talk's score at any scale is sum_r f(lambda_r)^2 w_r - 1."""
    e = ind(a)
    return ((e.T @ v) ** 2 / e.sum(0)[:, None]).sum(0)


def fut_sym(v, f, q, k, seed):
    """k-means on the futures for a symmetric Q = V diag(f) V^T: spectral start on the k-1 largest |f| after the top, then
    Lloyd on the rows of Q.  Returns labels and the bound."""
    o = np.argsort(-f ** 2)
    a = kmeans(v[:, o[1:k]] * f[o[1:k]], k, seed)
    return lloyd(q, a), float((f[o[1:k]] ** 2).sum())


def network():
    t0 = time.time()
    P = walks()
    lab = np.load(ROOT / 'data/r20s0b/probe.npz')['labels'].astype(int)
    for p in P:
        assert abs(p - p.T).max() < 1e-9 and abs(p.sum(1) - 1).max() < 1e-9
    eig = []
    for p in P:
        ev, v = np.linalg.eigh(p)
        o = np.argsort(-ev)
        eig.append((ev[o], v[:, o]))
    assert min(e[0].min() for e in eig) > -1e-9                      # lazy: every eigenvalue in [0, 1]
    cm = [kmeans(v[:, 1:K] * ev[1:K], K, 100 + l) for l, (ev, v) in enumerate(eig)]
    pair = [coherent_modes((P[l] + P[l + 1]) / 2, K, 200 + l) for l in range(NL - 1)]
    rng = np.random.default_rng(0)
    rnd = balanced_random(N, K, rng)
    nulls = [balanced_random(N, K, rng) for _ in range(R)]
    eclass = ind(lab)
    print(f'clusterings {time.time() - t0:.0f}s', flush=True)

    def parts_at(l):
        d = {'own': cm[l], 'stem': cm[0], 'logits': cm[-1], 'class': lab, 'random': rnd}
        if l < NL - 1:
            d['pair'] = pair[l]
        return d

    checks = []
    # ---- (a) the talk's game, X = the image, Y = t steps from it at layer l: Q = P_l^t; every scale through the eigenvalues
    inst = {}
    for walk, ts in (('lazy', LAZY_T), ('plain', PLAIN_T)):
        for t in ts:
            key = f'{walk}:{t:g}'
            inst[key] = []
            for l, (ev, v) in enumerate(eig):
                f = (ev if walk == 'lazy' else 2 * ev - 1) ** t
                tot = float((f ** 2).sum() - 1)
                row = {'total': tot, 'chi2': {}, 'shannon': {}}
                for nm, a in parts_at(l).items():
                    row['chi2'][nm] = float((f ** 2 * spec_w(v, a)).sum() - 1)
                row['null'] = float(np.mean([(f ** 2 * spec_w(v, a)).sum() - 1 for a in nulls]))
                row['null_formula'] = (K - 1) * tot / (N - 1)      # E over balanced random partitions, exact
                if t and float(t).is_integer():
                    q = power(P[l] if walk == 'lazy' else 2 * P[l] - np.eye(N), int(t))
                    row['diag'] = float(np.diag(q).mean())
                    a, row['bound'] = fut_sym(v, f, q, K, 7)
                    row['chi2']['fut'] = chi2(ind(a).T @ q / N)
                    if walk == 'lazy' and t in (1, 2, 4) or walk == 'plain' and t == 1:
                        row['shannon'] = {nm: shannon(ind(a_).T @ q / N) for nm, a_ in {**parts_at(l), 'fut': a}.items()}
                        row['shannon_total'] = shannon(q / N)
                        row['shannon_null'] = float(np.mean([shannon(ind(a_).T @ q / N) for a_ in nulls]))
                        if walk == 'lazy' and t == 1:   # the spectral route agrees with the dense one
                            for nm, a_ in parts_at(l).items():
                                checks.append(dict(what='spectral = dense', l=l, part=nm, spec=row['chi2'][nm], dense=chi2(ind(a_).T @ q / N)))
                                assert abs(checks[-1]['spec'] - checks[-1]['dense']) < 1e-6 * max(1, checks[-1]['dense'])
                inst[key].append(row)
        print(f'{walk} scales done {time.time() - t0:.0f}s', flush=True)

    # ---- matched scale: per layer the (lazy, fractional) t with I(X;Y) = target, then every partition at that t
    matched = {}
    for target in TARGETS:
        rows = []
        for l, (ev, v) in enumerate(eig):
            lo, hi = 1e-3, 1e4
            for _ in range(200):
                mid = np.sqrt(lo * hi)
                lo, hi = (mid, hi) if (ev ** (2 * mid)).sum() - 1 > target else (lo, mid)
            t = float(np.sqrt(lo * hi))
            f = ev ** t
            q = (v * f) @ v.T
            a, bound = fut_sym(v, f, q, K, 7)
            row = {'t': t, 'total': float((f ** 2).sum() - 1), 'bound': bound,
                   'chi2': {nm: float((f ** 2 * spec_w(v, a_)).sum() - 1) for nm, a_ in {**parts_at(l), 'fut': a}.items()},
                   'null': float(np.mean([(f ** 2 * spec_w(v, a_)).sum() - 1 for a_ in nulls]))}
            rows.append(row)
        matched[str(target)] = rows
    print(f'matched done {time.time() - t0:.0f}s', flush=True)

    # ---- layer by layer at the stored scale (lazy t = 1).  noisy: X_l, X_m independent reads of the same image, Q = P_l P_m.
    #      exact: X = the image, Y a read of layer m, Q = P_m.  Partition made at layer l, scored against layer m.
    P2 = [p @ p for p in P]
    tot = {'chi2': np.zeros((NL, NL)), 'shannon': np.zeros((NL, NL))}
    for l in range(NL):
        for m in range(l, NL):
            q = P[l] @ P[m]
            c = float((P2[l] * P2[m]).sum() - 1)                   # ||P_l P_m||^2 - 1 = tr(P_l^2 P_m^2) - 1
            assert abs(c - chi2(q / N)) < 1e-6 * c
            s = shannon(q / N)
            tot['chi2'][l, m] = tot['chi2'][m, l] = c
            tot['shannon'][l, m] = tot['shannon'][m, l] = s
            if m == l + 1:   # the identity and the commutator bound, on the dense Q
                for nm in ('own', 'class', 'pair', 'random'):
                    a = parts_at(l)[nm]
                    b = cm[m] if nm == 'own' else a
                    ea, eb = ind(a), ind(b)
                    pi = ea @ np.diag(1 / ea.sum(0)) @ ea.T
                    pic = eb @ np.diag(1 / eb.sum(0)) @ eb.T
                    loss = c - chi2(ea.T @ q / N)
                    resid = float(((q - pi @ q) ** 2).sum())
                    meanrow = float((N * ((q - pi @ q) ** 2).sum(1)).mean())
                    comm = chi2(q @ eb / N) - chi2(ea.T @ q @ eb / N)
                    comm_op = float((((np.eye(N) - pi) @ q @ pic) ** 2).sum())
                    checks.append(dict(what='identity', l=l, m=m, part=nm, loss=loss, resid=resid, meanrow=meanrow, comm=comm, comm_op=comm_op))
                    assert abs(loss - resid) < 1e-6 * max(1, loss) and abs(resid - meanrow) < 1e-6 * max(1, resid)
                    assert abs(comm - comm_op) < 1e-6 * max(1, comm) and comm <= loss + 1e-9
    print(f'pair totals done {time.time() - t0:.0f}s', flush=True)
    one = {'noisy': {}, 'exact': {}}
    clo, clo_own = {}, {}
    names = ['own', 'pair', 'stem', 'logits', 'class', 'random']
    for nm in names:
        for kind in one:
            one[kind][nm] = {'chi2': [[None] * NL for _ in range(NL)], 'shannon': [[None] * NL for _ in range(NL)]}
        clo[nm] = {d: [[None] * NL for _ in range(NL)] for d in ('half', 'two', 'half_s', 'two_s')}
    for l in range(NL):
        for nm, a in parts_at(l).items():
            ea = ind(a)
            ep = ea.T @ P[l]                                        # k x n
            for m in range(NL):
                for kind, j in (('noisy', ep @ P[m] / N), ('exact', ea.T @ P[m] / N)):
                    one[kind][nm]['chi2'][l][m] = chi2(j)
                    one[kind][nm]['shannon'][l][m] = shannon(j)
                pc = P[m] @ ea                                      # C = B, the same labelling, read at layer m
                half, two = P[l] @ pc / N, ep @ pc / N
                c_ = clo[nm]
                c_['half'][l][m], c_['two'][l][m] = chi2(half), chi2(two)
                c_['half_s'][l][m], c_['two_s'][l][m] = shannon(half), shannon(two)
    for d in ('half', 'two', 'half_s', 'two_s'):
        clo_own[d] = [[None] * NL for _ in range(NL)]
    for l in range(NL):
        ea = ind(cm[l])
        for m in range(NL):
            pc = P[m] @ ind(cm[m])                                  # B = CM(l), C = CM(m)
            half, two = P[l] @ pc / N, ea.T @ P[l] @ pc / N
            clo_own['half'][l][m], clo_own['two'][l][m] = chi2(half), chi2(two)
            clo_own['half_s'][l][m], clo_own['two_s'][l][m] = shannon(half), shannon(two)
    null_noisy = np.zeros((NL, NL))
    for a in nulls:
        ea = ind(a)
        for l in range(NL):
            ep = ea.T @ P[l]
            for m in range(NL):
                null_noisy[l, m] += chi2(ep @ P[m] / N) / R
    # the class of the image as the relevance variable: I(B(X_l); class), I(X_l; class)
    cls = {'total': [], 'total_s': []} | {nm: [] for nm in names} | {nm + '_s': [] for nm in names}
    for l in range(NL):
        jx = P[l] @ eclass / N
        cls['total'].append(chi2(jx))
        cls['total_s'].append(shannon(jx))
        for nm in names:
            a = parts_at(l).get(nm)
            cls[nm].append(None if a is None else chi2(ind(a).T @ jx))
            cls[nm + '_s'].append(None if a is None else shannon(ind(a).T @ jx))
    print(f'matrices done {time.time() - t0:.0f}s', flush=True)

    # ---- the step l -> l+1 with both reads noisy: k-means on its futures (svds of Q = P_l P_{l+1}), and dynamical noise to the logits
    step = []
    suffix = [None] * NL                                            # suffix[l] = P_{l+1} ... P_L
    suffix[NL - 2] = P[NL - 1]
    for l in range(NL - 3, -1, -1):
        suffix[l] = P[l + 1] @ suffix[l + 1]
    for l in range(NL - 1):
        q = P[l] @ P[l + 1]
        a, bound = futures_kmeans(q / N, K, 7)
        dq = suffix[l]
        step.append({'fut': chi2(ind(a).T @ q / N), 'fut_s': shannon(ind(a).T @ q / N), 'bound': bound,
                     'dyn_total': chi2(dq / N), 'dyn_total_s': shannon(dq / N),
                     'dyn': {nm: chi2(ind(a_).T @ dq / N) for nm, a_ in parts_at(l).items()},
                     'dyn_s': {nm: shannon(ind(a_).T @ dq / N) for nm, a_ in parts_at(l).items()}})
    print(f'step done {time.time() - t0:.0f}s', flush=True)
    return dict(slices=SLICES, k=K, r=R, n=N, parts=PARTS, lazy_t=LAZY_T, plain_t=PLAIN_T, targets=TARGETS,
                inst=inst, matched=matched, tot={d: np.round(v_, 10).tolist() for d, v_ in tot.items()}, one=one,
                clo=clo, clo_own=clo_own, null_noisy=null_noisy.tolist(), cls=cls, step=step, checks=checks,
                labels={'class': lab.tolist(), 'random': rnd.tolist(), 'own': [c.tolist() for c in cm],
                        'pair': [c.tolist() for c in pair]},
                sources={f'operators_64000_{si}.npy': sha(ROOT / f'data/r20s0b/ops/operators_64000_{si}.npy') for si in range(NL)}
                | {'probe.npz': sha(ROOT / 'data/r20s0b/probe.npz')})


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- the toy
TOY_N, TOY_NB = 100, 10                  # points per blob, neighbours


def toy_walk(x, k=TOY_NB):
    """Lazy symmetric Sinkhorn walk of a k-NN graph, built as the network's are (binary symmetric k-NN, scaled to doubly
    stochastic, then half a step of staying put)."""
    d = ((x[:, None] - x[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nb = np.argsort(d, 1)[:, :k]
    a = np.zeros_like(d)
    a[np.repeat(np.arange(len(x)), k), nb.ravel()] = 1
    a = np.maximum(a, a.T)
    v = np.ones(len(x))
    for _ in range(5000):
        v_new = np.sqrt(v / (a @ v))
        if abs(v_new - v).max() < 1e-13:
            break
        v = v_new
    s = v[:, None] * a * v[None]
    assert abs(s.sum(1) - 1).max() < 1e-9
    return (np.eye(len(x)) + s) / 2


def heat_png(m, path, px=3):
    """A matrix as a PNG: one colour, opacity rising with sqrt(value / max); transparent background (both themes)."""
    from PIL import Image
    v = np.sqrt(np.clip(m / m.max(), 0, 1))
    rgba = np.zeros(m.shape + (4,), np.uint8)
    rgba[..., :3] = (59, 130, 196)
    rgba[..., 3] = np.round(255 * v).astype(np.uint8)
    Image.fromarray(rgba, 'RGBA').resize((m.shape[1] * px // 2, m.shape[0] * px // 2), Image.NEAREST).save(path, optimize=True)


def toy():
    rng = np.random.default_rng(1)
    ctr = np.array([[-2.5, 2.5], [2.5, 2.5], [-2.5, -2.5], [2.5, -2.5]], float)
    blob = np.repeat(np.arange(4), TOY_N)
    x0 = ctr[blob] + rng.normal(0, 1.0, (4 * TOY_N, 2))
    n = len(x0)
    maps, states, seen = {}, {}, {}
    th = np.deg2rad(30)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    maps['kept'] = x0 @ rot.T
    states['kept'] = seen['kept'] = blob
    x = x0.copy()
    x[blob == 1] -= ctr[1] - ctr[0]                     # cluster B lands on cluster A
    maps['merged'] = x
    states['merged'] = seen['merged'] = np.where(blob == 1, 0, blob)
    x = x0.copy()
    left = (blob == 3) & (x0[:, 0] < ctr[3, 0])
    x[left] += [-1.5, -2.5]
    x[(blob == 3) & ~left] += [1.5, -2.5]
    maps['split'] = x
    states['split'] = seen['split'] = np.where(left, 4, blob)
    x = x0.copy()
    for b in range(4):
        i = np.where(blob == b)[0]
        x[i] = x0[rng.permutation(i)]
    maps['shuffled within'] = x
    states['shuffled within'] = seen['shuffled within'] = blob
    perm = rng.permutation(n)
    maps['scrambled'] = x0[perm]
    seen['scrambled'] = blob[perm]                         # the cluster whose place each point now occupies
    states['scrambled'] = None                             # every image has its own future
    rnd = balanced_random(n, 4, rng)
    nulls = [balanced_random(n, 4, rng) for _ in range(R)]
    order = np.lexsort((x0[:, 0], blob))                   # rows and columns of the pictures: by cluster, then left to right
    p0 = toy_walk(x0)
    rows, pics = [], {}
    figdir = ROOT / 'site/assets/fig/info-defs'
    figdir.mkdir(parents=True, exist_ok=True)
    for name, x1 in maps.items():
        p1 = toy_walk(x1)
        parts = {'blobs': blob, 'random': rnd}
        if states[name] is not None:
            parts['states'] = relabel(states[name])
        for walk, t in (('lazy', 1), ('lazy', 2), ('lazy', 4), ('lazy', 8), ('plain', 1), ('plain', 2)):
            w0, w1 = (p0, p1) if walk == 'lazy' else (2 * p0 - np.eye(n), 2 * p1 - np.eye(n))
            a0, a1 = np.linalg.matrix_power(w0, t), np.linalg.matrix_power(w1, t)
            q = a0 @ a1
            parts['fut'] = futures_kmeans(q / n, 4, 11)[0]
            r = {'map': name, 't': t, 'walk': walk, 'total': both(q / n), 'total_same': both(a0 / n), 'parts': {}}
            for nm, a in parts.items():
                ea = ind(a)
                r['parts'][nm] = {'one': both(ea.T @ q / n), 'same': both(ea.T @ a0 / n), 'k': int(a.max()) + 1}
            eb = ind(relabel(seen[name]))
            ea = ind(blob)
            r['blobs_seen'] = {'two': both(ea.T @ q @ eb / n), 'half_r': both(q @ eb / n), 'k_seen': eb.shape[1]}
            r['blobs_blobs'] = {'two': both(ea.T @ q @ ea / n), 'half_r': both(q @ ea / n)}   # C = B: the same images, read at m
            ns = [both(ind(a).T @ q / n) for a in nulls]
            r['null'] = {d: float(np.mean([x_[d] for x_ in ns])) for d in ('chi2', 'shannon')}
            rows.append(r)
            if t == 1 and walk == 'lazy':
                for nm, m in (('q', q), ('mean', ind(blob) @ np.diag(1 / ind(blob).sum(0)) @ ind(blob).T @ q)):
                    fn = f"toy_{name.replace(' ', '_')}_{nm}.png"
                    heat_png(m[np.ix_(order, order)], figdir / fn)
                    pics[f'{name}/{nm}'] = f'assets/fig/info-defs/{fn}'
                print(f"toy {name:18s} I(X;Y) {r['total']['chi2']:.2f} " + '  '.join(
                    f"{nm}: one {v['one']['chi2']:.2f} same {v['same']['chi2']:.2f}" for nm, v in r['parts'].items())
                      + f"  | blobs->seen two {r['blobs_seen']['two']['chi2']:.2f} comm {r['blobs_seen']['half_r']['chi2'] - r['blobs_seen']['two']['chi2']:.2f}")
    return dict(n_per_blob=TOY_N, neighbours=TOY_NB, x0=np.round(x0, 3).tolist(), blob=blob.tolist(),
                maps={k: np.round(v, 3).tolist() for k, v in maps.items()}, seen={k: relabel(v).tolist() for k, v in seen.items()},
                states={k: (None if v is None else relabel(v).tolist()) for k, v in states.items()},
                random=rnd.tolist(), order=order.tolist(), pics=pics, rows=rows)


def main():
    tz = toy()
    net = network()
    OUT.write_text(json.dumps({'what': __doc__, 'toy': tz, 'net': net}, separators=(',', ':')))
    print('wrote', OUT, f'{OUT.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
