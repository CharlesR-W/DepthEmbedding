# Which functions of the images persist through depth?

**The two papers solve different problems.** Coifman, Marshall and Steinerberger find one function on the images. Trower, Djurdjevac Conrad and Klus couple a different function at each layer using one-step transfers. Only with two views does their general construction reduce directly to an endpoint SVD.

**I would implement two versions of the same experiment.** Draw a random path using the layer walks. If every recorded layer is a measurement in its own right, maximize the **mean correlation** of its scores with those at other layers (#1). If the question is **where a persistent signal can be found**, maximize the variance of the sum of the scores under one total variance budget (#2). The second version is the one to use for a strictly spectral embedding. It takes one eigensolve and can initialize the first.

Equal variance **per coordinate** belongs to the first question. Equal **total mass per layer** is a separate convention (#3). A network can have a very informative late representation. None of these objectives measures how much computation the network did there.

## I. One notation for all the variants

Write $i=0,\ldots,L-1$ for layers. $M_i=(I+P_i)/2$, $H_i=(I-M_i)/c_i$, and $S_i=M_i^{1/2}$ is the positive semidefinite square root. Native units mean $c_i=1$. All image functions live in $\mathbf1^\perp$. A frame $F$ stacks $N\times K$ matrices $F_i$ whose rows are the coordinates of the images. Define

$$
G_i=F_i^\top F_i,\quad m_i=\operatorname{tr}(G_i)/K,\quad
a_i=\operatorname{tr}(F_i^\top H_i F_i),\quad
A=\sum_i a_i,\qquad B=\sum_{i=0}^{L-2}\|F_{i+1}-F_i\|_F^2.
$$

A **global frame** satisfies $\sum_i G_i=I_K$, so $\sum_i m_i=1$. Equal mass adds $m_i=1/L$. A **local frame** requires the stronger $G_i=I_K/L$ for every $i$. Write $X_i=\sqrt L F_i$ when using unit local variance. These conditions are invariant under one common rotation of the coordinates.

For $i<j$, set $R_{ij}=S_i M_{i+1}\cdots M_{j-1}S_j$, with an empty middle product equal to $I$. For a set of layer pairs $E$, define

$$
J_E(F)=\frac{L}{K\,|E|}\sum_{(i,j)\in E}
\operatorname{tr}(F_i^\top R_{ij}F_j)
=\frac{1}{K}\operatorname{tr}(F^\top C_E F).
$$

$C_E$ has zero diagonal blocks, upper blocks $L R_{ij}/(2|E|)$ on the chosen pairs, and their transposes below. With all pairs, the factor is $1/(L-1)$. With consecutive pairs it is $L/[2(L-1)]$. The factor makes $J_E$ the **mean of the $K$ correlations over the chosen pairs** for a local frame. For a global frame, the same formula scores covariances.

| Construction | Unknowns and objective | Constraint | Chosen | Determined by the problem |
|---|---|---|---|---|
| Coifman–Marshall–Steinerberger, extended to $K$ | One $U$ minimizes $\max_i \operatorname{tr}(U^\top H_i U)$ | $U^\top U=I$ | Layer units | Weights and one common subspace, subject to the gap test in IV |
| Existing identity links | $F$ minimizes $A+tB$ | Global | $c_i$ and $t$ | Joint subspace |
| Trower–Djurdjevac Conrad–Klus | $f$ maximizes $\sum_i\operatorname{tr}(f_i^\top M_i f_{i+1})$ | $\sum_i d_i f_i^\top f_i=I$, $d=(1,2,\ldots,2,1)$ | Consecutive pairs, departure walk, shared multiplier | Generalized eigenvectors, $F_i=\sqrt{d_i}f_i$ |
| **1. Correlation** | $F$ maximizes $J_E$ | Local | Walk process and pairs | Joint frames, separate matrix multipliers |
| **2. Variance** | $F$ maximizes $J_E$ | Global | Same process and pairs, one budget | Modes and layer masses |
| **3a. Mass adversary** | $F$ maximizes $J_E$ or minimizes $A+tB$ | Global and equal mass | Target masses, base operator | One scalar potential per layer |
| **3b. Roughness adversary** | $F$ minimizes $L\max_i a_i+tB$ | Global | Units and $t$ | Layer weights |
| **4. Relative loss** | $F$ minimizes the worse fractional loss in $A,B$ | Global | Units and equal treatment of fractional losses | Supporting coupling $t$ |
| **5. Fastest mixing** | Choose spatial and depth jump rates to maximize the full spectral gap, then take the lowest image modes | Unit exit-rate budget, global frame | Allowed jumps, budget, mixing criterion | Both sets of rates |
| **6. Endpoint prediction** | Maximize $\lVert TX_0\rVert_F^2$ for ordered product $T$ | $X_0^\top X_0=I$, exact propagation | Endpoints and step convention | Initial subspace and every intermediate score |

## II. What the layer masses say

**A large $m_i$ means that a variational problem spent variance there.** To see why, put $U_i=F_i/\|F_i\|_F$ on nonzero slices. Then

$$
J_E=\frac{L}{|E|}\sum_{(i,j)\in E}\sqrt{m_i m_j}\,
\underbrace{\operatorname{tr}(U_i^\top R_{ij}U_j)}_{\text{normalized cross-covariance}}.
$$

A global solution can improve its score by concentrating on a segment with high correlations. The signal depends on the walks, yet the incentive to concentrate comes from the global budget. For $K>1$ global orthogonality also couples the directions and amplitudes. For identity links, $a_i=K m_i\,\operatorname{tr}(U_i^\top H_iU_i)$, so cheap directions can carry more mass for the same roughness.

**Control.** Repeat one walk at every layer. In an image direction of eigenvalue $0<r<1$, the all-pairs operator is proportional to $[r^{|i-j|}]-I$. Its row sums vary near the ends. With $L=10$, $r=0.8$, the leading mode puts **6.22%** on each end and **12.80%** on each middle layer. No representation changed. For the degree-normalized adjacent problem the leading amplitude in that direction is constant in $f$, hence proportional to $d_i$ in squared mass. A late vs early asymmetry in a time-symmetric construction depends on the ordered walks, but its magnitude still depends on the chosen objective.

### A. One real check

One CIFAR-10 ResNet-20, `c10-s0`, first ten layers only, $N=2000$, $K=16$. I used the archived float32 cosine Grams converted to float64, the union 15-nearest-neighbor graph, its $10^{-6}$ floor and symmetric Sinkhorn scaling. No labels entered. Each entry is **$100m_i$**, the percentage of the whole frame's squared norm on that layer. For the degree row I use the global coordinates $\sqrt{d_i}f_i$.

| Operator | stem | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 | b9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All pairs, global | 4.98 | 7.38 | 10.01 | 12.01 | 13.12 | 13.30 | 12.61 | 11.06 | 8.97 | 6.55 |
| Adjacent $S_iS_{i+1}$, global | 1.67 | 5.55 | 9.65 | 12.76 | 14.75 | 15.90 | 15.78 | 13.31 | 8.15 | 2.48 |
| Same adjacent links, degree norm | 5.97 | 10.92 | 8.83 | 7.06 | 6.44 | 7.43 | 10.18 | 14.36 | 18.59 | 10.22 |
| Native $A+tB$, $t=0.13385$ | 14.25 | 7.06 | 3.70 | 3.63 | 4.78 | 5.11 | 4.54 | 5.37 | 12.80 | 38.75 |
| Same $t$, roughness adversary | 12.72 | 7.42 | 6.51 | 7.09 | 7.40 | 7.38 | 7.17 | 7.13 | 7.80 | 29.38 |
| Native $A+tB$, $t=0.70039$ | 11.18 | 9.29 | 7.37 | 5.97 | 5.45 | 6.08 | 8.00 | 11.32 | 15.52 | 19.83 |
| Same $t$, roughness adversary | 12.17 | 9.50 | 8.51 | 8.17 | 7.87 | 7.96 | 8.52 | 9.95 | 11.54 | 15.82 |
| Relative $A+tB$, $t=6.40666$ | 13.69 | 12.56 | 10.91 | 9.35 | 8.45 | 8.20 | 8.41 | 8.89 | 9.47 | 10.08 |
| Same $t$, roughness adversary | 11.21 | 10.62 | 10.01 | 9.25 | 9.21 | 9.44 | 9.69 | 9.97 | 10.18 | 10.41 |
| Mass adversary, all three tests below | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| Local frames, either pair set | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |

The first $t$ is #4's native solution. The other two are the temporal crossings, respectively native and with $c_i$ the mean of the first eight nontrivial layer eigenvalues. Comparing the two adjacent rows isolates the effect of the norm. For roughness, every fitted weight was positive. The largest minus smallest $a_i$, divided by their mean, was below $6\times10^{-6}$ in all three fits. That still allowed 29.38% on b9 in the first fit.

In a separate check with **all 12 layers and $K=8$**, b9, pooling and logits together held 23.95% under all pairs, 69.40% under adjacent square-root links with degree norm, and 95.57% under #4 in native units. Both the layer set and rank changed, so these figures do not isolate the effect of adding the classifier.

**Does the mass dual have a gap?** Numerically yes in these examples. The gap is between modes 16 and 17 of the shifted operator, in its own units. The last column measures the number of strong coordinate directions at a layer by $r_i=(\operatorname{tr}G_i)^2/\operatorname{tr}(G_i^2)$. It is 1 for a single direction and 16 for 16 equally strong ones.

| Equal-mass objective | Cutoff gap | Max $\lvert m_i-0.1\rvert$ | Range of $r_i$ |
|---|---:|---:|---:|
| All pairs | 0.008876 | $6.2\times10^{-8}$ | 13.68–15.98 |
| Adjacent, uniform norm | 0.003146 | $5.6\times10^{-8}$ | 7.46–12.53 |
| Native $A+0.13385437B$ | 0.002891 | $5.9\times10^{-8}$ | 4.95–7.36 |

**How much do the constraints change the fitted space?** Each row uses one fixed $C_E$. The global and mass-constrained optima are upper bounds on the local optimum. The polar iteration gives a feasible lower bound. Overlap with the local fit is $\|F^\top F_{\rm local}\|_F^2/K$, the mean squared cosine of the principal angles of the two stacked spaces.

| Pairs | Global $J_E$ | Equal mass $J_E$ | Local $J_E$ achieved | Global vs local overlap | Equal mass vs local overlap |
|---|---:|---:|---:|---:|---:|
| All | 0.511640 | 0.500769 | 0.497120 | 0.962 | 0.981 |
| Adjacent | 0.877895 | 0.834780 | 0.809884 | 0.678 | 0.672 |

On this example the all-pairs eigensolve recovers much of the space found with full standardization. For adjacent links, imposing equal mass hardly closes the discrepancy. Compare scores within a row since long lags usually have lower correlations.

### B. What remains visible when variance is fixed?

For local frames, measure the fitted correlation $q_i=\operatorname{tr}(X_i^\top S_i S_{i+1}X_{i+1})/K$ and the **same-image coordinate change** $\delta_i=\|X_{i+1}-X_i\|_F^2/(2K)$. They answer different questions. The latter compares the same image before and after the layer, without any random walk or separate rotation. Here are the nine links, starting at the stem.

| Local fit | stem→1 | 1→2 | 2→3 | 3→4 | 4→5 | 5→6 | 6→7 | 7→8 | 8→9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All pairs, $q_i$ | .747 | .759 | .794 | .816 | .820 | .821 | .816 | .813 | .792 |
| All pairs, $\delta_i$ | .008 | .006 | .005 | .003 | .003 | .003 | .003 | .004 | .007 |
| Adjacent, $q_i$ | .803 | .783 | .791 | .804 | .810 | .812 | .814 | .830 | .842 |
| Adjacent, $\delta_i$ | .004 | .018 | .022 | .020 | .017 | .016 | .017 | .014 | .004 |

The all-pairs fit changes very little between neighbors. A long-lived feature is rewarded repeatedly. The adjacent fit can follow a feature that only exists for part of the path. Which to prefer depends on the time span of the question. The scalar potentials in #3 measure the marginal value of allowing extra mass. The original mass profile and the amount learned cannot be inferred from these prices alone.

## III. Six constructions, ranked by their justification for a joint embedding

I rank a direct statement about the scores of images across layers above a calibration criterion for an auxiliary graph. The first two have equally explicit probability models. The order reflects a preference for comparing measurements at every layer. I would reverse them for finding *where* a persistent signal is available.

### 1. Maximize correlations of observations along a walk

**Question.** Which $K$ standardized scores, chosen separately at each layer, predict one another best on average? Maximize $J_E$ over local frames. Choose all pairs if asking about two distinct uniformly sampled layers. Choose adjacent pairs if asking about one typical step. Both rules are defensible. The walks alone cannot decide which pair to sample.

For one coordinate, standardizing the score at each layer simply writes Pearson correlation as a covariance. Equal mass and local standardization then coincide. For $K>1$, local orthogonality is an extra choice to avoid counting the same direction repeatedly. Equal trace alone does not standardize each score.

**Why these transfer matrices? Proved here for the given lazy walks.** Start with a uniform image. At layer $i$, from image $a$, sample $b$ using $P_i(a,b)$, record the unordered edge $e=\{a,b\}$, and pass a uniformly chosen endpoint to the next layer. The next image follows $M_i$. This is an artificial probe of changing neighborhoods. The network itself preserves image identity.

For loopless symmetric $P_i$, the edge law is $\pi_i(e)=2P_i(a,b)/N$. Represent a score $g(e)$ by the vector $z(e)=\sqrt{\pi_i(e)}g(e)$, so its squared norm is its second moment. The matrix taking normalized vertex scores to conditional means on edges is

$$
D_i[e,a]=D_i[e,b]=\sqrt{P_i(a,b)/2},\qquad
D_i^\top D_i=M_i.
$$

All other entries vanish. Write $D_i=U_i S_i$ by polar decomposition. For a column $x$ of $X_i$, use $z=U_i x$. It has mean zero and variance one since $U_i$ is isometric and sends the normalized constant to $\sqrt{\pi_i}$. Conditioning on the intervening vertices gives the cross-moment matrix on edge scores $D_i M_{i+1}\cdots M_{j-1}D_j^\top$. Compressing by $U_i^\top,U_j$ gives exactly $R_{ij}$.

**Which coordinates to plot?** $X_i$ describes edge observations in an isometric image basis. Their conditional means given the image are $S_i X_i$ in normalized coordinates. The tables use the first readout. The second can lose variance even with local standardization. The walks here are positive definite. With singular walks restrict the isometries to their support.

This also explains a subtlety in calling $Q_i=S_{i+1}S_i$ a Markov transfer. Its row and column sums are one, but **entries can be negative**. Take $P_0$ as two disjoint four-cycle walks and $P_1$ as the matching between corresponding vertices of the cycles. Then $S_1=M_1$ and $Q_0$ between opposite vertices of one cycle is $(1-\sqrt2)/8$. Mixing a small amount of the complete loopless walk into both $P_i$ preserves the sign by continuity. [Froyland, §4.2](https://arxiv.org/pdf/1210.7418) uses stochastic smoothing before and after transport. The edge construction above justifies these particular square roots without assuming stochastic roots.

**Algorithm and status.** With the other layers fixed, the exact maximizing update is the orthogonal polar factor

$$
X_i\gets\operatorname{polar}\left(\sum_{j:\{i,j\}\in E}R_{ij}X_j\right),\qquad R_{ji}=R_{ij}^\top .
$$

Indeed, an SVD of the argument reduces the linear maximization to summing its singular values. Complete a deficient factor within the centered space if necessary. Sweep sequentially. The objective increases weakly and is bounded. Global convergence is unproved. Normalizing the slices of a global eigenvector alone need not even yield a stationary point.

For a global bound, set $Z=FF^\top$, impose $Z\succeq0$, $\operatorname{tr}Z_{ii}=K/L$, $Z_{ii}\preceq I/L$, and drop $\operatorname{rank}Z=K$. The rank constraint would make this exact. [Won, Zhou and Lange, Proposition 3.2 and Theorem 3.1](https://arxiv.org/pdf/1811.03521) give this SDP and a sufficient certificate for a stationary point. The mass dual in #3 is a cheaper, generally weaker bound. **The path SDP can fail for $K=1$ with just four layers** (IV.B). This rules out one exact algorithm. It leaves the complexity of the special path problem open here.

**Cost and decision.** Implement with #2 as initialization. Use two passes over the path per sweep, caching the contribution of the as-yet unchanged side. With $Y_i=S_i X_i$, an update with argument $S_i V$ gives $Y_i=M_i V(V^\top M_i V)^{-1/2}$ at full rank. Each sweep costs $O(L(K\,s+NK^2+K^3))$ where $s$ is one walk matvec. For these graphs $s=O(Nk_{\rm nn})$ using sparse edges plus the rank-one Sinkhorn floor and a diagonal correction. A dense walk costs $O(N^2)$. I started the reported local fits from #3 with each slice orthonormalized, then used 140 and 350 alternating-direction sweeps respectively. Local standardization can amplify weak directions. It also rules out losing a coordinate entirely at a merger.

### 2. Maximize the variance of an aggregate score

**Question.** Given one total variance budget, which layer scores have the most variable sum along the same walk? For all pairs, with centered edge observables in the basis above and coefficients $F_i$, the sum of the $K$ variances of their sums is exactly

$$
K+K(L-1)J_E(F).
$$

This follows by expanding the variance. For a global frame, the top $K$ eigenvectors of $C_E$ maximize it by Ky Fan. The selected layer amplitudes are part of this statistic. For adjacent pairs the objective instead sums one-step covariances. Neither criterion requires that the scores individually have unit variance.

**What the original paper relaxes.** [Trower, Djurdjevac Conrad and Klus, equations (2)–(4)](https://arxiv.org/pdf/2407.12864) assume a common rescaled multiplier. Their resulting eigenproblem optimizes summed adjacent covariances under one degree-weighted norm. Their cross-block $M_i$ describes a departure walk and leaves $M_{L-1}$ unused. [Blašković et al., §3, equations (6)–(9)](https://arxiv.org/pdf/2606.27850) allow general lagged pairs and weights and likewise assume a common multiplier. The uniformly sampled pairs and the edge observation above are choices here.

For the proposed adjacent $Q_i$ and degree-normalized $f$, the claimed identity is exact. Expanding squares gives, for each link,

$$
\|f_i\|^2+\|f_{i+1}\|^2-2f_{i+1}^\top Q_i f_i
=f_i^\top(I-M_i)f_i+f_{i+1}^\top(I-M_{i+1})f_{i+1}
+\|S_i f_i-S_{i+1}f_{i+1}\|^2.
$$

Summing for a degree-unit eigenfunction yields $1-\lambda$. One step per recorded layer sets the scale. Changing the laziness or inserting copies of a layer changes the question.

**A stochastic operator directly on images.** For all pairs set $S=\operatorname{diag}(S_i)$ and $y=S f$. Then $P=S C_E S^{-1}$ is a Markov matrix. From layer $i$ choose a different layer $j$ uniformly and walk once at each layer from $i$ up to, but excluding, $j$, in either direction. For $j>i$ the block is $M_i\cdots M_{j-1}/(L-1)$, and for $j<i$ the order descends. This follows by canceling the last square root. $P$ need not be symmetric, but it is similar to a symmetric matrix. This walk is another way to compute or interpret the conditional-mean readout. For adjacent links with degree norm its equation is $\lambda d_i y_i=M_i(y_{i-1}+y_{i+1})$.

**Cost and decision.** Implement. All pairs cost $O(Ls)$ per Krylov matvec, the same order as adjacent links. Set $u_0=v_{L-1}=0$ and use

$$
u_i=y_{i-1}+M_{i-1}u_{i-1},\qquad
v_i=y_{i+1}+M_{i+1}v_{i+1},\qquad
(Py)_i=M_i(u_i+v_i)/(L-1).
$$

For a potential $\mu_i$ from #3 use $P+\operatorname{diag}(\mu_i I)$. Recover $z_i=(u_i+v_i)/[(L-1)(\lambda-\mu_i)]$ when the denominator is nonzero. Then $y_i=M_i z_i$, $f_i=S_i z_i$, and the slice Gram across columns is $Z_i^\top Y_i$. Normalize in this metric before measuring $m_i$. With a tiny denominator use the symmetric solve. Only the final display of $f_i$ needs roots in the first implementation. A dense $24000^2$ matrix would occupy about 4.6 GB before solver workspace.

### 3. Ask what a layer constraint costs

**Question.** How much of the best score survives a requirement that every layer be represented? The first adversary below prices variance and the second prices roughness. Both work with the global frame.

**a. Prescribed layer masses. Proved here.** Write $O=-C_E$ or $O=\operatorname{diag}(H_i)+t(D_{\rm path}\otimes I)$. Let $b_i>0$ sum to one, normally $b_i=1/L$. Minimize $\operatorname{tr}(OZ)$ on the Fantope $0\preceq Z\preceq I$, $\operatorname{tr}Z=K$ in the centered space, with $\operatorname{tr}Z_{ii}=K b_i$. The dual is

$$
\max_{\mu}\left[
\sum_{k=1}^K\lambda_k^\uparrow\!\left(O-\operatorname{diag}(\mu_i I)\right)
+K\sum_i b_i\mu_i\right].
$$

The block scalar matrix $Z_{ii}=K b_i I/(N-1)$ with zero off-blocks is strictly feasible when $K b_i<N-1$. Slater gives strong duality and dual attainment. The inner minimization is Ky Fan. Adding a constant to all $\mu_i$ changes nothing, so set their sum to zero. A supergradient is $K(b_i-m_i)$. **A cutoff gap at one dual optimum suffices** because the inner minimizer is then a unique projector. Consequently it meets every trace constraint and solves the original frame problem. At a tie, a fractional minimizer can be essential.

This is standard semidefinite duality for a constrained spectral projector. A close analogue is [Wu et al., §III, Proposition 2](https://arxiv.org/pdf/2003.00873), which fits full diagonal blocks of a density matrix. Here only their traces are specified. For $K>1$ this relaxation can put most of a layer's mass in a single coordinate. In #1's SDP each local eigenvalue is capped at $1/L$. That cap also implies $Z\preceq I$ by block Cauchy–Schwarz.

**Interpretation.** For maximized $J_E$, $-\mu$ is a supergradient of the optimal relaxed value as a function of $b$. Transferring a small amount of budget from $i$ to $j$ has first-order value $\mu_i-\mu_j$ when differentiable. The all-pairs fit gave, from stem to b9,

$$
\mu=(.1396,.0550,-.0136,-.0567,-.0770,-.0787,-.0636,-.0291,.0240,.1000).
$$

A positive shift helps a layer that would otherwise receive too little. These prices depend on the other layers and the pair law. To see actual movement use $\delta_i$ in II.B. The choice of $b$ remains an assumption even with all pairs. With identity links $t$ and $c_i$ also remain. A scalar shift changes all image eigenvalues on a layer equally. A unit change rescales their differences.

There is even a Markov interpretation of the fitted prices. Let $h>0$ be the top eigenvector of $(\mathbf1\mathbf1^\top-I)/(L-1)+\operatorname{diag}\mu$ with eigenvalue $\rho$, and $D_h=\operatorname{diag}(h_i I)$. Then $D_h^{-1}(P+\operatorname{diag}(\mu_i I)-\rho I)D_h$ has zero row sums and nonnegative off-diagonals. This continuous-time generator jumps to layer $j$ at rate $h_j/[(L-1)h_i]$. Its eigenfunctions are $y_i/h_i$. The rates follow from the fitted potentials after the uniform-pair and mass choices.

**b. Worst layer roughness.** Minimize $L\max_i a_i+t B$. Equivalently on the Fantope maximize the sum of the $K$ bottom eigenvalues of

$$
\operatorname{diag}(L w_i H_i)+t(D_{\rm path}\otimes I),\qquad
w\in\Delta_L.
$$

The factor $L$ recovers the original operator at uniform weights. For the convention $\max_i a_i+t' B$ use $t'=t/L$. The gap test in IV.A applies. Every positive $w_i$ prices a layer tied for worst roughness. This **derives weights conditional on $c_i$**. Rescaling one $c_i$ changes the simplex budget in effective coefficients. Equality of roughness is useful if one badly distorted layer is unacceptable. A layer with zero mass has zero roughness, so this criterion by itself cannot guarantee coverage.

**Cost and decision.** I would use the mass dual as a bound and sensitivity analysis for #1. I would skip the roughness adversary unless worst-layer distortion is the scientific target. Both take one extremal eigensolve per objective and gradient evaluation, with only $L$ outer variables. I used BFGS on the zero-sum subspace, checking positivity for the interior weight solutions. For the mass dual the all-pairs, adjacent and identity cases took 15, 24 and 18 evaluations. For the three roughness fits it took 26, 30 and 48. If weights hit zero use a simplex solver. At a cutoff tie use a nonsmooth method and inspect the optimal face.

### 4. Choose a scalar coupling by balancing fractional losses

**Question.** If the scientific target is smooth scores *and* little movement of the same image, which frame sacrifices the smallest fraction of either achievable improvement?

For $K\le N-1$, find the two extremes in the $(A,B)$ plane. Minimize $A$ first and then $B$ among ties, obtaining $(A_0,B_A)$. Minimize $B$ first and then $A$, obtaining $(A_B,0)$. The second frame is constant through depth and uses the lowest $K$ directions of the average $H_i$. If the extremes coincide, a common minimizer exists and no coupling is identified. Otherwise solve

$$
\min_F\max\left\{x=\frac{A-A_0}{A_B-A_0},\quad y=\frac{B}{B_A}\right\}.
$$

**Proved here.** There is an exact global frame with $x=y$, even at an eigenvalue tie. By IV.A, maximize over $0\le p\le1$ the minimum of $p x+(1-p)y$. The endpoints give zero. With no common minimizer the interior gives a positive value, so both losses bind. Undoing the affine scaling gives the bottom frame of $A+tB$ with

$$
t=\frac{(1-p)(A_B-A_0)}{p B_A}.
$$

The supporting $t$ need not be unique. As $t$ increases, $A$ cannot decrease and $B$ cannot increase, by adding the two optimality inequalities. Bisect $x-y$ and interpolate within a tied eigenspace if necessary. At the $A$ endpoint, minimize $B$ inside any partially selected eigenspace.

**What is imposed.** Equal fractional loss is a preference, akin to [Kalai–Smorodinsky bargaining](https://jmlr.csail.mit.edu/papers/volume21/18-212/18-212.pdf) with the opposite extreme as the reference for each cost. This removes sensitivity to separate positive affine changes of the two totals. It leaves relative layer units, the depth grid and $K$ in the problem. It can reward a concentrated frame if the minimum of $A$ is itself highly concentrated. The pilot gave $t=0.13385437$, $x=y=0.16613$ in native units, and $t=0.83612$, $x=y=0.13960$ with the eight-eigenvalue units.

For the proposed unshifted $\max(A/a,B/b)$, an interior solution equates those normalized losses. A boundary solution need not. Here $\min B=0$, so dividing by its own minimum fails. Trace per centered dimension makes a random direction cost one, as in [Coifman, Marshall and Steinerberger, Remark 1.4](https://arxiv.org/pdf/2107.14747). The first positive path eigenvalue instead prices the slowest nonconstant depth oscillation at one. These are different reference questions. If $B$ is replaced by $s B$, the same trade-off requires $t\mapsto t/s$. Both the fractional rule and infinitely many weighted versions obey that covariance. **Unit invariance alone cannot select a preference.**

**Cost and decision.** Two endpoint calculations plus roughly 10–25 extremal solves for a scalar search. I would implement it if literal identity links are essential and a single compromise is requested. I would show both losses alongside $t$.

### 5. Optimize mixing on the joint graph

**Question.** How should one spend a unit jump-rate budget to erase the slowest global imbalance as fast as possible? Use raw loopless walks $P_i$ within layers at rate $p_i$ and identity jumps on link $i$ at rate $a'_i$. Let $D(a')$ be the weighted path Laplacian. Maximize

$$
\lambda_2\!\left(\mathcal L\right),\qquad
\mathcal L=\operatorname{diag}\big(p_i(I-P_i)\big)+D(a')\otimes I,\qquad
p_i+a'_{i-1}+a'_i\le1,\quad p_i,a'_i\ge0
$$

with absent links zero. Here $\lambda_2$ counts the global constant first. Optimize on its full orthogonal complement so a broken path gives gap zero. Extract the embedding on the slice-centered space afterwards.

**Proved here.** The continuous-time semigroup contracts centered vectors in operator norm by $\exp(-u\lambda_2)$ after time $u$. The gap is the minimum of linear functions of the rates, hence concave. This gives both sets of rates up to possible nonuniqueness. [Boyd, Diaconis and Xiao](https://web.stanford.edu/~boyd/papers/fmmc.html) treat the related discrete-time absolute-eigenvalue problem. Here the budget, available edges and desire for rapid mixing are conventions. Rapid mixing can suppress precisely the persistent structure one wanted to describe.

**Relation to the current crossing.** In the uniform-rate family for $L\ge3$, take $p+2a'=1$, native $H_i$, $t=a'/(2p)$, $\tau=4\sin^2(\pi/(2L))$, and $s(t)$ the first slice-centered eigenvalue of the original operator. The full gap is $2\min(t\tau,s(t))/(1+4t)$. For identical layers $s$ is constant and the maximum is exactly the [Froyland–Kalia–Koltai crossing, Algorithm 1](https://arxiv.org/pdf/2409.11984). **False in general.** Three layers with a common cheapest image direction of costs $(.01,.30,.30)$ give a crossing at $.05894$ and a maximum at $.21274$. These costs occur on four vertices by mixing the three perfect matchings with probabilities $(1-h,h/2,h/2)$ for cost $h$. The common image direction is constant on each pair of the first matching and changes sign across pairs. More generally the crossing itself has the quotient characterization $\min A(f)/(\tau-B(f))$ over centered unit $f$ with $B(f)<\tau$, by rearranging $A+tB\ge t\tau$ at the crossing. That characterization still chooses the temporal reference.

**Cost and decision.** At most $2L-1=23$ rate variables, a tiny path solve and one centered extremal solve per subgradient. I would reserve this for a sampler design question. Its layer profile describes a bottleneck of the optimized graph.

### 6. Lift endpoint singular functions exactly

**Question.** Which starting scores survive the entire ordered sequence, and what are their intermediate conditional means? For forward column maps $T_0,\ldots,T_{m-1}$ let $T=T_{m-1}\cdots T_0$. Solve

$$
\max \|X_m\|_F^2,\qquad X_0^\top X_0=I,\qquad X_{i+1}=T_i X_i .
$$

**Proved here.** On the subspace of trajectories satisfying the recursion, the symmetric eigenproblem with numerator $\|x_m\|^2$ and denominator $\|x_0\|^2$ is definite in its denominator. Parameterize by $x_0$ to get $T^\top T$. The resulting eigen-trajectories are exactly the forward images of its right singular vectors, ending at $\sigma u$ for left singular vector $u$. No intermediate normalization is needed. A zero final singular value loses the endpoint direction. The trajectories need not be orthogonal when stacked with uniform mass.

Taking $T_i=M_i$ for every walk gives $L+1$ boundaries. To report an observation at each of the $L$ layers, one can use $S_i X_i$ halfway through each step. Starting and finishing at these midpoints instead gives the product $Q_{L-2}\cdots Q_0=S_{L-1} M_{L-2}\cdots M_1 S_0$. Choosing the boundaries matters. Falling norms measure attenuation of the selected signals under diffusion. Intermediate layers have no independent vote.

**Cost and decision.** One matrix-free SVD, $O(Ls)$ per product or adjoint and $O(LNK)$ to store the lifted trajectories. Keep it as an endpoint control. It answers the endpoint question exactly, which is a narrower target than a jointly fitted embedding.

## IV. Proofs and checks

### A. The $K$-frame minimax claim

For symmetric costs $T_j$ on the centered space and the Fantope $\mathcal F_K$, [Sion's theorem](https://msp.org/pjm/1958/8-1/pjm-v8-n1-p14-p.pdf) on two compact convex sets and Ky Fan give

$$
\max_{w\in\Delta}\sum_{k=1}^K\lambda_k^\uparrow\Big(\sum_j w_jT_j\Big)
=\min_{Z\in\mathcal F_K}\max_j\operatorname{tr}(T_jZ).
$$

Diagonalize the weighted matrix. Its lowest linear cost fills the lowest $K$ eigenvalues since each diagonal entry of $Z$ lies in $[0,1]$ and they sum to $K$. A gap at a single maximizing weight makes the minimizing projector unique. Every primal optimum minimizes that weighted cost, proving exactness there. A fixed additional term such as $tB$ goes into every cost. This works too for one matrix per layer and one per link. Their standalone minima are typically zero, and optimal weights can vanish.

**Two costs need no gap.** The optimal face of the weighted minimum fixes all directions below the cutoff and selects the remaining rank inside the tied space. The optimal fractional point is a convex combination of these projectors. The real Grassmannian of choices inside the tie is connected. A single trace therefore takes every value between its extremes, including the fractional optimum's trace. Match one cost and the weighted equality fixes the other. At a boundary weight match the unweighted cost. Affine shifts are harmless. This proves #4.

**Three costs can fail.** In a real plane take $T_j=u_j u_j^\top$ for unit vectors at $0,60,120$ degrees. The fractional value is $1/2$ by averaging and taking $I/2$. Every unit vector lies within $30$ degrees of some line, so the rank-one value is $3/4$, attained halfway. These are the three normalized edge Laplacians on the centered space of three vertices. Adding the same positive multiple of the centered identity connects every graph and preserves the gap in values. Thus a general projector equality without a hypothesis would be false.

### B. How many views make the one-coordinate SDP fail?

For two views the SVD solves both problems. For three views and $K=1$, factor the SDP variable into blocks $Z_i$ of Frobenius norm one, rescaling away $1/L$. With forward blocks $Q_1,Q_2$, optimizing the two endpoints by Cauchy–Schwarz leaves

$$
\max_{W\succeq0,\ \operatorname{tr}W=1}
\sqrt{\operatorname{tr}(Q_1 Q_1^\top W)}
+\sqrt{\operatorname{tr}(Q_2^\top Q_2 W)},\qquad W=Z_2 Z_2^\top .
$$

If both matrices are nonzero, both traces are positive at optimum since mixing in a missing term gains order $\sqrt\epsilon$ at cost $O(\epsilon)$. The gradient supports the optimum on the top eigenspace of a positive combination of the matrices. Match one trace there by a unit vector as in IV.A. The other follows. A zero matrix is trivial. Thus the relaxation is exact for three views, though the shared-multiplier eigenproblem can already fail.

**Example of the distinction.** On two common directions let the first link have gains $(.82,.64)$ and the second $(.42,.64)$. The degree-normalized chain ranks directions by root mean square, choosing the first ($.65146>.64$). The product chooses the second ($.3444<.4096$). The exact correlation solution mixes both, with squared first component $.19783$ at the middle slice, by maximizing the two square roots above.

**Four-view counterexample, constructed here.** Work first in a centered plane. Let $p=.7$, $D=\operatorname{diag}(1,-1)$ and $X$ swap the two coordinates. Set $C_1,C_2,C_3$ to $p/2$ times $I,I+hD,I+hX$ respectively, with $h>0$ sufficiently small. Put $C_0=C_4=0$, $d=(1,2,2,1)$, and $G_i=(C_{i-1}+C_i)/(p d_i)$ for $i=1,\ldots,4$. Each has trace one. Choose invertible factors $Z_i$ and forward blocks $Q_i$ with

$$
Z_i^\top Z_i=G_i,\qquad Z_{i+1}^\top Q_i Z_i=C_i .
$$

For the symmetric block adjacency $\mathcal A$ with lower blocks $Q_i$, congruence of $p\operatorname{diag}(d_i I)-\mathcal A$ by $\operatorname{diag}(Z_i)$ gives a path Laplacian with positive definite edge matrices $C_i$. Thus the dual slack is positive semidefinite and its kernel consists of $(Z_1v,\ldots,Z_4v)$. The stacked $ZZ^\top$ attains the SDP bound $3p$ on the sum of three correlations. Equality for a single vector would require $v^\top G_i v=1$ for every $i$. The $G_i$ span all symmetric two-by-two matrices, so $vv^\top=I$, impossible.

Both types of link can realize this construction.

- **Square roots.** Take $Y_1=\sqrt{p/2}I$, $Y_{i+1}=Y_i^{-\top}C_i$, $M_i=Y_iG_i^{-1}Y_i^\top$ and $Z_i=M_i^{-1/2}Y_i$. Then $Q_i=S_{i+1}S_i$ works.
- **Departure walks.** Start with $Z_1=G_1^{1/2}$. Factor $Z_i^{-\top}C_iG_{i+1}^{-1/2}=M_i U$ with $M_i$ positive definite and $U$ orthogonal. Take $Z_{i+1}=U G_{i+1}^{1/2}$ and $Q_i=M_i$.

To realize these plane matrices as lazy walks, take three groups of two images. With $V$ an orthonormal basis of the centered plane in $\mathbb R^3$, use group transition $\mathbf1\mathbf1^\top/3+V(2M_i-I)V^\top$. A within-group move swaps members and a cross-group move chooses a uniform member. This gives a symmetric loopless $P_i$. At $h=0$, the group entries are positive, the centered group gains of $(I+P_i)/2$ are $.7$ and the within-group contrasts have gain $.2$. Thus for small $h$ the extra directions have strict dual slack by continuity. For $h=.05$ and $V$ the normalized columns $(1,-1,0),(1,1,-2)$, the smallest group entries were $.1091$ and $.1768$ respectively. Both slacks had two zero eigenvalues to $2\times10^{-15}$ and next eigenvalue $.40014$. This is a counterexample among lazy symmetric walks, without claiming these weights arise from the particular 15-neighbor rule.

### C. How the average arises

Only take this limit in the unshifted problems. Replace each walk by $M_i(\epsilon)=I-\epsilon H_i$ at fixed $L$. For the full product $T$, multiplication gives

$$
T^\top T=I-2\epsilon\sum_i H_i+O(\epsilon^2).
$$

For a degree-normalized transfer chain the top depth mode at $\epsilon=0$ is constant in the unweighted functions. First-order perturbation compresses the derivative to that mode. Each adjacent square-root link contributes $(H_i+H_{i+1})/2$ to the loss. Thus the first-order operators for $1-\lambda$ are

$$
\begin{aligned}
\text{departure chain} &\quad \sum_{i=0}^{L-2} H_i/(L-1),\\
\text{adjacent square roots, degree norm} &\quad \sum_i d_i H_i/[2(L-1)],\\
\text{all pairs} &\quad \sum_i\left[\frac1L+\frac{2i(L-1-i)}{L(L-1)}\right] H_i .
\end{aligned}
$$

In the last line every endpoint contributes half a step, and $i(L-1-i)$ pairs cross layer $i$ in their interior. This explains a middle-layer emphasis even before fitting data. For isolated bands the limiting image eigenspaces follow from these compressed matrices. The uniform average also arises from **large identity coupling** at fixed walks because finite energy then forces $B\to0$. These are different limits. At finite diffusion, the sum over pairs, a single product and the average generally have different modes.

### D. Numerical scope

I checked the formulas in temporary NumPy/SciPy runs. Twenty random chains of loopless symmetric walks ($N=5,6$, $L=3$–$6$, $K=1$–$3$, seed 2809) tested the edge factorization, energy, transfer similarity, two-pass matvec, polar update, two-cost balance, spectral sectors, product lift and first-order expansions. Maximum absolute discrepancy, including centered finite differences for the expansions, was $2.1\times10^{-9}$. Small CVXPY solves agreed with spectral dual values to $2\times10^{-8}$ for the mass, roughness, general Fantope and three-view tests. Some tight-tolerance solver runs flagged limited accuracy, so these are consistency checks. The counterexamples use analytic arguments.

For the real pilots I projected off the constant on each slice, requested at least one extra mode and recomputed final residuals. For the two equal-mass transfer fits I also formed the true square-root coordinates using the cached dense eigensystems. Maximum column residuals for the shifted symmetric equations were below $10^{-12}$. The reported gaps are numerical observations on one network. They provide no guarantee for other walks, and the local polar iterations have no global optimality certificate here.
