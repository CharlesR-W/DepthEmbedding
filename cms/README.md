# cms/: four through-depth constructions on the six "Across Training Data" ResNet-20s

Six networks (c10-s0 = reference, c10-s1, in32-s0, c100-s0, svhn-s0, init-s0), N = 2,000 probe images, the
10 trunk layers stem, b1..b9. Per layer: kNN-15 symmetric doubly stochastic walk P_l (`xp/dm.py knn_kernel`),
lazy walk M_l = (I + P_l)/2, Laplacian L_l = I - M_l. Everything is on CPU, and nothing is trained.

Run: `uv run --with numpy --with scipy python cms/run.py prep e0 e1 e3`, then `cms/run.py e2net <nets...>`
(one process per pair of networks), `e2merge`, `summary`. Figures: `cms/figs.py static gif` (needs matplotlib and pillow too).

## Code

- `lib.py`: walks and site eigendecompositions (cached in `data/cms/walks/`, `data/cms/eigs/`, float64); the
  projector distance D_l = |A A^T - B B^T|_F^2 / (|A A^T|_F^2 + |B B^T|_F^2), where A and B are the per-layer
  slices scaled to unit Frobenius norm, with the talk's "images shuffled" control (rows permuted, mean over
  c10-s1, in32-s0, c100-s0, rng seed 0); the orthogonal fit to the reference (as in `curves2.py resid`); the
  supra-Laplacian solve (`spacetime.modes`); the transfer-operator chain solve (`chain_modes`, any off-diagonal
  blocks); the energy terms of the symmetric variant; and the weighted-average optimiser (`maximise_F`).
- `run.py`: the stages.
- `figs.py`: the figures.

## Stages and outputs (`cms/out/`)

- **E0** `e0.npz`: the supra-Laplacian L_t = blockdiag(L_l/c_l) + t (D_path ⊗ I) at t = t*, K = 16 on the sector S
  (every layer slice has mean zero). Gate: it reproduces the talk's stored c, t* and eigenvalues to 1e-14, and its
  D_l curves match `site/assets/talk/results_curves.json` "data" to 2e-4. Also saves depth shares and neighbour cosines.
- **E1** `e1.npz`: the weighted average sum_l w_l H_l, where H_l = L_l / (mean of the first K nontrivial
  eigenvalues of L_l), for K = 1 (Coifman-Marshall-Steinerberger exactly) and K = 16 (the Ky Fan extension).
  w* maximises F_K(w) = the sum of the K lowest nontrivial eigenvalues. F_K is a minimum of functions linear in
  w, so every evaluated frame gives an exact cut F(w) <= g . w. The solver is a level-bundle method (an LP over
  the cuts gives an upper bound, then a projection step). Saved per network and K: w*, a lower bound F_K(w*)/K,
  the Theorem 1.1 upper bound max_l tr(Psi^T H_l Psi)/K, the cutting-plane upper bound, the eigen-gap
  lambda_{K+1} - lambda_K, the per-layer scores for the optimal and the uniform (w_l = 1/10) frame, both
  frames Psi, and the distances from the reference.
- **E2** `e2_<net>.npz`, merged into `e2.npz`: the supra-Laplacian at t = t* x 2^linspace(-6, 4, 13), with t*
  itself inserted from E0 (the grid does not contain it), so 14 points. Saved: A(t) = tr(F^T blockdiag(H_l) F),
  B(t) = tr(F^T (D_path ⊗ I) F) (totals and per mode), the eigenvalues, residuals, depth shares, neighbour
  cosines, and D_l from the reference, where the reference sits at the same multiple of its own t*. Frames
  (float32, (L, N, 16)) are in `data/cms/e2frames/<net>_<j>.npy` for the 13 grid points.
- **E3** `e3.npz`: the transfer-operator chain A f = lambda B f on S, with B = diag(1, 2, ..., 2, 1) ⊗ I.
  (a) literal (Trower et al.): A[l,l+1] = A[l+1,l] = M_l. (b) symmetric: A[l+1,l] = M_{l+1}^{1/2} M_l^{1/2}.
  The slices are sqrt(b_l) f_l. The energy identity 1 - lambda = sum [f_l^T L_l f_l + f_{l+1}^T L_{l+1} f_{l+1}
  + |M_l^{1/2} f_l - M_{l+1}^{1/2} f_{l+1}|^2] is asserted (error < 1e-7; observed 1e-14), and for (a) the
  identity from `spacetime.paper_terms` is checked the same way. Saved: D_l from the reference, the control,
  depth shares, neighbour cosines, frames, and same-network distances a vs b, a vs E0, b vs E0.
- `results.json`: headline numbers for all four stages (from `run.py summary`).
- `log_*.txt`: the run logs.

## Figures

- `gif_e0.gif`, `gif_e3a.gif`, `gif_e3b.gif`: six panels, one per network, showing the images at each layer in
  coordinates 1-2 after one O(16) rotation per network onto the reference. The rotation is fitted over all layers,
  there is one zoom per layer, and there are 3 interpolated frames between layers. `gif_<kind>_first.png` is the stem frame.
- `dist_layers.png`: D_l against layer for E0, E3a and E3b.
- `avg_static.png`: the weighted-average embedding (K = 16), with optimal weights (top) and uniform weights (bottom).
- `avg_weights.png`: w*_l for K = 1 and 16, and the per-layer score tr(Psi^T H_l Psi)/K for the optimal and the uniform frame.
- `avg_dist.png`: D from the reference for the optimal average, the uniform average and the control, with E0's layer-mean for comparison.
- `coupling.png`: A(t) and B(t) per network, and the layer-mean D against t/t*.
