# How coupling changes the spectral trajectory

The 32-mode curves have resolved rises at one-tenth of balance in all three
cases. The next stronger sample, one-third of balance, has none. Only parts
of the raw curves' shape return.

- **ResNet-20 on CIFAR-10.** The normalized drop across the last block
  (b8→b9) grows from 0.141 at balance to 0.207 at one-third of balance. It is
  the largest drop in the spectral curve at one-third, versus 0.536 in raw
  RSA. At one-tenth the drop is 0.201 and comes second to b9→pool (0.291).
  The 128-mode and shared-support results also give a larger last-block drop
  at one-third than at balance. At one-hundredth the 32-mode curve rises
  by 0.071 across the last block. The wider curve has a small drop there,
  and the shared-support curve rises by 0.110. The raw jump is best recovered
  in part at moderate weakening.
- **ResNet-50 on upsampled CIFAR-10.** At one-tenth of balance the net drop
  between b5 and b13 is 0.084, down from 0.516 at balance. The raw RSA and
  neighbour-distance drops over those sites are 0.092 and 0.048. The 128-mode
  and shared-support curves drop 0.098 and 0.048 over the same span. Two of
  the three raw RSA rises, b5→b6 and b8→b9, resolve at one-tenth in the 32-mode
  and shared-support curves. The wider curve retains b5→b6. The third raw
  RSA rise, b10→b11, resolves in the 32-mode curve only at one-hundredth,
  where the raw post-stall drop b13→b14 has also flipped into the largest
  spectral rise. At one-tenth, Pearson correlations with raw RSA and
  neighbour decrements are 0.71 and 0.75, or 0.69 and 0.86 with the final
  edge omitted.
- **ResNet-50 on ImageNet.** Weaker coupling gives the closest overall match
  to the raw curves. The all-edge RSA correlation is 0.62 at one-hundredth
  and the neighbour correlation peaks at 0.86 at one-thirtieth. The largest
  spectral rise at one-hundredth is b14→b15 (+0.052), where raw RSA decreases.

At one-hundredth of balance, the median effective mode spans 6.51 of 12 sites
on CIFAR-10, 12.37 of 19 on ImageNet, and 11.31 of 19 on upsampled CIFAR-10.
Across the non-logits sites, the median fraction of squared distance explained
by unequal slice norms is 68%, 37%, and 54%, respectively. The corresponding
median shared energy with logits is 17%, 38%, and 27%. Both sensitivity checks
change which weak-coupling edges rise. For interpreting individual weak-coupling
edges, the shared-support curve is a check on the direction of the change when
there is appreciable common energy, and the wider curve tests sensitivity to
the cutoff. The raw curves are the direct evidence for the representations'
stall and backtracking. The most credible spectral features are those that
appear across checks at moderate weakening.

## Balance reproduction and run

The independently refit balance rows reproduce the supplied trajectory script's
archive values to its displayed precision. The largest absolute discrepancy
across the tested continuous trajectory statistics and intervals is
1.74 × 10⁻¹³, and the per-step, mean and any-away shares agree
exactly. The largest eigenvalue discrepancy in the retained balance bands is
4.75 × 10⁻¹⁴. The largest eigenpair residual across all 27 fits is
1.50 × 10⁻⁹. Reconstructing curves from the float16 export changes
the stem-normalized distance by at most 0.000524.

Modal run `sweep-20261211T063448` completed in 305 seconds. The three workers
took 233–302 seconds each. Estimated worker and coordinator compute totaled
$0.0378.

## 32-mode results

Steps and intervals are in units of the observed stem distance. The table
gives medians of image straightness and per-mode effective sites. NN denotes
raw neighbour distance. A zero in the resolved-rises column means every
pointwise interval either lies below zero or includes zero.

### `cifar`

| t/t* | Largest signed step [95% interval] | Resolved rises | Any away | Straightness | Effective sites | Pearson RSA / NN |
|---:|---|---|---:|---:|---:|---:|
| 1/100 | b8→b9 +0.0709 [+0.0658, +0.0759] | b3→b4, b4→b5, b5→b6, b7→b8, b8→b9 | 99.9% | 0.141 | 6.51 | -0.15 / +0.65 |
| 1/30 | b3→b4 +0.0048 [+0.0030, +0.0068] | b3→b4 | 98.5% | 0.227 | 7.84 | -0.06 / +0.84 |
| 1/10 | b3→b4 +0.0055 [+0.0040, +0.0070] | b2→b3, b3→b4, b4→b5 | 89.2% | 0.361 | 9.26 | +0.43 / +0.93 |
| 1/3 | b3→b4 -0.0202 [-0.0215, -0.0189] | 0 | 28.0% | 0.575 | 8.81 | +0.65 / +0.53 |
| 1 | stem→b1 -0.0280 [-0.0288, -0.0272] | 0 | 5.8% | 0.803 | 8.63 | +0.45 / +0.01 |
| 3 | stem→b1 -0.0299 [-0.0307, -0.0293] | 0 | 2.1% | 0.908 | 8.55 | +0.32 / -0.21 |
| 10 | stem→b1 -0.0304 [-0.0314, -0.0295] | 0 | 2.6% | 0.932 | 8.61 | +0.41 / -0.01 |
| 30 | stem→b1 -0.0340 [-0.0352, -0.0328] | 0 | 6.8% | 0.935 | 11.28 | +0.43 / +0.04 |
| 100 | stem→b1 -0.0348 [-0.0360, -0.0335] | 0 | 7.3% | 0.943 | 11.96 | +0.42 / +0.04 |

### `inval`

| t/t* | Largest signed step [95% interval] | Resolved rises | Any away | Straightness | Effective sites | Pearson RSA / NN |
|---:|---|---|---:|---:|---:|---:|
| 1/100 | b14→b15 +0.0521 [+0.0402, +0.0640] | b5→b6, b7→b8, b10→b11, b13→b14, b14→b15 | 100.0% | 0.172 | 12.37 | +0.62 / +0.77 |
| 1/30 | b10→b11 +0.0078 [+0.0054, +0.0100] | b4→b5, b5→b6, b7→b8, b10→b11, b11→b12 | 99.9% | 0.261 | 14.37 | +0.55 / +0.86 |
| 1/10 | b5→b6 +0.0058 [+0.0045, +0.0070] | b5→b6, b6→b7 | 89.8% | 0.396 | 14.52 | +0.43 / +0.73 |
| 1/3 | stem→b1 -0.0056 [-0.0067, -0.0044] | 0 | 39.8% | 0.610 | 14.82 | +0.19 / +0.41 |
| 1 | stem→b1 -0.0073 [-0.0080, -0.0066] | 0 | 24.9% | 0.816 | 14.84 | -0.14 / -0.09 |
| 3 | stem→b1 -0.0086 [-0.0091, -0.0080] | 0 | 15.2% | 0.894 | 15.00 | -0.13 / -0.03 |
| 10 | stem→b1 -0.0085 [-0.0090, -0.0081] | 0 | 14.7% | 0.925 | 18.43 | -0.03 / +0.15 |
| 30 | stem→b1 -0.0088 [-0.0093, -0.0083] | 0 | 15.7% | 0.937 | 18.96 | -0.02 / +0.18 |
| 100 | stem→b1 -0.0089 [-0.0094, -0.0084] | 0 | 14.9% | 0.947 | 19.00 | -0.02 / +0.18 |

### `c10up`

| t/t* | Largest signed step [95% interval] | Resolved rises | Any away | Straightness | Effective sites | Pearson RSA / NN |
|---:|---|---|---:|---:|---:|---:|
| 1/100 | b13→b14 +0.0208 [+0.0191, +0.0226] | b3→b4, b5→b6, b7→b8, b10→b11, b11→b12, b12→b13, b13→b14, b14→b15 | 100.0% | 0.139 | 11.31 | +0.30 / +0.90 |
| 1/30 | b7→b8 +0.0069 [+0.0057, +0.0080] | b5→b6, b7→b8, b8→b9, b9→b10, b12→b13 | 100.0% | 0.229 | 12.21 | +0.44 / +0.91 |
| 1/10 | b8→b9 +0.0040 [+0.0031, +0.0050] | b4→b5, b5→b6, b7→b8, b8→b9, b9→b10 | 98.2% | 0.355 | 14.19 | +0.71 / +0.75 |
| 1/3 | stem→b1 -0.0160 [-0.0166, -0.0153] | 0 | 27.1% | 0.560 | 15.80 | +0.65 / +0.45 |
| 1 | stem→b1 -0.0118 [-0.0121, -0.0114] | 0 | 7.4% | 0.801 | 16.32 | +0.24 / -0.06 |
| 3 | stem→b1 -0.0129 [-0.0133, -0.0126] | 0 | 4.0% | 0.890 | 17.11 | +0.04 / -0.24 |
| 10 | stem→b1 -0.0138 [-0.0142, -0.0133] | 0 | 4.9% | 0.901 | 18.62 | +0.10 / -0.18 |
| 30 | stem→b1 -0.0145 [-0.0150, -0.0140] | 0 | 4.2% | 0.915 | 18.95 | +0.07 / -0.21 |
| 100 | stem→b1 -0.0148 [-0.0153, -0.0143] | 0 | 4.3% | 0.921 | 19.00 | +0.04 / -0.24 |

## Method

The sweep varies only the strength of the adjacent-layer coupling in the `full`
chain. The sites, walks, image order and relative site units are fixed. The grid
spans 0.01 to 100 times the stored balance coupling, with nine roughly logarithmically
spaced settings including balance itself. Each fit uses the image-varying modes
of the same supra-Laplacian as the original experiment. We verify the probe ID
hash, the site units and the balance coupling against the original and complete
the retained band if the cutoff would split an eigenspace.

For each site we calculate the RMS coordinate distance of each image to itself
at logits, after weighting the first 32 modes by exp(−eigenvalue). We divide the
curve and the adjacent-site RMS step lengths by the stem-to-logits RMS. A rise
means the RMS distance to logits increased across an edge. The intervals are
pointwise percentiles from 2,000 image bootstraps of the fitted embedding, with
the same seed and case order as the supplied trajectory script. As in that
script, the denominator is the observed stem RMS. The interval on the largest
signed step is for the edge selected by the observed curve. Any-away is the
fraction of images with at least one strict increase. Straightness is the
median of the image-level ratios of direct stem-to-logits distance to total
path length. The bootstrap holds the embedding fixed.

For the two raw baselines we use the stored distance to logits by RSA and one
minus the stored 15-neighbour overlap with logits. Pearson correlations compare
edge-by-edge decrements. The JSON also reports the correlations without the
final edge, which always reaches zero in every curve.

For each mode, the effective number of sites is the reciprocal of the sum
of squared site shares. An equally distributed mode has as many
effective sites as the chain has taps. We also calculate how much of the
squared RMS distance to logits comes from unequal slice norms alone. For a
pair of slice vectors the squared distance is the squared norm difference
plus twice the product of the norms times one minus the cosine. Summing over
heat-weighted mode slices gives this decomposition for each site.

Two sensitivity checks use 128 modes at the original heat scale, and 32
modes with equalized slice amplitudes. In the latter check we compare unit-norm
slices and weight each squared difference by the smaller of the two sites'
heat-weighted squared norms for that mode, normalized by the sum of those
weights. We report the shared energy as that sum divided by the mean of the
two sites' total energies. When this fraction is small, the comparison is
based on little common energy. The per-target weights vary with site, so
this curve compares each site with logits and supplies no single set of
coordinates for calculating a path.

## Files and replay

- `mono/coupling.py` fits and packages the sweep. `mono/coupling_modal.py`
  dispatches three CPU workers, one per case, sharing setup across couplings.
- `data/mono/<case>/coupling.json` contains the raw curves, reproduction
  diagnostics, the trajectories and their intervals, localization diagnostics,
  and both sensitivity checks.
- `data/mono/<case>/coupling.npz` contains `sites`, `probe_ids`, `ratios` and
  a pair of arrays per zero-based ratio index. `frames/<i>` is an unweighted
  float16 tensor in (site, image, mode) order. `eigenvalues/<i>` is float64,
  in the corresponding mode order. Each coupling has its own eigenbasis.
  The existing map convention uses the first three columns multiplied by
  the square root of the number of site–image pairs, then clips to ±4 and
  maps to uint8. The export preserves the wider frame so the page can also
  pick a different projection.
- `/data/tmp/DepthEmbedding-mono-pics/coupling_sweep.png` overlays the 32-mode
  trajectories and their step sizes with both raw curves.

```sh
uv run --with modal --with numpy modal deploy -m mono.coupling_modal
uv run --with modal --with numpy python -m mono.coupling_modal launch RUN_NAME
uv run --with modal --with numpy python -m mono.coupling_modal status CALL_ID
modal volume get crw-depth-xp-results /analysis/mono-coupling/RUN_NAME/ PARTS/
OPENBLAS_NUM_THREADS=2 uv run --with numpy --with scipy --with matplotlib \
  python -m mono.coupling PARTS/RUN_NAME/ --figure /data/tmp/DepthEmbedding-mono-pics/coupling_sweep.png
```
