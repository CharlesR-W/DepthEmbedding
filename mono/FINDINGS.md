# Is the computation monotonic?

2026-12-10. Numbers come from the audited unit summaries in `data/mono/`. Definitions and file layout are in
[`SPEC.md`](SPEC.md) and [`README.md`](README.md). ARI is the adjusted Rand
index (1 = same partition, 0 = chance). "Restart" is the mean ARI between 10 independent best-of-20 k-means batches of
one construction, given as (candidate / reference). Unless stated, K = 32 joint modes.

The cross-case comparisons describe the measured networks and probes, with a second seed for ResNet-20.

## Summary across the three cases

| | ResNet-20, CIFAR | ResNet-50, ImageNet (k = 40) | ResNet-50, ImageNet (k = 10) | ResNet-50, CIFAR images |
|---|---|---|---|---|
| A: `stem-logits` vs `full` | 0.685 (0.92 / 0.98) | 0.338 (0.72 / 0.72) | 0.567 (0.98 / 1.00) | 0.548 (0.90 / 0.97) |
| A: cropping, `full@ends` vs `full` | 0.719 | 0.610 | 0.795 | 0.653 |
| A: re-embedding, `stem-logits` vs `full@ends` | 0.902 | 0.427 | 0.643 | 0.698 |
| A: `pix-logits` vs `full+pix` | 0.582 (1.00 / 0.91) | 0.221 (0.61 / 0.73) | 0.353 (0.95 / 0.87) | 0.460 (0.99 / 0.84) |
| B: largest step (edge) | −0.0004 (stem → b1) | +0.0055 (b12 → b13) | same | **+0.0203** (b5 → b6) |
| B: 95% interval for that step | [−0.0088, 0.0081] | [−0.0004, 0.0112] | same | [0.0165, 0.0243] |
| B: steps with interval above 0 | none | none | none | b5 → b6, b8 → b9, b10 → b11 |

Restart agreement in brackets (candidate / reference). B does not depend on k.

ResNet-20 on CIFAR has no observed rise toward the logits and its ends recover its whole-trajectory clusters best.
At k = 10, ResNet-50 on ImageNet has the lowest pixel–logits recovery, and ResNet-50 on upsampled CIFAR has the
lowest stem–logits recovery. The largest backward steps occur with ResNet-50 on upsampled CIFAR, where three
fixed-step intervals exclude zero. The measured ImageNet rise is small and its fixed-step interval crosses zero.

## ImageNet, ResNet-50 (`inval`, 2,000 images, 40 classes)

### A at k = 40 (default) and k = 10

| Comparison | k = 40 ARI | restart | k = 10 ARI | restart |
|---|---|---|---|---|
| `full@ends` vs `full` (cropping) | 0.610 | 0.778 / 0.724 | 0.795 | 0.959 / 0.998 |
| `stem-logits` vs `full@ends` (re-embedding) | 0.427 | 0.722 / 0.778 | 0.643 | 0.981 / 0.959 |
| `stem-logits` vs `full` | 0.338 | 0.722 / 0.724 | 0.567 | 0.981 / 0.998 |
| `full+pix@ends` vs `full+pix` | 0.508 | 0.736 / 0.730 | 0.641 | 0.815 / 0.873 |
| `pix-logits` vs `full+pix@ends` | 0.288 | 0.611 / 0.736 | 0.342 | 0.951 / 0.815 |
| `pix-logits` vs `full+pix` | 0.221 | 0.611 / 0.730 | 0.353 | 0.951 / 0.873 |

At both k the ends recover the whole-trajectory clusters less than on ResNet-20/CIFAR, and the loss sits mainly in
re-embedding (0.43 at k = 40, 0.64 at k = 10), with cropping cheaper (0.61, 0.80). At k = 40 restart agreement is only
about 0.72, so the stem→logits gap to restart is 0.38 (against 0.24 to 0.29 for ResNet-20 at k = 10).

Against the true classes at k = 40: `full` 0.246, `stem-logits` 0.226, logits alone 0.501, stem 0.060, pixels 0.026.
Single sites against `full` at k = 40: labels 0.246, logits 0.215, stem 0.167, pixels 0.048.

**Label rows.** At k = 40 `stem-labels` and `pix-labels` equal the classes (ARI 1.0), as on CIFAR. At k = 10 with 40
classes their restart ARIs fall to 0.50 and 0.38, and the single `labels` site scores −0.015 against `full`.

### B

The largest step is +0.0055 at b12 → b13, with 95% interval [−0.0004, 0.0112] for that step. The largest-rise
interval is [0.0011, 0.0118]. The edge's own interval includes 0, so this rise is unresolved. Two other intervals that
include positive values are b15 → b16 (+0.0012, [−0.0095, 0.0114]) and b9 → b10 (−0.0005, [−0.0046, 0.0036]). The curve runs pixels 0.953,
stem 0.910, b1 0.832, b4 0.784, b7 0.727, b8 0.618, b12 0.555, b13 0.560, b14 0.424, b16 0.323, pool 0.183, logits 0.

The neighbour-overlap curve differs at b9 → b10, where its overlap with the logits drops by 0.0055 (0.217 to 0.211).
It grows at b12 → b13 (0.222 to 0.232). The two measures therefore place their one possible backward step at different
edges, and neither is large.

`inval-500` (10 classes) shows no rise (largest step −0.0003 at b12 → b13, [−0.0095, 0.0084]) and the same
neighbour-overlap drop at b9 → b10 (−0.0049).

### Through depth

ARI of each site's partition to the stem's falls and to the logits' rises at every site, except a plateau to the
logits' partition at b16 → pool (0.70 to 0.70). Switching (talk k-means, k = 40) spreads over many steps, peaking at 34% (b11 → b12) and 30%
(b7 → b8), with no single dominant step as on CIFAR.

### Controls and planted partition

- Reproduction of the stored `op_knn15_free` (stem..pool): |Δt*| 1.8e-14, eigenvalues 1.4e-14, joint subspace
  overlap 1.0, solver residual 5.6e-13.
- Identical walk: ratio 9.5 to relative error 3.4e-14, same-seed ARI 1.0, independent full-vs-two 0.672 equal to
  restart 0.672 (k = 40).
- Reversal: ordered largest step −0.011, planted rises 0.453 and 0.210 (kernel version −0.155, 0.390, 0.339).
- Shuffled floor between −0.0005 and 0.0002 at k = 40 (−0.0017 to 0.0020 at k = 10).
- Planted partition, k = 40: interpolated chain cropping 0.748, re-embedding 0.534, two-site vs full 0.500. Planted
  chain 0.731, 0.448, 0.442. The plant moves the full partition to 0.710 against the interpolated, is visible alone
  (1.0) and invisible in the whole trajectory (0.000). At k = 10 the 40-group plant is only partly visible alone
  (0.312) and leaves the full partition almost unchanged (0.996).

### Sensitivities

K = 16 and 64 at k = 10 give `stem-logits` vs `full` 0.582 and 0.572 (0.567 at K = 32). `pix-logits` vs `full+pix@ends`
moves more with K (0.407 and 0.436 against 0.342). Across k, `stem-logits` vs `full` is 0.401 (k = 5, restart 0.83 /
0.60), 0.567 (k = 10), 0.429 (k = 20), 0.338 (k = 40). Changing the label unit (default c = 2.0e-5) gives
`full/labels` an ARI of 0.647 against its default k = 40 partition and raises its class agreement from 0.241 to 0.294.
At k = 10 the two-site label partitions agree with their default-unit counterparts at only 0.062 (stem) and 0.025 (pixels).

## CIFAR images, ResNet-50 (`c10up`, bridge, 2,000 images)

### A at k = 10

| Comparison | ARI | Restart (cand / ref) |
|---|---|---|
| `full@ends` vs `full` (cropping) | 0.653 | 0.956 / 0.969 |
| `stem-logits` vs `full@ends` (re-embedding) | 0.698 | 0.900 / 0.956 |
| `stem-logits` vs `full` | 0.548 | 0.900 / 0.969 |
| `full+pix@ends` vs `full+pix` | 0.525 | 0.942 / 0.838 |
| `pix-logits` vs `full+pix@ends` | 0.643 | 0.985 / 0.942 |
| `pix-logits` vs `full+pix` | 0.460 | 0.985 / 0.838 |

The ends recover less here than with ResNet-20 on the same images (0.548 against 0.685 from the stem, 0.460 against
0.582 from pixels), and both cropping and re-embedding cost more. Against the true classes, `full` scores 0.291 and the
ImageNet logits alone 0.496. Single sites against `full`: logits 0.351, labels 0.291, stem 0.240, pixels 0.136.

### B

The distance to the logits rises at three steps whose 95% intervals exclude 0:

| Edge | Rise | 95% interval |
|---|---|---|
| b5 → b6 (largest) | +0.0203 | [0.0165, 0.0243] (largest-rise interval identical) |
| b10 → b11 | +0.0111 | [0.0064, 0.0157] |
| b8 → b9 | +0.0072 | [0.0019, 0.0129] |

b4 → b5 (+0.0053, [−0.0053, 0.0169]) is unresolved. The curve is 0.645 at b4, 0.671 at b6, flat near 0.58 to 0.59 from
b8 to b13, then falls to 0.391 at b14, 0.198 at b16, 0.102 at pool. The neighbour-overlap curve differs in detail. Its
overlap with the logits drops (a move away) at b5 → b6 by only 0.0004 and at b9 → b10 by 0.006, where RSA moves
slightly closer (−0.0021). It grows at b8 → b9 and b10 → b11. Both measures agree that progress stalls through b5 to b13.

The 500-image subset reproduces the b5 → b6 rise (+0.019, [0.012, 0.026]) and the b10 → b11 rise.

### Through depth, k = 10

ARI to the stem's per-site partition falls and ARI to the logits' rises at every site. Switching peaks at b8 → b9
(43%) and b9 → b10 (36%).

### Controls and planted partition

- Reproduction of the stored `op_knn15_free` (stem..pool): |Δt*| 3.0e-13, eigenvalues 2.5e-14, joint subspace overlap
  1.0, solver residual 9.0e-13.
- Identical walk: ratio 9.5 (= L/2) to relative error 2.4e-14, same-seed ARI 1.0, independent full-vs-two 0.828 equal
  to restart 0.828.
- Reversal: ordered largest step −0.0147, planted rises 0.401 and 0.224 (kernel version −0.098, 0.302, 0.398).
- Shuffled floor between −0.0003 and 0.0003.
- Planted partition (k = 10): interpolated chain cropping 0.777, re-embedding 0.954, two-site vs full 0.756. Planted
  chain 0.886, 0.574, 0.496. The plant moves the full partition to 0.571 against the interpolated one, is visible
  alone (1.0) and invisible in the whole trajectory (−0.001). Here the A index does drop with the plant (0.756 to
  0.496), more than on ResNet-20.

### Sensitivities

K = 16 and 64 give `stem-logits` vs `full` 0.534 and 0.532. Across k it is 0.446 (k = 5, restarts 1.00), 0.458
(k = 20, restarts 0.77 / 0.74), 0.339 (k = 40, restarts 0.67 / 0.59), below restart at every k. Changing the label
unit gives `full/labels` an ARI of 0.608 against its default-unit partition and raises its class agreement from 0.189 to 0.325.

## CIFAR-10, ResNet-20 (`cifar`, seed 0, 2,000 images)

### A. End-point recovery at k = 10

| Comparison | What it isolates | ARI | Restart (cand / ref) |
|---|---|---|---|
| `full@ends` vs `full` | cropping to stem and logits | 0.719 | 0.993 / 0.977 |
| `stem-logits` vs `full@ends` | re-embedding without the inner layers | 0.902 | 0.923 / 0.993 |
| `stem-logits` vs `full` | both together | 0.685 | 0.923 / 0.977 |
| `full+pix@ends` vs `full+pix` | cropping to pixels and logits | 0.726 | 0.993 / 0.911 |
| `pix-logits` vs `full+pix@ends` | re-embedding | 0.635 | 0.996 / 0.993 |
| `pix-logits` vs `full+pix` | both | 0.582 | 0.996 / 0.911 |

The two ends recover the whole-trajectory clusters partly, at ARI 0.69 (stem) and 0.58 (pixels), well below restart
agreement (0.91 to 0.98). Most of the stem loss comes from cropping the distance to two sites (0.72). Rebuilding the
embedding from stem and logits alone moves the cropped partition little (0.90, close to the 0.92 restart level of
`stem-logits`). From pixels, re-embedding costs as much as cropping (0.64 and 0.73).

The single sites, scored against `full`, rank logits 0.531, labels 0.496, stem 0.184, pixels 0.090. Against the true
classes the whole-trajectory partition scores 0.496, `full@ends` 0.555, `stem-logits` 0.542, logits alone 0.801, stem
0.068, pixels 0.050. The whole-trajectory clusters therefore sit between the stem's and the logits' groupings, closer to
the logits.

**Label rows.** At k = 10 `stem-labels` and `pix-labels` return the true classes exactly (ARI 1.0 against the
classes, restart 1.0). Their ARI against a reference (`stem-labels` vs `full/labels` 0.421, vs `full` 0.496) is
therefore that reference's agreement with the classes. These rows measure how class-like the whole-trajectory clusters
are, and carry no information about the stem.

### B. Progress toward the logits

Distance to the logits' geometry (1 − Spearman of dissimilarities) falls at every step:
pixels 0.832, stem 0.763, b1 0.763, b2 0.710, b3 0.656, b4 0.629, b5 0.625, b6 0.603, b7 0.559, b8 0.539, b9 0.130,
pool 0.050, logits 0. The largest signed step is −0.0004 (stem → b1), with 95% image-bootstrap interval
[−0.0088, 0.0081] for that step and [0, 0.0081] for the largest rise. The only other step whose interval reaches above
0 is b4 → b5 (−0.0036, [−0.0086, 0.0014]). Most of the fall happens at b8 → b9 (0.539 to 0.130), the last block.

The nearest-neighbour version agrees in direction. The share of 15 nearest neighbours shared with the logits rises at
every step, from 0.029 (pixels) to 0.111 (b8), 0.261 (b9), 0.644 (pool).

So by measure 4, ResNet-20 on these images is monotonic within the resolution of the bootstrap (about ±0.008).

### Through depth (measures 5 and 6), k = 10

With each site clustered alone, ARI to the stem's partition falls steadily from 1 to 0.08 by b7, and ARI to the logits'
partition rises steadily from 0.08 to 1. The talk's (image, layer) k-means moves 75% of images between b5 and b6 and
at most 17% at any other step (`full`). With pixels in the chain the switch spreads over b5 → b6 and b6 → b7 (49% and
47%).

## CIFAR seed 1 (`cifar-seed1`)

The two seeds' full-trajectory partitions agree at ARI 0.680 at k = 10.

The reading replicates. At k = 10 A gives `full@ends` vs `full` 0.726, `stem-logits` vs `full@ends` 0.800, `stem-logits`
vs `full` 0.701, `pix-logits` vs `full+pix` 0.553 (restarts 0.88 to 0.98). Re-embedding costs more than on seed 0
(0.80 against 0.90), at the level of `full@ends`'s own restart agreement (0.88). In B the largest signed step is −0.0053
(b1 → b2) and every step's 95% interval lies below 0. The neighbour overlap never falls (flat at b1 → b2). The switching
peak is again b5 → b6 (79%).

## Controls (CIFAR units)

- **Reproduction**: passed on both seeds. Seed 0 |Δt*| 1.6e-14, eigenvalue error 7.1e-15, 16-bit code error 0 at
  stem and logits; seed 1 2.4e-11 and 1.7e-12.
- **Identical-walk positive control**: full and two-site squared distances proportional with ratio 6 (= L/2) to
  relative error 2.0e-14. Same-seed k-means gives ARI 1.0 in 10 of 10 batches. Independent batches give full-vs-two
  ARI 0.861, equal to the restart agreement of either (0.861), as required.
- **Reversal control for B** (RSA, synthetic stem→logits interpolation): the ordered chain's largest step is −0.0039.
  The backtracking order shows both planted rises, 0.276 and 0.090. The kernel version passed independently, with
  ordered largest step −0.091 and planted rises 0.236 and 0.360 (seed 1: −0.088, 0.227, 0.350).
- **Shuffled floor**: mean ARI between −0.0004 and 0.0002 for every comparison at k = 10.

## Planted-partition sensitivity (CIFAR, k = 10)

A six-site stem→logits interpolation, and a copy with site 2 replaced by a random balanced partition:

| | interpolated | planted |
|---|---|---|
| cropping (`@ends` vs full) | 0.709 | 0.869 |
| re-embedding (two-site vs `@ends`) | 0.935 | 0.662 |
| two-site vs full | 0.681 | 0.618 |

The planted site is fully visible when clustered alone (ARI 1.0 against the plant) and invisible in the
whole-trajectory partition (ARI 0.0005 against the plant). It moves the whole-trajectory partition by ARI 0.833 relative
to the interpolated chain, yet the headline end-point index drops only from 0.681 to 0.618. A one-site disruption of
the order of a random relabelling barely changes the A index. A low A score is therefore no direct sign of
non-monotonic computation, and B (with measure 5) is the measure that detects it.

## Sensitivities that change the reading

**k.** Restart agreement falls with k (0.66 to 0.84 at k = 40), so the end-point ARIs must be read against it. At
k = 40, `stem-logits` vs `full` is 0.455 against restarts 0.658 / 0.700. At k = 5 it is 0.634 against 0.93 / 1.00.
The gap to restart agreement stays near 0.2 to 0.3 at every k.

**K.** 16 and 64 modes leave A within 0.04 of K = 32 (`stem-logits` vs `full` 0.652 and 0.646).

**Label unit.** The label site's own unit is c = 5.0e-6. With its unit set to the stem's, `full/labels` agrees with
its default-unit partition at only 0.645, and its agreement with the true classes rises from 0.421 to 0.658. The label
rows therefore depend on this arbitrary unit. `stem-labels` at k = 10 is unchanged (still the classes).

**500 images** (`cifar-500`, 50 per class): A at k = 10 gives `full@ends` vs `full` 0.786, `stem-logits` vs
`full@ends` 0.884, `stem-logits` vs `full` 0.732, `pix-logits` vs `full+pix` 0.550, with restarts 0.83 to 0.94. B has
no rise (largest step −0.0011 at stem → b1, interval [−0.016, 0.013]). Same reading as at 2,000.

## 500-image subsets of the ResNet-50 cases (like-for-like with `cifar-500`, k = 10)

| | `cifar-500` | `inval-500` (10 classes) | `c10up-500` |
|---|---|---|---|
| `full@ends` vs `full` | 0.786 (0.94 / 0.85) | 0.900 (0.94 / 0.99) | 0.660 (0.96 / 0.77) |
| `stem-logits` vs `full@ends` | 0.884 (0.91 / 0.94) | 0.718 (0.98 / 0.94) | 0.715 (0.91 / 0.96) |
| `stem-logits` vs `full` | 0.732 (0.91 / 0.85) | 0.697 (0.98 / 0.99) | 0.509 (0.91 / 0.77) |
| `full+pix@ends` vs `full+pix` | 0.668 | 0.824 | 0.596 |
| `pix-logits` vs `full+pix@ends` | 0.563 | 0.528 | 0.629 |
| `pix-logits` vs `full+pix` | 0.550 (0.91 / 0.85) | 0.508 (0.76 / 1.00) | 0.418 (0.97 / 0.78) |
| `full` vs true classes | 0.496 | 0.727 | 0.239 |
| logits alone vs true classes | 0.773 | 0.969 | 0.408 |
| B largest step (edge, 95% interval) | −0.0011 (stem → b1, [−0.016, 0.013]) | −0.0003 (b12 → b13, [−0.0095, 0.0084]) | **+0.0194** (b5 → b6, [0.0119, 0.0264]) |

At the matched size the stem→logits recovery is similar for ResNet-20 on CIFAR and ResNet-50 on ten ImageNet classes
(0.73 and 0.70) and lowest for ResNet-50 on CIFAR (0.51). The split differs. On ImageNet cropping costs little (0.90)
and re-embedding costs more (0.72). On CIFAR with ResNet-20 the reverse holds (0.79 and 0.88).

At 500 images ResNet-20 on CIFAR and ResNet-50 on ImageNet both show no rise. ResNet-50 on upsampled CIFAR shows two
rises whose intervals exclude 0, b5 → b6 (+0.019, largest-rise interval [0.0125, 0.0264]) and b10 → b11 (+0.013,
[0.0064, 0.0191]). The neighbour-overlap curve falls once in each ResNet-50 subset, at b9 → b10 (−0.0049 on `inval-500`,
−0.0015 on `c10up-500`), an edge where RSA does not rise.

Switching (talk k-means, k = 10) peaks at b9 → b10 on `inval-500` (40%) and b8 → b9 on `c10up-500` (43%).

## All-site comparison of progress toward the logits

Question B used two direct measurements of the representations. The raw RSA statistic ranks probe-centred
cosine dissimilarities. The overlap statistic counts common neighbours in the 15-NN lists that also define the
graph support. This follow-up compares them to standard linear CKA on the original feature scales and to RSA
in the joint spectral coordinates. The archive held both cosine Grams and matching activation norms, so the
linear Grams could be reconstructed without another network pass. The legacy ResNet-20 seed-0 cosine archive
for CKA and the viewer archive for RSA differ by at most `1.62e-6`.

### Largest steps away from the logits

The entries are rises in `1 − similarity` between network sites. A negative value means the largest signed
step was toward the logits. Brackets give the paired image-bootstrap interval for the named edge. The
matrices and both the fixed-edge and reselected-maximum intervals are in the seven unit packages.

| Probe and network | Raw RSA | Linear CKA | Debiased linear CKA |
|---|---|---|---|
| CIFAR-10, ResNet-20 | stem → b1, −0.0004 [−0.0088, 0.0081] | b4 → b5, −0.0052 [−0.0067, 0.0002] | b4 → b5, −0.0078 [−0.0088, −0.0017] |
| ImageNet, ResNet-50 | b12 → b13, +0.0055 [−0.0004, 0.0112] | b12 → b13, +0.0227 [0.0205, 0.0257] | b12 → b13, +0.0129 [0.0196, 0.0254] |
| Upsampled CIFAR-10, ResNet-50 | b5 → b6, +0.0203 [0.0165, 0.0243] | b5 → b6, +0.0270 [0.0290, 0.0353] | b10 → b11, +0.0181 [0.0057, 0.0112] |

On upsampled CIFAR, all three rises seen with raw RSA also have positive point estimates and intervals for
both CKA variants. At those same three edges, spectral RSA moves closer to the logits.

| Edge | Raw RSA | Linear CKA | Debiased linear CKA | Spectral RSA |
|---|---:|---:|---:|---:|
| b5 → b6 | +0.0203 [0.0165, 0.0243] | +0.0270 [0.0290, 0.0353] | +0.0154 [0.0242, 0.0302] | −0.0576 [−0.0617, −0.0535] |
| b8 → b9 | +0.0072 [0.0019, 0.0129] | +0.0118 [0.0101, 0.0177] | +0.0080 [0.0080, 0.0160] | −0.0689 [−0.0739, −0.0641] |
| b10 → b11 | +0.0111 [0.0064, 0.0157] | +0.0087 [0.0009, 0.0060] | +0.0181 [0.0057, 0.0112] | −0.0552 [−0.0593, −0.0516] |

Spectral RSA to the logits rises at every step from pixels to logits in all seven units. Its smallest
similarity gain is the pool to logits step in every unit. This includes both ResNet-50 cases, where the direct
measures resolve several reversals. The spectral comparison conditions on a joint fit whose operator couples
adjacent sites. The smoother trajectory describes the fitted geometry.

Image duplication shifts several CKA bootstrap distributions. For example, on upsampled CIFAR the largest
debiased CKA step is b10 → b11 on the original probe, while b5 → b6 dominates the resampled maxima. Use the
fixed-edge intervals for the named steps, and interpret their location with this bootstrap shift in mind.
On the 500-image ImageNet probe, the debiased CKA b12 → b13 point estimate is slightly negative while the
bootstrap interval is positive. That subset does not reproduce the estimated direction at this edge.

### Agreement over all site pairs

Spearman correlations use the strict upper triangle of each matrix, including the class reference. The full
five-by-five agreement matrices are in `summary.json`.

| Unit | CKA / RSA | CKA / overlap | CKA / spectral | RSA / overlap | RSA / spectral | Overlap / spectral | Debiased CKA / RSA | Debiased CKA / spectral |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cifar | 0.993 | 0.937 | 0.878 | 0.951 | 0.897 | 0.864 | 0.995 | 0.895 |
| inval | 0.975 | 0.968 | 0.813 | 0.969 | 0.880 | 0.881 | 0.987 | 0.862 |
| c10up | 0.989 | 0.984 | 0.863 | 0.993 | 0.896 | 0.892 | 0.998 | 0.889 |
| cifar-seed1 | 0.991 | 0.924 | 0.874 | 0.943 | 0.901 | 0.875 | 0.992 | 0.890 |
| cifar-500 | 0.980 | 0.982 | 0.828 | 0.989 | 0.888 | 0.890 | 0.995 | 0.886 |
| inval-500 | 0.944 | 0.921 | 0.747 | 0.973 | 0.864 | 0.847 | 0.987 | 0.847 |
| c10up-500 | 0.961 | 0.959 | 0.800 | 0.996 | 0.895 | 0.895 | 0.998 | 0.885 |

The raw measures agree well on the ordering of site pairs, especially debiased CKA and raw RSA. The differences
in step direction on the upsampled probe show why all-pair rank agreement and local progress are both worth
checking.
