# Is the computation monotonic? Clusters from the two ends against clusters from every layer

2026-12-10. Follow-up to `ends/` (the two-site embedding). Charles, after talking with a friend:

> if you had clustered these trajectories including the internal layers, you would predict that the clusters would
> be different insofar as the computation was in some sense not monotonic [...] First, we should compare the raw
> pixel space images to the class labels, and separately to the logits of the trained network. And likewise for the
> stem to the logits or the class labels. This for ResNet-20 CIFAR. Then, please take a network trained on ImageNet,
> ideally one that does reasonably well, and do the analogous controls. I think on my hypothesis I expect that it is
> reasonable that the network computes "monotonically" in some sense for CIFAR whereas I expect this is probably not
> true of ImageNet. Please also plot the k-means clustering through depth for these cases, and organize all these in
> figures similar to those used in the talk. Please add selectors so I can do the comparisons.

Their answers to my questions: the comparisons are **two coupled graphs, then cluster**; the network is **ResNet-50,
supervised**; k has a **selector, default = number of classes**. On the test itself they were unsure, and said that
since images can switch cluster inside the network it "would only work if you clustered on the whole trajectory, e.g.
the RMS/MSE distance". So each image gets **one** cluster, from its whole trajectory.

## Question

Two questions, kept apart (revised after an independent critique, 2026-12-10: agreement of clusters alone cannot show
monotonicity, because reordering the inner layers leaves every whole-trajectory distance unchanged).

**A. End-point recovery (headline, the friend's test).** Give each image one cluster by k-means on its whole
trajectory through the joint embedding. Do that with every layer in the chain, and with only an input-side site and
an output-side site coupled together. Do the two ends recover the grouping that the whole trajectory gives?

**B. Steady progress toward the output (what "monotonic" is taken to mean).** For each layer, the distance between
its geometry and the logits' geometry, measured directly on the representations (no joint operator, so the
operator's own smoothing across depth cannot produce the answer). Monotonic = that distance never rises with depth;
report the largest rise between successive layers.

Hypothesis (Charles): ResNet-20 on CIFAR-10 is monotonic and its two ends recover the clusters; an ImageNet network
less so.

## Cases

| | CIFAR-10, ResNet-20 | ImageNet, ResNet-50 | CIFAR images, ResNet-50 (bridge) |
|---|---|---|---|
| Network | `resnet20-relu-seed0`, step 64000 (seed 1 replicate) | `r50-sup-tv1` (73.5% top-1 on the mirror, 76.1% published) | `r50-sup-tv1` |
| Probe | the viewer's 2,000 test images, 10 classes | `inval`: 2,000 validation photos, 40 classes x 50 | `c10up`: the same 2,000 CIFAR images, upsampled |
| Full chain | stem, resblock 1..9, pool, logits (12 sites) | stored head-free chain (stem .. pool) + `logits` | same chain as ImageNet |
| Inputs | walks on `cm-cifar-coherent`, as in `ends/` | Grams on `crw-depth-xp-results:embed/r50-sup-tv1/inval/` | `.../embed/r50-sup-tv1/c10up/` |

The bridge case separates the two things that differ between the first two: same images as case 1 with the network
of case 2, and same network as case 2 with the images of case 1. Its logits are ImageNet logits; its classes are the
CIFAR classes.

Kernel and operator as in the viewer and in `ends/`: union 15-NN, Sinkhorn, lazy; relative site units; each chain at
its own `t*`.

**Sites that are not layers.** `pixels`: centred-cosine Gram of the flattened normalised images, same rule as a
layer. `labels`: a complete within-class graph (every image linked equally to every image of its class) with the
kernel's usual floor weight 1e-6 across classes, then Sinkhorn and lazy as usual. This is symmetric under relabelling
images within a class, so it needs no random seed. Its nontrivial spectrum is one degenerate band of (classes - 1)
eigenvalues; report its relative unit `c`, and rerun with `c_labels` set to the other site's `c` as a sensitivity.

## Constructions (each gives one partition of the 2,000 images, for each k)

| Name | Chain embedded | Trajectory clustered | Compared with |
|---|---|---|---|
| `full` | full chain | all sites | reference |
| `full@ends` | full chain | its stem and logits frames only | `full` |
| `stem-logits` | stem + logits coupled | both | `full`, `full@ends` |
| `full+pix` | pixels + full chain | all sites | reference |
| `full+pix@ends` | pixels + full chain | its pixels and logits frames only | `full+pix` |
| `pix-logits` | pixels + logits coupled | both | `full+pix`, `full+pix@ends` |
| `full/labels`, `full+pix/labels` | the full chains with `logits` replaced by `labels` | all sites | reference for the label rows |
| `stem-labels`, `pix-labels` | the two named sites, coupled | both | `full/labels`, `full+pix/labels`; also `full`, `full+pix` |
| single sites: `pixels`, `stem`, `logits`, `labels` | that site alone | that site | all references |
| `classes` | none | the true class labels | all references, at k = classes |

`X@ends` against the reference isolates "fewer layers in the distance"; the two-site chain against `X@ends` isolates
"the embedding rebuilt without the inner layers". The label rows answer a different question (supervision in place of
the network's output), so they have their own references.

Trajectory distance: squared Euclidean distance between two images' coordinates, averaged over the chain's sites
(the RMS distance Charles suggested), in the first K **image-varying** joint modes (modes constant across images at
every site are skipped: they cancel in the distance), with the weighting `sets_kmeans.py` uses for the talk's
clusters. K = 32, extended to the end of any degenerate band the cut-off would split (the label site's band is
classes - 1 wide); 16 and 64 as sensitivity. k-means++ with 20 restarts, best inertia kept. k in {5, 10, 20, 40};
default 10 for CIFAR probes and 40 for ImageNet, with k = 10 reported for all three as the like-for-like setting.

## Measured

1. **End-point recovery**: adjusted Rand index (headline) and adjusted mutual information between each construction's
   partition and its reference. It is an index (1 = the same partition, 0 = chance), not a share of clusters
   recovered. Also each partition's agreement with the true classes.
2. **Restart agreement**: the same index between partitions from independent best-of-20 k-means batches, for both
   members of each compared pair (10 batches each). It measures how much the optimiser alone moves the answer; a
   comparison at that level is "the same up to k-means".
3. **Floor**: partitions with image identities shuffled (expected adjusted Rand 0).
4. **Progress toward the output (question B)**: for each layer l, one minus the Spearman correlation between the
   upper triangles of the layer's and the logits' centred-cosine dissimilarity matrices, on a fixed set of image
   pairs (representational similarity analysis; Kriegeskorte et al. 2008). Plot by depth, with the same curve toward
   the stem (and pixels, and labels). Report the largest rise between successive layers and its bootstrap interval
   over images. Second version on the kernel the embedding uses: share of 15 nearest neighbours a layer shares with
   the logits.
5. **Clusters layer by layer**: cluster each site of the full chain alone (its own frame of the joint embedding);
   adjusted Rand against the first site's partition and against the last site's, by depth.
6. **Switching through depth**: the talk's (image, layer) k-means (`sets_kmeans.py`, clusters may change with depth)
   on each full chain; share of images that change cluster between consecutive sites, by depth. Note on the page
   that these coordinates include depth-only modes, which the whole-trajectory distance does not.

## Controls and cautions

- **Exact positive control**: the identical-walk chain at strong coupling from `ends/compute.py` (every site the
  same walk). Its retained modes are constant through depth, so the full and two-site squared-distance matrices must
  be proportional; check that before k-means, then that the index equals restart agreement.
- **Exact reversal control for B**: a synthetic chain of Grams interpolated between stem and logits, once in order
  and once with a backtracking order (e.g. 0, 0.6, 0.2, 0.8, 0.4, 1). Measure 4 must be flat-or-falling for the first
  and show the planted rises for the second.
- **Sensitivity, not known-answer**: the interpolated chain and the same chain with one inner site replaced by a
  planted random partition, through the full pipeline of A. Report what happens, and whether the planted partition is
  visible at its own site (measure 5); interpolating Grams can change nearest neighbours abruptly, and one odd site
  among many can be averaged away, so neither has a guaranteed index.
- The three cases still differ in classes per probe (10 / 40 / 10), depth and accuracy. Report k = 10 for all;
  restrict the ImageNet probe to 10 classes (500 images) and the CIFAR probe to 50 images per class (500 images),
  rebuilding all graphs at that size. One network per case (plus a CIFAR seed): descriptive, not a test across
  datasets.
- `ends/` found that at `t*` the two ends barely inform each other (modes split by site). The two-site trajectory is
  then close to "the two single-site maps side by side".
- Reproduction: the `full` chains must match the shipped ones (CIFAR: the `ends/` gate; ResNet-50: the stored
  `op_knn15_free` operator for the head-free part, before logits are appended).

## Figures, in the talk's style (`site/js/talk_v2_sets.js`: layer scatter, slider, bands, image tiles)

Selectors shared by the page: **case** (three above), **clusters from** (every layer / stem + logits / stem +
labels / pixels + logits / pixels + labels / true classes), **k**. One idea per figure; everything else folded.

1. **Diagram**: the chain with the sites each construction uses highlighted.
2. **End-point chart** (answer to A): x = construction, y = adjusted Rand against its reference, the three cases side
   by side, restart agreement drawn as a band.
3. **Depth curve** (answer to B): distance to the logits' geometry by layer for the three cases, rises marked.
4. **Explorer** (the requested k-means through depth): the full-depth map layer by layer with a depth slider and
   Play, dots coloured by the selected partition; typical images and class make-up of each cluster; the talk's
   switching bands beside it. Cluster colours matched between partitions by maximum overlap (Hungarian), so the same
   colour means the best-matching cluster.
5. Folded: who-moved table (clusters matched first, then the largest unmatched cell with its images), clusters layer
   by layer, known-answer chains, K and k sensitivity, label-site unit, 500-image subsets, seed 1.

## Decisions made on Charles's behalf (alternative in brackets)

- One cluster per image from the whole trajectory, as they suggested [per-layer clusters matched across depth].
- "Compare A to B" means the coupled two-site embedding of A and B, clustered [direct agreement of A's clusters with
  B's; shown anyway by the single-site rows].
- The label site is a complete within-class graph [a random within-class 15-NN graph; rejected at review: seed-dependent, splits the class tie].
- "Monotonic" means the layer-to-logits geometry distance never rises with depth [smoothness of joint-embedding trajectories; partly imposed by the operator].
- A third case, ResNet-50 on the CIFAR images, was added to separate network from images.
- Adjusted Rand as the headline index [adjusted mutual information; reported too].
- K = 32 modes for both datasets [K = 8 as in the viewer; too few for 40 classes].

## Compute

Modal CPU with the volumes mounted; no new forward passes expected (ResNet-20 walks and ResNet-50 Grams are stored;
pixel Grams are computed from the stored probes). Largest solve 20 sites x 2,000. Projected spend under $2,
wall-clock under an hour.

## Deliverable

An experiment page in the live site's Experiments tab, with the selectors above, numbers audited, deployed from a
tree that also holds the Talk tab and everything currently live.

## Question B follow-up: compare the geometries directly

For each of the seven published units, make site-by-site matrices for raw RSA, 15-neighbour overlap, linear CKA
with both ordinary and unbiased HSIC, and RSA in the weighted `full+pix` frames. Include the class reference
on both axes. Recover activation dot-product Grams from the saved cosines and their matching norms, and compute
pixel dot products from the stored inputs. Keep the spectral fit unsupervised by using one-hot class distances
as an external reference. Use the existing pairs, image draws and two rise intervals. The overlap and spectral
intervals use the fitted graph and embedding, respectively.

The matrix axes are the ordered sites. The logits column gives the depth curves. Compare the strict upper
triangles by Spearman correlation, and compare the signs and fixed-edge intervals of the three resolved raw RSA
rises on upsampled CIFAR. Check CKA against self-pairs, an orthogonally transformed and scaled representation,
independent wide random features, and explicit indexing of a bootstrap draw. Run one CPU worker per unit from
the archived inputs. The four sensitivity units rebuild only the `full+pix` fit. Estimated wall time is six minutes
and estimated spend is under $0.30.
