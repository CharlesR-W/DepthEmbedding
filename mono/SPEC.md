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

Give each image one cluster by k-means on its whole trajectory through the joint embedding. Do that once with every
layer in the chain, and once with only an input-side site and an output-side site coupled together. If the inner
layers only carry the input picture steadily over to the output picture ("monotonic"), the two partitions should
agree. Hypothesis (Charles): they agree for ResNet-20 on CIFAR-10 and agree less for an ImageNet network.

## Cases

| | CIFAR-10 | ImageNet |
|---|---|---|
| Network | ResNet-20 seed 0 (`resnet20-relu-seed0`, step 64000; seed 1 as a replicate) | ResNet-50 `r50-sup-tv1` (73.5% top-1 on the project's mirror, 76.1% published) |
| Probe | the viewer's 2,000 test images, 10 classes | `inval`: 2,000 validation photos, 40 classes x 50 (`pre/probes/inval.npz`) |
| Full chain | stem, resblock 1..9, pool, logits (12 sites) | the stored head-free chain (stem .. pool) with `logits` appended |
| Inputs | as in `ends/` (walks on `cm-cifar-coherent`) | Grams on `crw-depth-xp-results:embed/r50-sup-tv1/inval/` (`gram.npy`, `gram_head.npy`, `meta.npz`) |

Kernel and operator as in the viewer and in `ends/`: union 15-NN, Sinkhorn, lazy; relative site units; each chain at
its own `t*`.

**Sites that are not layers.** `pixels`: centred-cosine Gram of the flattened normalised images, same rule as a
layer. `labels`: the same rule applied to one-hot class vectors, i.e. each image linked to 15 images of its own class
chosen at random with a fixed seed (the rule's ties broken at random), union, Sinkhorn, lazy. Its first nontrivial
eigenvalues are degenerate (one per class less one), so its relative unit `c` is set by the floor weight; report `c`
and rerun with `c_labels` set equal to the other site's `c` as a sensitivity.

## Constructions (each gives one partition of the 2,000 images, for each k)

| Name | Chain embedded | Trajectory clustered |
|---|---|---|
| `full` | full chain | all sites |
| `full+pix` | pixels + full chain | all sites |
| `pix-logits`, `pix-labels`, `stem-logits`, `stem-labels` | the two named sites, coupled | both sites |
| `full@ends` | full chain | only its stem and logits frames (separates "fewer layers in the distance" from "fewer layers in the embedding") |
| single sites: `pixels`, `stem`, `logits`, `labels` | that site alone | that site |
| `classes` | none | the true class labels (a fixed partition; only meaningful to compare at k = classes) |

Trajectory distance: squared Euclidean distance between two images' coordinates, averaged over the chain's sites
(the RMS distance Charles suggested), in the first K joint modes with the weighting `sets_kmeans.py` already uses for
the talk's clusters (state it on the page). K = 32 stated; 16 and 64 as sensitivity (40 classes cannot be separated
in 8 modes). k-means++ with 20 restarts, best inertia kept. k in {5, 10, 20, 40}; default 10 for CIFAR, 40 for
ImageNet, and k = 10 reported for both as the like-for-like setting.

## Measured

1. **Agreement of each construction's partition with `full`'s**: adjusted Rand index (headline) and adjusted mutual
   information. Also each partition's agreement with the true classes.
2. **Restart ceiling**: the same index between `full` partitions from independent k-means runs (20 pairs). An
   agreement at the ceiling is "the same partition"; nothing can exceed it meaningfully.
3. **Floor**: partitions with image identities shuffled (expected adjusted Rand 0).
4. **Layer-by-layer curve** (direct view of monotonicity): cluster each site of the full chain alone (its own frame
   of the joint embedding); adjusted Rand against the first site's partition and against the last site's, by depth.
   Monotonic in the plainest sense: the first falls and the second rises without reversals.
5. **Switching through depth**: the talk's (image, layer) k-means (`sets_kmeans.py`, clusters may change with depth)
   on each full chain; share of images that change cluster between consecutive sites, by depth.

## Controls and cautions

- **Known answer, monotonic**: a synthetic chain whose inner sites are built by interpolating the stem and logits
  Grams (convex combinations, then the same kernel rule). By construction the inner layers add nothing new;
  `stem-logits` against this chain's `full` should sit near the restart ceiling. If it does not, the test cannot
  detect monotonicity and the page says so.
- **Known answer, not monotonic**: the same chain with one inner site replaced by a walk built from a planted
  partition unrelated to either end (random labels, same rule as `labels`). Agreement should fall clearly.
- The two cases differ in more than the dataset: classes in the probe (10 vs 40), depth (12 vs 19 sites), accuracy,
  image size. Report k = 10 for both, and the ImageNet probe restricted to 10 of its classes (500 images) as a check
  on the class-count difference. One network per dataset (plus one extra seed on CIFAR): the comparison is
  descriptive, not a test across datasets.
- `ends/` found that at `t*` the two ends barely inform each other (modes split by site). The two-site trajectory is
  then close to "stem map and logits map side by side", which is still a fair reading of "only the two ends".
- Reproduction: the `full` chains must match the shipped ones (CIFAR: `ends/` gate; ImageNet: the stored
  `op_knn15_free` operator for the head-free part, before logits are appended).

## Figures, in the talk's style (`site/js/talk_v2_sets.js`: layer scatter, slider, bands, image tiles)

Selectors shared by the page: **dataset** (CIFAR-10 ResNet-20 / ImageNet ResNet-50), **clusters from** (every layer /
stem + logits / stem + labels / pixels + logits / pixels + labels / true classes), **k**.

1. **Diagram**: the chain with the sites each construction uses highlighted.
2. **Explorer** (main interactive): the full-depth map layer by layer with a depth slider and Play, dots coloured by
   the selected partition; beside it, typical images of each cluster and each cluster's class make-up. "Colouring by
   the two-ends clusters instead of the every-layer clusters changes ___."
3. **Answer chart**: x = construction, y = agreement with the every-layer partition (adjusted Rand), the two datasets
   side by side, restart ceiling drawn as a band. "On CIFAR the two ends give ___ of the every-layer clusters; on
   ImageNet ___."
4. **Who moved**: for the selected pair of partitions, a table of clusters (rows: every-layer, columns: two-ends)
   as a heat map, with image tiles for the largest off-diagonal cell.
5. **Layer by layer** (folded): measure 4. **Switching** (folded): measure 5 with the talk's band figure for each
   full chain.
6. **Checks** (folded): known-answer chains, K and k sensitivity, label-site unit, 10-class ImageNet subset, seed 1.

## Decisions made on Charles's behalf (alternative in brackets)

- One cluster per image from the whole trajectory, as they suggested [per-layer clusters matched across depth].
- "Compare A to B" means the coupled two-site embedding of A and B, clustered [direct agreement of A's clusters with
  B's; shown anyway by the single-site rows].
- The label site is a random within-class 15-NN graph [a complete within-class graph].
- Adjusted Rand as the headline index [adjusted mutual information; reported too].
- K = 32 modes for both datasets [K = 8 as in the viewer; too few for 40 classes].

## Compute

Modal CPU with the volumes mounted; no new forward passes expected (ResNet-20 walks and ResNet-50 Grams are stored;
pixel Grams are computed from the stored probes). Largest solve 20 sites x 2,000. Projected spend under $2,
wall-clock under an hour.

## Deliverable

An experiment page in the live site's Experiments tab, with the selectors above, numbers audited, deployed from a
tree that also holds the Talk tab and everything currently live.
