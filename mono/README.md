# Is the computation monotonic?

The experiment measures how well the two ends of a network recover the clusters of the whole trajectory (A) and
whether each layer's geometry moves steadily toward the logits (B). The cases are ResNet-20 on CIFAR-10,
ResNet-50 on ImageNet, and ResNet-50 on upsampled CIFAR. The definitions are in [`SPEC.md`](SPEC.md).

| File | Role |
|---|---|
| `inputs.py` | Loads and checks the stored inputs, builds the 500-image subsets, and makes the ImageNet sprite. |
| `geometry.py` | Site walks (layers, `pixels`, `labels`), joint modes, the reproduction gate, measure 4 (RSA by depth) and the reversal control. |
| `partitions.py` | Whole-trajectory rows, batched k-means, comparisons, cluster matching, layer-by-layer partitions, the identical-walk control. |
| `compute.py` | Runs every measure for one unit and writes its outputs. |
| `run_modal.py` | Detached Modal coordinator and one CPU worker per unit. |
| `summarize.py` | Packages the fetched units, adds the seed-1 and 500-image cross-references and the CIFAR sprite, and writes `index.json`. |
| `check_results.py` | Recomputes every recorded number it can from the packaged arrays and asset files. |

## Rerunning

Seven units, each an independent worker (4 CPU, 12 GiB, 35 min timeout). Each reads the volumes `cm-cifar-coherent`
(read-only, mounted at `/cifar`) and `crw-depth-xp-results` (at `/pre`).

| Unit | Network | Probe |
|---|---|---|
| `cifar` | `resnet20-relu-seed0`, step 64000 | 2,000 CIFAR-10 test images (the viewer's probe) |
| `inval` | `r50-sup-tv1` | 2,000 ImageNet validation photos, 40 classes x 50 |
| `c10up` | `r50-sup-tv1` | the same 2,000 CIFAR images, upsampled to 224 px |
| `cifar-seed1` | `resnet20-relu-seed1`, step 64000 | as `cifar` |
| `cifar-500`, `inval-500`, `c10up-500` | as the parent | 500-image subset (see below) |

Run these commands from the repository root.

```bash
RUN=mono-YYYYMMDD
uv run --with modal modal deploy mono/run_modal.py
CALL=$(uv run --with modal python mono/run_modal.py launch "$RUN")
uv run --with modal python mono/run_modal.py status "$CALL"
```

The app name is `depth-embedding-mono`, overridable with `DEPTH_MONO_APP`. Workers write to
`crw-depth-xp-results:/analysis/mono/<run>/<unit>/` and commit the volume when they finish, so a unit that completes
is kept even if another one fails. To retry a failed unit, launch a new run id with its name as the only argument
after the run id. The coordinator shows `running` until it returns a JSON result.

Fetch and verify the results under `/data/tmp`.

```bash
W=/data/tmp/DepthEmbedding-mono-$RUN
mkdir -p "$W/parts"
for unit in cifar inval c10up cifar-seed1 cifar-500 inval-500 c10up-500; do
  uv run --with modal modal volume get crw-depth-xp-results "/analysis/mono/$RUN/$unit/" "$W/parts/"
done
uv run --with modal python mono/run_modal.py status "$CALL" > "$W/timing.json"
DEPS="--with numpy --with scipy --with scikit-learn --with pillow"
PYTHONPATH=.:xp:ends uv run $DEPS python -m mono.summarize "$W/parts" data/mono --timing "$W/timing.json"
PYTHONPATH=.:xp:ends uv run $DEPS python -m mono.check_results data/mono
```

`summarize` and `check_results` use the local `data/r20s0b/probe.npz`,
`site/assets/talk/sets/sprite.{png,json}` and the ResNet-20 archive `data/r20s0b/spacetime/st_64000_0.npz`. `check_results` prints
`<unit> verified` for each unit, and stops at the first failed assertion.

## Recorded run

The compute took about 54 minutes from the first launch to the last successful worker. Successful workers and
coordinators account for an estimated **$0.39**. Including the interrupted and failed attempts gives a conservative
estimate of **$0.59** at the published rates. [Modal pricing](https://modal.com/pricing)

| Run | Coordinator call | Wall time | Units used in the package |
|---|---|---:|---|
| `mono-20261210-b` | `fc-01M9HPJHPAS1QSC9FRJ1VTGT9Z` | 26m 37s | CIFAR seed 0, CIFAR seed 1, all three 500-image subsets |
| `mono-20261210-c` | `fc-01M9HPXT444G4SFT0N37N5X8PA` | 30m 23s | ResNet-50 on upsampled CIFAR |
| `mono-20261210-d` | `fc-01M9HR6D06M967GA6PPRT496JB` | 23m 55s | ResNet-50 on ImageNet |

The initial attempt exposed a loss of precision in the shift-invert solve for some label chains. The solve now
uses a larger inverse shift and retries with tighter convergence when needed. The operator is unchanged and the
retained residuals are reported per chain. The ImageNet rerun followed a fix to the talk clustering's class
contingency table, which now sizes itself for all 40 classes. The kernel reversal was also replayed separately
in `ap-MWvTrRcFukch9hDwQBSMTL` and merged into the package with `summarize --kernel-control`. A fresh worker
includes that check in its summary.

Each unit's `timing.json` records worker seconds and estimated cost. The packaged `index.json` holds coordinator
times, the call ids and the combined estimate.

## Method details the page should state correctly

**Sites.** The site order starts with `pixels`, continues through the network, and ends with `labels`. The network's sites are
`stem, b1..b9, pool, logits` for ResNet-20 (12) and `stem, b1..b16, pool, logits` for ResNet-50 (19). Each site
gets a union 15-NN kernel, Sinkhorn normalisation and a lazy walk (`(K + I) / 2`). Its relative unit `c` is the mean
of `1 - λ` over its first 8 nontrivial eigenvalues. Each multi-site chain is solved at its own `t*`. ResNet-20
seed 0 uses the stored walks. Seed 1 uses the neighbour lists from the earlier `ends/` replay. ResNet-50 walks
are rebuilt from the stored Grams and neighbour lists.

**Pixel norms.** The `pixels` site is the centred-cosine Gram of the flattened network inputs. Each channel is
divided by `255 * std`, with CIFAR std `(0.2470, 0.2435, 0.2616)` and ImageNet std `(0.229, 0.224, 0.225)`. Each pixel feature
is then centred over the probe, so the per-channel mean subtraction of input normalisation cancels and is skipped.
For `c10up` the pixels are the 224 px upsampled inputs with ImageNet normalisation.

**Label site and the underflow.** `labels` is a complete within-class graph with weight 1e-6 across classes, then
Sinkhorn and the lazy walk. Its first `classes - 1` nontrivial eigenvalues form one degenerate band at roughly the
1e-6 scale (the "class band"), and its unit `c` is taken from that band. The within-class eigenvalues divided by
that `c` are so large that `exp(-value)` is exactly 0 in floating point. So the `labels` site on its own keeps just
the `classes - 1` class-band coordinates, and every image of a class has identical coordinates there.

**Weighted trajectory.** For K modes, `Chain.weighted(K)` is the joint frames times `exp(-eigenvalue)` per mode
(heat weight `s = 1`, as `sets_kmeans.py` uses for the talk's clusters). Only image-varying joint modes are used:
depth-only modes are constant across images and cancel in the distance. `image_rows` concatenates an image's
weighted coordinates over the chain's sites and divides by `sqrt(sites)`, so squared Euclidean distance between two
rows is the mean over sites of the squared distance (the RMS trajectory distance). `X@ends` takes the first and last
site frames of chain X's own embedding and divides by `sqrt(2)`. K is 16, 32 (headline) or 64.
Any K that would split a degenerate band is extended to the end of it (the gap tolerance is
`max(1e-9, 100 * max residual)`). The value actually used is in `chains.<name>.K`.

**k-means batches.** Each construction at each (K, k) is
fit 10 times. Each fit is scikit-learn k-means++ (Lloyd) with 20 restarts, keeping the lowest inertia. The batch
seeds are `BATCH_SEEDS` plus `crc32(name) % 100000`. Rows are scaled by `sqrt(n)` and cast to float32 before
fitting, and inertia is reported in the original units. Batch 0 supplies the reported partition and all cross-construction
ARI and AMI scores. Restart agreement summarizes the 45 pairwise ARIs across batches, with `interval_90` running from
the 5th to the 95th percentile. All 10 batches for `classes` contain the same labels, giving restart agreement of 1.

**Exact ties for the label site alone.** All images of a class have the same `labels` coordinates, so the
single-site fit works with the distinct class coordinates and their weights.
- When k < classes, k-means fits one row per class weighted by class size. Every image takes its class's cluster.
- When k ≥ classes, the fit seeds one cluster per class and adds clusters by moving seeded random members of
  classes with more than one image. The extra splits have zero inertia. At k = 40 on `inval`, the fit yields
  the 40 classes. At k = 20 on `cifar`, it yields the 10 classes plus 10 single-image clusters.

This applies only to the single-site `labels` construction. `stem-labels`, `pix-labels`, and the full chains ending
in `labels` use ordinary k-means.

**Comparisons.** The reference chains are in `partitions.REFERENCES`. The single sites `pixels`, `stem`,
`logits`, `labels` and `classes` are scored against all four full chains (`full`,
`full+pix`, `full/labels`, `full+pix/labels`). Every construction is also scored against the true classes. The
shuffled floor (20 permutations of the candidate, seed 1705) is computed only at K = 32.

**Sampling and bootstrap for measure 4.** 65,536 fixed image pairs (seed 10312), sampled from the upper triangle at
both n = 2,000 and n = 500. Each site's dissimilarity is `1 - centred cosine` on those pairs. The distance to a
target is `1 - Spearman` (midranks), with targets `logits`, `stem`, `pixels` and `labels`. The `labels` target is
"different class" (0/1) on the same pairs. On each of 400 bootstrap draws, each image gets a
multiplicity, each pair is weighted by the product of its two images' multiplicities, and the weighted Spearman is
recomputed. `native_rise` covers stem through logits. `with_pixels_rise` also includes the pixels → stem step. Each
gives the largest signed step, `largest_rise = max(0, step)`, its edge, every step, and 95% bootstrap intervals for
the largest rise, for the selected step and for every step. `kernel_nn_overlap` is the share of a site's 15 nearest
neighbours shared with the target's. For the `labels` target it is the count of same-class neighbours divided by
(class size − 1), the average over the ties.

**Label unit sensitivity.** `sensitivity.label_unit` refits `full/labels`, `full+pix/labels`, `stem-labels` and
`pix-labels` at K = 32 with the `labels` site's `c` set to the chain's first site's `c` (stem or pixels), in place
of its own tiny unit. It reports agreement with the default-unit partition, with the true classes, with the refit
reference (two-site rows), and with the logits reference `full` / `full+pix`.

**500-image subsets.** `select_subset` uses seed 51229. The CIFAR subsets draw 50 images per class and use the
same images for both networks. `inval-500` draws 10 of the 40 classes at random, then takes all 50 images
per class. The Grams are restricted, re-centred on the subset and re-normalised to cosine (the norms are restored
first). Neighbours and walks are rebuilt at n = 500 (no stored walks, no reproduction gate), and the pixel Gram is
recomputed on the subset. `provenance.subset.parent_positions` gives each subset image's index in its parent's
2,000 to index the parent's sprite. `true_labels` renumbers classes `0..C-1` in sorted source order.
`source_labels` keeps the original ids. The default k for `inval-500` is 10.

**Controls.** For `controls.reproduction`, ResNet-20 (both seeds) replays the `ends/` gate
against the 16-bit archive. ResNet-50 matches the stored `op_knn15_free` operator for stem..pool (`t*`,
eigenvalues, units, Sinkhorn scales, radii, subspace overlap). `controls.exact_reversal` is the planted-backtracking
check of measure 4. `controls.exact_identical_walk` is the identical-walk chain, where full and two-site distances
must be proportional with ratio `L/2` and same-seed k-means must give ARI 1. `sensitivity.planted_partition` is
the interpolated stem→logits chain of 6 sites, plus a copy with site 2 replaced by a random balanced partition
(seed 38736). Its agreement scores describe the response to the planted partition. Every full-size unit writes
`summary.json` only after its gates pass.

## Output layout (after `summarize`)

```
out/index.json
out/<unit>/summary.json          every unit
out/<unit>/arrays.npz            every unit
out/<unit>/timing.json           every unit
out/<unit>/partitions.json       cifar, inval, c10up only ("detail" units)
out/<unit>/chain-<i>-coords.bin.gz, chain-<i>-k<k>-sets.json, chain-<i>-k<k>-weights.bin.gz   detail units
out/<unit>/sprite.png, sprite.json   talk sprite for cifar and c10up, probe sprite for inval
```

The seed-1 and 500-image units contain summaries and arrays. Draw 500-image subsets from the parent sprite via
`parent_positions` and use the `cifar` sprite for `cifar-seed1`.

### `index.json`

`schema_version`, `cases` (the three primaries), `units` (all seven), `ks` `[5,10,20,40]`, `modal` (the
coordinator's JSON), `timings` (`{unit: timing.json}`), `sha256` (`{"<unit>/<file>": hex}`).

### `summary.json`

| Field | Content |
|---|---|
| `case, n, classes, k, k_default, K, kmeans_batches, kmeans_starts` | `k_default` equals the number of classes. `K` = `[16,32,64]`. |
| `provenance` | Sources and hashes, `probe_sites.<site>` for kernel diagnostics, `subset` for the 500-image units, and `sprite_reuse_check` for the CIFAR images. |
| `chains.<name>` | `sites, tstar, t, c, K{"16":used,…}, eigenvalues, residual_max`. Also `full@ends` / `full+pix@ends` (with `embedding`, `cluster_sites`) and `classes` (empty). |
| `partitions.<K>.<k>.against_true_classes.<name>` | `ari, ami, restart{mean,min,max,draws,interval_90}, inertia[10]`. `classes` appears only when k = number of classes. |
| `partitions.<K>.<k>.comparisons.<name>.<ref>` | `ari, ami, restart_candidate, restart_reference`, and `shuffled.{ari,ami}` (distributions) at K = 32. Use the restart distributions for the endpoint chart's bands. |
| `progress` | `sites` (pixels, stem..logits), `targets.<logits|stem|pixels|labels>.{distance[], kernel_nn_overlap[], native_rise, with_pixels_rise}`, `sampled_pairs, bootstrap_draws, seed, pair_indices_sha256`. **The depth curve's data.** |
| `layer_partitions.<chain>.<k>` | `sites, ari_to_first, ari_to_last` hold the scores for the K = 32 partitions fitted to individual sites of the full chain. |
| `switching.<chain>.<k>` | The talk-style k-means gives `sites, share_switching` (length L−1), `image_varying_modes, depth_only_modes, retained, frac_bound, class_chi2, class_frac`, and in detail units `talk_file`. |
| `controls` | `reproduction, exact_reversal, exact_identical_walk` (`{}` for -500). |
| `sensitivity` | `label_unit`, `planted_partition` (full-size), `seed_1` (cifar only), and `subset_500` (primaries). The last two contain the additional unit's summary under `case`. In `seed_1`, `cross_seed.<K>.<k>.<name>` holds the agreement between seeds. |

`<chain>` is one of `full`, `full+pix`, `full/labels`, `full+pix/labels` (`FULL_CHAINS`). The other construction
names are `full@ends, stem-logits, full+pix@ends, pix-logits, stem-labels, pix-labels, pixels, stem, logits, labels,
classes`. Names contain `/` and `+`, so escape them in URLs and object keys.

### `partitions.json` for the K = 32 explorer

`n`, `labels` (true, renumbered), `classes`, and `by_k.<k>.<name>`:
- `reference`: the default reference for colouring, i.e. the first in `REFERENCES`, or the full chains in order
  for single sites and `classes`, or the construction itself for `full`, `full+pix`, `full/labels`,
  `full+pix/labels`.
- `matched_to.<ref>`:
  - `labels`: batch-0 cluster ids renumbered by maximum overlap (Hungarian) to the reference's batch-0 ids, so the
    same colour is the best-matching cluster. Ids the reference doesn't take keep unused numbers.
  - `matched_share`: share of images whose matched id equals the reference's.
  - `largest_unmatched_cell`: `{candidate, reference, count, images}`, or `null` if the two are identical. This is
    the who-moved table.
  - `contingency` contains k × k counts by matched candidate and reference ids for pairs with disagreements.
  - `class_counts[k][C]`.
  - `typical_images` holds up to 16 image positions nearest each fitted cluster's mean in the trajectory rows.

Image indices everywhere are positions 0..n−1 in the unit's probe order, the same order as the sprite.

### Talk-style files for the detail units

`<i>` indexes `FULL_CHAINS`. `chain-0` is `full`, `chain-1` is `full+pix`, `chain-2` is `full/labels`,
and `chain-3` is `full+pix/labels`.
- `chain-<i>-coords.bin.gz`: gzip uint8, C-order `[L sites, n, 3]`. Value v means `(v / 127.5 - 1) * 4`. The first
  three image-varying joint modes, scaled to unit mean square over all (site, image) pairs and clipped to ±4
  (`switching`'s `talk_file` JSON records `coordinates.clipped_share`). This is the same encoding as
  `supra_coords.bin.gz`, so `talk_v2_sets.js` decodes it unchanged.
- `chain-<i>-k<k>-weights.bin.gz`: gzip uint8, C-order `[k, L, n]`, hard 0/255. Blocks are ordered by centre of
  mass in depth, as in the talk's `*_weights_kmeans_*` files.
- `chain-<i>-k<k>-sets.json`: the `sets_kmeans.build` document (`n, slices, classes, K, sets[...]`, `k_means`, …)
  plus `coordinates` and `weights` descriptors. The talk-style fit uses scipy `kmeans2`, best of six by retained χ²,
  on the heat-weighted image-varying and depth-only modes. The assignment is per (image, site) and can change with depth.

### `arrays.npz`

| Key | Shape, dtype | Content |
|---|---|---|
| `probe_ids`, `true_labels`, `source_labels`, `class_names` | `(n,)` | ids, renumbered labels (uint8), original class ids, names |
| `partition/<K>/<k>/<name>` | `(10, n)` integer | All 10 batches, with row 0 the reported partition. The fitted partitions are uint8. |
| `matched/<k>/<name>/against/<ref>` | `(n,)` uint8 | the matched ids in `partitions.json` (detail units, K = 32) |
| `label-unit/32/<k>/<name>` | `(10, n)` uint8 | label-unit sensitivity partitions |
| `layer/<k>/<chain>` | `(L, n)` uint8 | per-site partitions (measure 5) |
| `switch/<k>/<chain>` | `(L, n)` uint8 | talk k-means cluster per (site, image), in the weights file's block order |
| `frames/<chain>` | `(L, n, K32)` float32 | unweighted joint frames (detail units) |
| `progress/pairs` | `(2, 65536)` uint16 | sampled pairs, i < j |
| `progress/dissimilarities` | `(sites, 65536)` float64 | `1 - cosine`, sites as `progress.sites` |
| `progress/neighbours` | `(sites, n, 15)` uint16 | 15-NN per site |
| `synthetic/<k>/<name>`, `synthetic/layers/<k>/<interpolated|planted>`, `synthetic/plant` | uint8 | planted-partition control (full-size units) |

## Caveats for the write-up

- Restart agreement can be well below 1, especially at large k. Compare the observed ARI to both constructions'
  restart agreement to see how much variation comes from the optimizer alone.
- The single-site label partitions at k > classes contain arbitrary splits among identical coordinates. The
  `classes` construction appears only at k = classes and contains the original class partition.
- `ends/` found the two ends barely couple at `t*`, so a two-site trajectory is close to the two single-site maps
  side by side.

## All-site geometry comparison

Every unit has a [`cka.npz`](../data/mono/cifar/cka.npz) with a `sites` vector and five symmetric arrays named
`cka`, `cka_debiased`, `rsa`, `nn_overlap` and `spectral_rsa`. Both axes follow `sites`, which starts at pixels and runs through the stem, residual blocks, pool and logits,
with labels at the end. The logits column is at `geometry_comparison.logits_index` in
[`summary.json`](../data/mono/cifar/summary.json). Each `bootstrap_<measure>` array is 400 draws × network and
pixel sites, in the same order with the labels site omitted. Units whose original archive lacks the joint frames
include the rebuilt `spectral_frames` in `cka.npz`.

The new `geometry_comparison` key gives all five logits curves, rank agreement between the strict upper triangles,
and each curve's largest rise in distance (`1 − similarity`). Both `native_rise` and `with_pixels_rise` report the
maximum signed step, its fixed-edge percentile interval, the nonnegative largest rise and its interval after
reselecting the maximum in each draw. `all_step_bootstrap_95` contains pointwise intervals for every edge.
The code and findings use the native-chain maximum unless specified otherwise.

- **Linear CKA.** The preceding `pre/` analysis double-centred the cosine Gram, equivalent to linear CKA on
  probe-centred, row-normalised activations. Here each archived cosine Gram is multiplied by its matching
  saved centred norms on both axes before double centring, which recovers the centred dot-product Gram up to
  archive precision. ResNet-20 uses the legacy XP Gram and norm pair. ResNet-50 uses `gram.npy`,
  `gram_head.npy`, and their norms from `meta.npz`. A subset restricts the recovered Gram before centring.
  Pixels use the centred dot-product Gram of the same normalised inputs as the existing pixels site.
  The labels Gram is the dot product of one-hot vectors. Both ordinary CKA and CKA with the unbiased HSIC
  estimator are included. The latter can take negative values. [Kornblith et al.](https://proceedings.mlr.press/v97/kornblith19a.html)
- **Raw RSA and neighbour overlap.** RSA is Spearman similarity on Question B's fixed sampled pairs of images.
  Overlap uses Question B's saved 15 neighbours per query. Off-diagonal overlap with labels averages over the
  ties among same-class images, as in Question B. The labels self-comparison is 1 by convention.
- **Spectral RSA.** Squared Euclidean distances in the heat-weighted `full+pix` frames use the first 32
  image-varying modes with the experiment's degeneracy rule. Using the same pairs and rank statistic as raw
  RSA isolates the change of geometry. The labels reference uses binary class dissimilarity from one-hot
  vectors. Labels are external to the fit that supplies the other rows.
- **Uncertainty.** All measures use the same 400 image draws as Question B. RSA weights each sampled pair by
  the product of the two image counts. CKA recomputes the centred statistic on each resampled Gram, including
  distinct copies of the same image in a draw. Duplicates can shift the bootstrap distribution, particularly
  for wide layers. Overlap averages the fixed graph's query-image scores under those same draws. The spectral
  intervals condition on the fitted joint embedding and resample images within it.

## Two-site chain frames

The detail units' `arrays.npz` contains four full chains, but not the two-site chains used in the endpoint
comparisons. `data/mono/<case>/ends_frames.npz` stores those four additional fits (`stem-logits`, `pix-logits`,
`stem-labels`, `pix-labels`): `frames/<chain>` is float32 `(2, 2000, 32)` in site, image, mode order;
`eigenvalues/<chain>` is float64 `(32,)`; and `sites/<chain>` is the ordered pair of site names. `probe_ids`
matches the corresponding `arrays.npz`.

Replay the three cases with the same sites, units, and coupling recorded in each `summary.json`. The worker also
replays `full` for CIFAR as a coordinate-convention check.

```bash
RUN=mono-ends-frames-YYYYMMDD
DEPS="--with modal --with numpy --with scipy --with scikit-learn --with pillow"
uv run $DEPS modal deploy -m mono.ends_frames_modal
CALL=$(uv run $DEPS python -m mono.ends_frames_modal launch "$RUN")
uv run $DEPS python -m mono.ends_frames_modal status "$CALL" --wait 1200
for case in cifar inval c10up; do
  uv run $DEPS modal volume get crw-depth-xp-results "/analysis/mono-ends-frames/$RUN/$case/ends_frames.npz" "data/mono/$case/"
done
```

To rerun the comparison, use the packaged Mono results as input. The command stages only the relevant slices
and sends one CPU worker per unit. The main cases use the shipped frames. The sensitivity units rebuild just
`full+pix` and check the coupling, cutoff, and eigenvalues against their summaries.

```bash
W=/data/tmp/DepthEmbedding-mono-cka
RUN=mono-cka-YYYYMMDD
UNITS="cifar inval c10up cifar-seed1 cifar-500 inval-500 c10up-500"
DEPS="--with numpy --with scipy --with scikit-learn --with pillow"
PYTHONPATH=.:xp:ends uv run $DEPS python -m mono.cka_package stage data/mono "$W/inputs"
uv run --with modal modal deploy -m mono.cka_modal
CALL=$(uv run --with modal python -m mono.cka_modal launch "$RUN" $UNITS)
uv run --with modal python -m mono.cka_modal status "$CALL"
```

After the workers finish, fetch and merge the two result files per unit.

```bash
mkdir -p "$W/parts"
for unit in $UNITS; do
  uv run --with modal modal volume get crw-depth-xp-results "/analysis/mono-cka/$RUN/$unit/" "$W/parts/"
done
PYTHONPATH=.:xp:ends uv run $DEPS python -m mono.cka_package merge "$W/parts" data/mono
OPENBLAS_NUM_THREADS=2 PYTHONPATH=.:xp:ends uv run $DEPS python -m mono.check_results data/mono
```

The checker recomputes raw RSA, overlap, spectral RSA and their draws from the packaged arrays. It also checks
the CKA known answers and recomputes all agreement, curves and intervals from the saved matrices and draws.
The original activation Grams and norms remain on the Modal volumes.

The successful CPU run `mono-cka-20261210-b` (`fc-01M9HWT9DT9GYT0997EMEAD9D5`) completed in 53 seconds,
with worker times of 22–48 seconds and an estimated $0.018 in compute. The initial run
(`fc-01M9HWQR9Q5E51HNBVZ31GEZW2`) failed during input checking. Including that run at the full 34-second
coordinator time for all seven workers gives a conservative compute estimate of about $0.04 in total.
[Modal pricing](https://modal.com/pricing)
