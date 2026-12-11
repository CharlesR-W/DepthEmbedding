# `site/assets/talk/sets/`: SEBA sets of supra-Laplacians (talk, 10 December)

STATUS (updated as files land; check the table at the bottom): **Experiment 1 (depth) files are final. Experiment 2 (training) files are being computed.**

Two results, one file shape. A "set" is one SEBA vector: a non-negative membership weight in [0, 1] for every
(image, slice) pair, where a slice is a **layer** (`supra_sets*.json`, ResNet-20 seed 0, CIFAR-10, final weights,
2,000 probe images, 12 sites) or a **training checkpoint** (`train_sets*.json`, same network, two fixed sites, the
same 2,000 images). Sets come from applying SEBA (Froyland, Rock & Sakellariou 2019; `seba.py`) to the first K
eigenvectors of the supra-Laplacian, treated as functions on all N x L (image, slice) pairs at once. Nothing in the
construction uses class labels; class columns are read off afterwards.

All floats are rounded to 3-4 decimals. Image indices are positions 0..1999 in the probe set, which is also the tile
index in the sprite.

## Files

| File | What |
|---|---|
| `supra_sets.json` | Experiment 1, the default for the slide: a copy of `supra_sets_k16.json` (K = 16, coupling t = t*, the viewer's default coupling). |
| `supra_sets_k8.json`, `supra_sets_k16.json` | K = 8 and K = 16 at t = t*. At this coupling every set is either early (stem to about b5) or late (about b5 to logits). |
| `supra_sets_k8_q.json`, `supra_sets_k16_q.json` | The same at a quarter of the coupling (t = t*/4): bands are narrower and sets that live only in the middle layers (b3..b8) appear. |
| `supra_weights_k<K>[_q].bin.gz` | Full weights, uint8 = round(255 w), C-order shape `[n_sets, n_slices, 2000]`, gzip (also described in each JSON's `weights`). Only needed for a figure that draws every image. |
| `train_sets.json` | Experiment 2 default, **two sites of the same network**: `{"what": ..., "sites": [b5, b9]}`. Each entry is the full document of `train_sets_<site>_lin_k16.json` plus `site_name`. `sites[0]` = `b5` = layer 6 of 12, residual block 5 of 9 (the middle block, 32 channels, 16 x 16); `sites[1]` = `b9` = layer 10 of 12, the last residual block (64 channels, before pooling). Neither is the 10-number output. Weights: `train_weights_b5_lin_k16.bin.gz`, `train_weights_b9_lin_k16.bin.gz`; previews `preview_train_b5_lin_k16.png`, `preview_train_b9_lin_k16.png`. |
| `train_sets_log.json` | The same two-site document for the `log` checkpoint subset. |
| `train_sets_<site>_<subset>_k<K>[_q].json`, `train_weights_<same>.bin.gz` | Experiment 2, same shape with checkpoints as slices, plus `monitor`. site = `b9` (last residual block) or `b5` (middle); subset = `lin` (51 checkpoints: step 0 and every 1,280 steps) or `log` (62: 0, 1, 2, 4, ..., 1,024, then every 1,280). |
| `sprite.png` | All 2,000 probe images, 32 px tiles, 50 columns x 40 rows, tile i at column `i % 50`, row `i // 50`. One sprite for both experiments (the viewer's sprite, converted to PNG). |
| `sprite.json` | `{tile:32, cols:50, rows:40, n:2000, labels:[2000 ints 0..9], classes:[10 names]}`. |
| `supra_coords[_q].bin.gz` | Scatter coordinates through depth, aligned with the weights files and the sprite (image i is image i). uint8, C-order `[12 layers, 2000 images, 3]`, gzip; value v means coordinate `(v / 127.5 - 1) * 4`. The three coordinates are the slices of the first three eigenvectors of the supra-Laplacian (the ones the sets are rotated from), scaled to unit variance over all (layer, image) pairs; use the first two for a 2-D scatter. `_q` = quarter coupling. Not the same numbers as `site/assets/primer/views/depth-modes.bin.gz` (that file is K = 8 of four networks in another scaling). |
| `train_coords_<site>[_q].bin.gz` | The same through training: `[51 checkpoints, 2000, 3]`, checkpoints in the order of `slices` in `train_sets_<site>_lin_k16.json`, site = `b5` or `b9`. At t = t* consecutive checkpoints are nearly the same picture (distance between consecutive slices at most 0.002 at b9), so an animation moves slowly; the `_q` files move more. |
| `train_coupling.json` | The hand-over check: for each site (`sites.b5`, `sites.b9`) a list of four rows, one per coupling `factor` (0.25, 1, 4, 16 times t*), with counts `start_only`, `middle`, `end_only`, `whole` of the 16 sets, the steps where start-only sets end (`start_only_ends`) and end-only sets begin (`end_only_begins`), and every set's `spans` in steps. |
| `preview_*.png` | Static matplotlib figures of each result, for a quick look. Not for slides. |
| `cm_sets.json`, `cm_weights_<range>_k<K>.bin.gz`, `preview_cm_<range>_k16.png` | Coherent Modes comparison (final): one walk per layer range (the average of the layer walks), SEBA on its first K eigenvectors. One weight per image, no layer axis. See "`cm_sets.json`" below. |

## `supra_sets.json` / `train_sets.json`

```jsonc
{
  "experiment": "depth" | "training",
  "net": "ResNet-20 seed 0, CIFAR-10",
  "n": 2000,
  "slices": ["stem","b1",...,"logits"],      // layer names; for training: the training steps as strings
  "steps": [0, 1, 2, ...],                   // training only: the steps as numbers (same order as slices)
  "site": "b9",                              // training only: the fixed site
  "classes": ["airplane",...],               // 10 names
  "K": 8,                                    // number of eigenvectors given to SEBA = number of sets returned
  "K_choice": "plain sentence on how K was picked",
  "coupling": {"t": 8.4, "t_over_tstar": 1}, // supra-Laplacian coupling used
  "eigenvalues": [...],                      // first 24 (or 16) eigenvalues, for a spectrum inset
  "threshold": 0.5,                          // weight above which an image "is in" the set (for size counts)
  "sets": [                                  // in SEBA's reliability order (most reliable first)
    {
      "id": 0,
      "reliability": 0.93,                   // SEBA's criterion: min of the unclipped vector (near 0 = clean; very negative = unreliable)
      "kept": true,                          // false = flagged unreliable/artefact by the rule in "kept_rule"
      "mass_by_slice":  [12 numbers],        // sum of weights over images at each slice (soft size)
      "size_by_slice":  [12 ints],           // number of images with weight > threshold at each slice
      "share_by_slice": [12 numbers],        // mass_by_slice / total mass of the set: sums to 1; birth/death profile
      "class_by_slice": [[10 numbers] x 12], // class composition: weight-fraction per class at each slice (rows sum to 1; all 0 where mass = 0)
      "purity_by_slice": [12 numbers],       // max of the class row
      "peak_slice": 9,                       // index of the slice with most mass
      "span": [7, 11],                       // first and last slice index with mass >= 20% of the peak slice's mass
      "top_class": 3,                        // dominant class at the peak slice
      "label": "late: cat",                  // short machine-made label: early/middle/late/all + dominant classes or "mixed"
      "top": [                               // representative images at up to 3 slices where the set is strongest (peak first)
        {"slice": 9, "images": [16 sprite indices, highest weight first], "weights": [16 numbers]}
      ],
      "adjacent_cos": [11 numbers],          // cosine between the set's weights at slice l and l+1 (same images kept?)
      "match": {"seed1": 0.71, "seed1_set": 3, "shuffled": 0.12, "shuffled_set": 0}  // best cosine with any set of each control run, and which set (index into control.<name>.sets)
    }
  ],
  "overlap": [[K x K]],                      // cosine between sets (as vectors on all pairs); off-diagonals near 0 = disjoint
  "control": {
    "what": "plain sentence",
    "shuffled": {"sets": [ ...every field of a set above, incl. top images... ], "match_matrix": [[K x K cosines, rows = this file's sets]], "eigenvalues": [...]},
    "seed1":    {"sets": [ ...same... ], "match_matrix": [[K x K]], "eigenvalues": [...]}   // depth only
  },
  "reading": ["plain sentences, measurements only"],
  "monitor": {                               // training only
    "steps": [...],                          // checkpoint steps of this file's subset
    "mid_steps": [...],                      // midpoints between consecutive checkpoints (x for proj_dist)
    "proj_dist": [...],                      // projector distance between consecutive checkpoints' per-checkpoint embeddings (len = steps - 1), definition of curves2.py with K = 16
    "proj_dist_supra": [...],                // the same between consecutive slices of the supra embedding
    "test_acc": [...], "train_loss": [...],  // at the checkpoint steps, where recorded (null otherwise)
    "lr": [...],                             // learning rate: 0.1, then 0.01 from step 32,000, 0.001 from 48,000
    "proj_dist_shuffled": 0.98,              // the same distance with one checkpoint's images shuffled (ceiling)
    "definition": "plain sentence",
    "all": {"steps": [73], "test_acc": [73], "proj_dist": [72]}   // every saved checkpoint, unequal gaps
  }
}
```

Reading `share_by_slice`: a set that "is born" at layer 4 and "dies" at layer 8 has share near 0 outside 4..8.
`size_by_slice` counts images; `mass_by_slice` is the soft version of the same thing.

## What exists now

| File | State |
|---|---|
| `README.md`, `sprite.png`, `sprite.json` | final |
| `supra_sets.json`, `supra_sets_k{8,16}[_q].json`, `supra_weights_k{8,16}[_q].bin.gz` | final |
| `preview_supra_k{8,16}[_q].png`, `preview_supra_bands.png` | final |
| `cm_sets.json`, `cm_weights_*`, `preview_cm_*` | final |
| `chi2.json` | final (Coherent Modes walks, supra-Laplacian through depth, supra-Laplacian through training at b5 and b9) |
| `train_sets.json`, `train_sets_b9_{lin,log}_k{8,16}[_q].json`, `train_sets_b5_lin_k{8,16}[_q].json`, their weights and previews | final |
| `supra_coords[_q].bin.gz`, `train_coords_{b5,b9}[_q].bin.gz` | final |
| `train_sets_b5_log_k{8,16}[_q].json`, `train_sets_log.json`, `preview_train_monitor.png`, `preview_train_bands.png` | final |

## What Experiment 1 shows (K = 16, t = t*; measurements)

- 16 sets. 8 live in the late layers (weight rises from about b4/b5 to the logits) and at the logits each is mostly
  one class: automobile .98, truck .97, horse .96, ship .94, frog .93, deer .90, airplane .74, and one dog + cat set
  (.62 dog). There is no separate bird set and no separate cat set at K = 16.
- 8 live in the early layers (most weight at the stem, gone by about b6) and are mixed in class (largest class share
  .20 to .61). Their top images share colour or background: red vehicles, brown horses on grass, blue sky or water
  (airplanes, ships, birds), green backgrounds (deer, birds, frogs), white backgrounds, grey-white vehicles.
- No set at t = t* lives only in the middle; at t = t*/4 (`*_q.json`) four middle-band sets (b2/b3 to b7/b8) appear.
- Control, another seed: 15 of the 16 sets recur in ResNet-20 seed 1 (cosine .92 to .98 between weight vectors on
  all 24,000 (layer, image) pairs); set 15 (the least reliable by SEBA's criterion, -0.65) does not (.15).
- Control, correspondence shuffled: all 16 sets collapse onto the first layers (stem to b3/b4), none is a class set,
  and the first eigenvalue rises from 0.57 to 2.75. The 8 late sets have cosine at most .08 with any shuffled set.
  The early sets match shuffled ones at .24 to .41: a single layer's own clusters survive the shuffle, the
  persistence through depth does not.

## `cm_sets.json`

```jsonc
{
  "n": 2000, "classes": [...], "slices": ["stem", "b1", ..., "logits"], "threshold": 0.5,
  "ranges": {
    "all_k8": {                    // keys: all_k8, all_k16, early_k8, early_k16, late_k8, late_k16
      "layers": [0, 11],           // first and last slice index averaged (all = 0..11, early = 0..5, late = 6..11)
      "K": 8, "eigenvalues": [...],// of the averaged walk, largest first (first is 1, the constant)
      "sets": [{
        "id": 0, "reliability": 0.0, "kept": true, "label": "all: horse", "top_class": "horse",
        "mass": 31.2, "size": 42, "share": 0.021, "class": [10 numbers], "purity": 0.93,   // as the *_by_slice fields, one value
        "top": [{"slice": 0, "images": [16 ids], "weights": [...]}],
        "supra_set": 7, "supra_label": "early-mid: horse",       // best-matching set of supra_sets_k16.json
        "supra_cos_by_layer": [12 numbers]                        // cosine with that supra set restricted to each layer
      }],
      "weights": {"file": "cm_weights_all_k8.bin.gz", "dtype": "uint8", "scale": 255, "shape": [8, 1, 2000]}
    }
  }
}
```

## What the Coherent Modes comparison shows (measurements)

- **One range, one kind of set.** Averaging layers 1-6 (stem..b5), K = 8: eight class-mixed sets (purity .20-.71) that match the
  supra-Laplacian's early sets at cosine .93-.99 over layers 1-5 and 0 from layer 9 or 10 on. Averaging layers 7-12
  (b6..logits), K = 8: eight class sets (purity .64-.99; automobile, ship, truck, horse, frog, airplane, deer, dog + cat)
  that match the supra-Laplacian's late sets at .98-1.00 at layers 8-10 and 0-.5 at layers 1-2.
- **All 12 layers averaged**, K = 8: class sets only (purity .54-.93); the early colour/background sets do not appear.
  K = 16 gives further class sets and splits (two horse, three automobile sets, a bird set, two cat sets of purity .28 and .38).
- So the supra-Laplacian returns in one decomposition, with a layer range attached to each set, what Coherent Modes returns
  as two separate decompositions once the layer range has been chosen by hand.

## `chi2.json` (χ² measurements of the sets as partitions)

Flat: `notes` (one string per measure, stating exactly what is computed), `threshold` (0.5), `operators`, `curves`.

```jsonc
{
  "notes": {"setting": "...", "operators": "...", "retained": "...", "frac_total": "...", "frac_bound": "...",
            "class_chi2": "...", "class_frac": "...", "partitions": "..."},
  "operators": {
    "cm_avg_all": {"family": "coherent_modes", "kind": "avg", "bracket": "all", "layers": [0, 11], "n": 2000,
                   "total": 33.28,            // I_chi2(X;Y) = sum of squared singular values after the first
                   "sigma2": [1, 0.661, ...]} // 40 largest squared singular values, first = 1
    // also cm_prod_all, cm_avg_early, cm_prod_early, cm_avg_late, cm_prod_late,
    // supra_tstar, supra_quarter (family "supra_laplacian", n = 24000, total = null, extra: t, s, n_modes, cutoff_eigenvalue),
    // supra_train_b9, supra_train_b5 (the same through training: 51 checkpoints x 2000 images = 102000 points, k = 2,4,6,8,10,12,16)
  },
  "curves": [
    {"operator": "cm_avg_all", "partition": "seba_cm",  // seba_cm (PRIMARY) | seba | seba_all | kmeans | random | class | fiedler
                                                         // supra also: layer (depth) or checkpoint (training), class_x_half
     "k": [2, ..., 16],                                  // number of sets asked for; one entry for class / layer / class_x_half
     "n_blocks": [...],                                  // blocks actually in the partition (k + 1 for seba_cm and seba: the unassigned block)
     "retained": [...], "frac_total": [...], "frac_bound": [...],   // see notes; frac_total null for supra
     "class_chi2": [...], "class_frac": [...],
     "unassigned": [...]}                                // seba_cm, seba: share of points in the unassigned block; seba_all: share placed by nearest set mean
  ]
}
```

Operators: `cm_avg_*` = average of the layers' neighbour walks over the bracket, taken without the lazy half-step (the sets are
the same either way; with the half-step a random partition already keeps a quarter of a unit per block, which hides the
comparison). `cm_prod_*` = product of the layers' lazy walks in depth order. `supra_*` = heat kernel exp(-L) of the
supra-Laplacian, truncated to its computed modes (a lower bound; the step s = 1 is a choice).

**Which SEBA partition is which.** `seba_cm` is the Coherent Modes convention and the primary curve: each point goes
to the set where its weight is largest, and a point whose weight is zero in every set is left in one extra "unassigned"
block (`seba_labels(s, thresh=0.0)` in the Coherent Modes code, `seba.py`; used in `explore/cifar_coherent/measure.py`
and `cifar_more/cm3.py`). `seba` is stricter (weight above 0.5, else unassigned: the cores drawn on the set slides).
`seba_all` has no unassigned block (zero-weight points go to the nearest set mean in the eigenvector coordinates).

**Supra-Laplacian operators.** The walk is the heat kernel exp(-s L), s = 1, of the supra-Laplacian L on all (image,
slice) pairs: `supra_tstar` / `supra_quarter` = 12 layers x 2,000 images at coupling t* and t*/4; `supra_train_b9` /
`supra_train_b5` = 51 checkpoints x 2,000 images at one site, coupling t*. It is built from the computed modes only
(24 within-slice modes times the between-slice modes below the cutoff), so `retained` is a lower bound and `frac_total`
is null. The partitions are partitions of the (image, slice) pairs: a SEBA set is a set of pairs, so one image can be in
different sets at different slices; `class` puts an image in its class block at every slice; `layer` / `checkpoint`
uses the slices as blocks; `class_x_half` is class crossed with first or second half of the slices.

**`fiedler`** (added 2026-12-09, `sets_fiedler.py`; no SEBA, no k-means). Recursive spectral bisection: start with every point in one block;
take a block, restrict the walk to it (renormalised to a walk on the block), find its second eigenvector (the Fiedler vector),
and cut along it at the threshold with the lowest conductance (cut weight over the smaller side's weight). To go from j to j + 1
blocks, split the block whose best cut has the lowest conductance. The blocks are nested, `n_blocks` = k, nothing is unassigned.
The walk is the operator itself for `cm_avg_*` and `supra_*` (both symmetric), and P P^T for `cm_prod_*` (P is not symmetric;
P P^T is the walk whose eigenvectors are the left singular vectors the SEBA sets are built from). For the supra operators the
truncated heat kernel is handled in its factored form (rank about 36), so nothing of size 102,000 x 102,000 is built.

### What the χ² measurements show

- **Coherent Modes convention (`seba_cm`), k = 10**, share of the bound / class agreement: average walk, all layers
  .70 / .52; early .67 / .13; late .84 / .82; product walk, all .72 / .26; early .69 / .11; late .81 / .72. Within .01 to
  .05 of `seba_all` in every case, because few points have zero weight everywhere.
- **Supra-Laplacian, `seba_cm`:** through depth at t* it keeps .50-.67 of the bound for k = 2..16 (.64 at k = 10, 1-14% of
  pairs unassigned), k-means .76-.84, random below .001; class agreement .26-.39. At t*/4: .51-.68, k-means .77-.83.
  Through training at the last block (b9): .51-.79 for k = 2..16 (.74 at k = 10, .79 at k = 16), k-means .81-.85, class
  agreement .47-.65; at the middle block (b5): .47-.58, k-means .68-.81, class agreement .20-.33.
- **Fiedler bisection (`fiedler`), share of the bound at k = 2 / 4 / 8 / 10 / 16:** average walk, all layers .83 / .72 / .70 / .67 / .54
  (`seba_cm` .60 / .67 / .73 / .70 / .68, k-means .88 / .82 / .78 / .75 / .72); supra-Laplacian through depth at t* .74 / .71 / .70 / .69 / .71
  (`seba_cm` .50 / .54 / .61 / .64 / .67, k-means .84 / .78 / .77 / .77 / .78). On the Coherent Modes average walks it beats `seba_cm` at k = 2 and 4 and is overtaken by it from k about 8 (cm_avg_all
  falls from .83 to .54, because the cheapest cut is often a small block); on the supra walks it stays above `seba_cm` through k = 16 at
  t* (.71 against .67) and at b9 training only up to k = 8 (.76 against .79 at k = 16). It stays below k-means in these two rows (it is above k-means only on the late-layer average walk at k = 2 to 4).
- **Reference partitions on the supra walks:** class at every slice keeps .39 (depth), .52 (training, b9), .32
  (training, b5); class crossed with first/second half .61, .82, .44; slices as blocks .24, .26, .16. So at b9 a class
  split into "before" and "after" is a much better partition than the class alone (.82 against .52), and at b5 the
  class explains little either way.

- **Completed SEBA partitions are about as good as k-means.** With every image assigned (`seba_all`), the share of the
  best possible k-block retention (`frac_bound`) at k = 10 is: average walk, all layers .73 (k-means .75); early .70 (.72);
  late .89 (.89); product walk, all .72 (.83); early .71 (.74); late .82 (.83). A random partition of the same sizes
  keeps .01-.07.
- **Thresholded SEBA sets are cores, not partitions.** At weight > 0.5, 38-76% of the images belong to no set at k = 10,
  and retention drops to .32-.76 of the bound.
- **Class agreement** (`class_frac`, k = 10, `seba_all`): late layers .81 (average) and .71 (product); all layers .52 and .25;
  early layers .13 and .11. The class partition itself retains .83 of the bound on the late average walk, .69 on all
  layers, .35 on the early layers.
- **Share of the total** is small for one step of a neighbour walk (`frac_total` 0.07 for the class partition on the
  all-layer average walk; total 33.3 against 3.3 in the top nine modes) and large for the product (0.51 of 0.241).
- **Supra-Laplacian, other variants** (24,000 (layer, image) pairs, t = t*): `seba_all` keeps .59-.84 of the bound for k = 2..16, k-means
  .77-.84; thresholded sets leave 56-75% of pairs unassigned and keep .48-.57. The class partition (same class at every
  layer) keeps .39, class crossed with early/late half .61, layers as blocks .24.

## What Experiment 2 shows (through training, K = 16, t = t*, 51 checkpoints every 1,280 steps; measurements)

Learning rate 0.1 until step 32,000, 0.01 until 48,000, 0.001 after. Test accuracy .860 at 32,000, .913 at 33,280,
.916 at the end.

- **How fast the representation changes** (`monitor`: distance D between the first 16 eigenvectors of consecutive
  checkpoints; 0 = same, about 1 = unrelated; 0.99 for shuffled images). Last block (b9): 0.93 for the first pair, a mean of
  0.28 for the rest before step 32,000, 0.15 across the drop, 0.065 between the drops, 0.041 across the second drop, 0.028
  after. Middle block (b5): 0.85, 0.23, 0.16, 0.079, 0.099, 0.032. The change slows at each learning-rate drop at both sites.
- **Last block (b9):** six class sets present from the first checkpoint that end between steps 28,160 and 43,520
  (automobile, ship, truck, airplane, horse, frog; class share .87-.97), one automobile + truck set in the middle
  (16,640-48,640), nine sets that begin between 26,880 and 40,960 and last to the end (deer, bird, dog + cat, airplane,
  ship, horse, frog, truck, automobile). A set's span (`span`) is the run of checkpoints around its peak where its total
  weight is at least a fifth of the peak's.
- **Middle block (b5):** no such hand-over. Five sets last the whole run, three fade (ending at 30,720, 33,280 and
  52,480), eight begin between 6,400 and 26,880 and last to the end. Every set is class-mixed (largest class .23-.82
  at the set's peak).
- **Control:** with the images shuffled independently at each checkpoint the first eigenvalue rises from 0.41 to 8.0 (b9)
  and from 0.58 to 3.5 (b5), and no shuffled set matches a real one above cosine .16 (b9) or .12 (b5).

### The hand-over at step 32,000 at the last block: what it is and what it is not

Numbers behind the slide sentence.

1. **Spacing.** The coupling is the same between every pair of consecutive checkpoints, and in the `lin` subset the
   checkpoints are equally spaced (1,280 steps), so the chain is uniform in training steps. The representation does not
   jump at the drop: D across it is 0.15, below the 0.28 mean before it. What changes there is the speed (0.28 before,
   0.065 after) and the scale of the neighbour graph at b9 (mean within-slice eigenvalue scale 0.049 before, 0.034 at
   33,280, 0.029 after 48,000); at b5 that scale does not change at the drop.
2. **Coupling.** The split depends on the coupling, as it must: a strong enough coupling forces every set to span the
   chain. Last block, counts of sets at the start only / in the middle / at the end only / over the whole run:
   t*/4: 3 / 5 / 8 / 0 (late sets begin 33,280-48,640); t*: 6 / 1 / 9 / 0 (begin 26,880-40,960); 4 t*: 5 / 0 / 6 / 5
   (early sets end 35,840-38,400, five late sets begin 29,440-32,000); 16 t*: 0 / 0 / 0 / 16. Middle block:
   t*/4: 5 / 1 / 10 / 0; t*: 3 / 0 / 8 / 5; 4 t* and 16 t*: 0 / 0 / 0 / 16. So the hand-over at the last block survives
   a 16-fold range of coupling and sharpens toward step 30,000-38,000 as the coupling grows; at the middle block it is
   present only at the weakest coupling and is spread over 18,000-42,000.
3. **Same images.** The set before and the set after for the same class share most of their member images (overlap
   of the images with weight above 0.5 at each set's peak, intersection over union): automobile .92, truck .86, frog
   .81, ship .80, airplane .78, horse .70.
4. **Midpoint.** With equal spacing step 32,000 is also the middle of the chain, where a split of a chain is cheapest.
   With the `log` subset (62 checkpoints, middle near step 25,000) six of the ten late sets still begin at 32,000-34,560
   (automobile, horse, truck, ship, airplane, dog) and four at 21,760-24,320 (frog, deer, bird, cat). The same
   construction at the middle block does not split at the midpoint.

So: the two halves of training at the last block differ enough that, at the balance coupling, one set per class cannot
cover both; the images in a class's set stay largely the same. It is a change of the geometry around the first
learning-rate drop, located to within about 10,000 steps, not a sharp event at step 32,000 and not new groups of images.

**Sentence for the slide:** "At the last block, the class sets re-form around the first learning-rate drop: for each
class the set before and the set after share 70-92% of their images. At the middle block most sets run through all of
training."
(True at the balance coupling t*, where both sites are measured in their own units. Avoid "new sets appear" and
"at step 32,000 exactly".)

Not computed: one supra-Laplacian over (image, layer, checkpoint) triples. It would say at which layers a change in
training happens, instead of comparing two sites side by side.

## k-means clusters (added 2026-12-09; the talk's default; `?sets=seba` restores the SEBA files above)

The slides "Clusters Through Depth", "Clusters Through Training" and the Coherent Modes aside draw plain k-means on the
singular-value-scaled spectral coordinates, the same partitions that `sets_chi2.py` scores (its `kmeans` curves, same
seeds, same best-of-n starts; `retained` reproduces `chi2.json` to 5 digits). Made by `sets_kmeans.py` (depth, training;
`uv run --with torch --with numpy --with scipy python sets_kmeans.py`, about 20 s) and `sets_kmeans_modal.py`
(Coherent Modes; the operators live on the Modal volume; about a minute; then `python sets_kmeans.py cm`).
Same JSON fields and the same weights layout as the SEBA files, with these differences: weights are hard (0 or 255 =
inside or outside, so every pair is in exactly one cluster); `mass_by_slice` = `size_by_slice` = number of images in
the cluster at that slice; `span` = at least 20% of the peak, contiguous (a few stray images can keep `size_by_slice`
above 0 a slice or two outside it); `reliability` is null and every cluster has `kept: true`; the typical images are the
members nearest the cluster centroid at the peak slice (and at the span ends); clusters are ordered by centre of mass.
`k_means` in each file: `retained`, `frac_bound`, `class_chi2`, `class_frac`, the cluster sizes.

- `supra_sets_kmeans_k12.json`, `supra_sets_kmeans_k16.json`, `supra_weights_kmeans_k12.bin.gz`,
  `supra_weights_kmeans_k16.bin.gz`: depth, at t*, k = 12 (the default) and 16 (`&kmk=16`). Coordinates:
  `supra_coords.bin.gz`, unchanged. Retained χ² 1.059 (k=12), 1.148 (k=16).
- `train_sets_{b5,b9}_lin_kmeans_k{12,16}.json`, `train_weights_{b5,b9}_lin_kmeans_k{12,16}.bin.gz`: training, `lin`
  checkpoints. Coordinates: `train_coords_{b5,b9}.bin.gz`, unchanged. Retained χ² b5 1.029 / 1.126, b9 1.460 / 1.543.
- `cm_kmeans_sets.json`, `cm_kmeans_weights_{all,early,late}_k{8,10,12}.bin.gz`: Coherent Modes, averaged walk, ranges
  keyed `all_k10` etc. in the shape of `cm_sets.json`; the slide uses k = 10. Retained χ² (k = 8 / 10 / 12): all
  2.249 / 2.512 / 2.766, early 2.292 / 2.766 / 3.053, late 3.807 / 4.570 / 4.824.

Measured on the k = 12 training clusters (these are the numbers on the training slide). Last block: share of images in
their cluster's main class 0.30 at step 0, 0.32 at 30,720, 0.45 at 32,000, 0.54 at 33,280, 0.81 at 39,680, 0.75 at
64,000; occupied clusters 3, 5, 9, 9, 9, 8. At 30,720 there are three big mixed clusters (automobile + truck 392
images; airplane + ship 367; six animal classes 1,189). At 39,680 nine clusters; seven take at least 98% of their images
from one cluster at 30,720 (automobile .99, truck .98, bird .99, ship .99, dog + cat 1.0, deer 1.0, frog 1.0), the other
two 84% (horse) and 74% (airplane). Dog and cat stay in one cluster; at 64,000 one dog / cat / bird cluster is 33% one
class. Middle block: share in main class .33 at step 0, .34 at about 23,000, .42 from 30,000 to 64,000; four clusters end by
step 33,000 and seven begin between 15,000 and 32,000; 61% of images keep their cluster between 30,720 and 33,280.
This describes when the clusters change; it makes no claim that the learning-rate drop causes it.
