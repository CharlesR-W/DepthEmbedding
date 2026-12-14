# RHM planted-structure test of SLaTE

**Question.** The Random Hierarchy Model (Cagnetta et al., arXiv:2307.02129; `papers/`, code in `rhm/upstream/`) generates
inputs from a known tree: class → s symbols → s² symbols → … → s^L input symbols, each symbol having m synonymous
productions. A trained CNN is reported to become invariant to synonyms layer by layer. Given only the activations of a
probe set, does SLaTE return the tree's partitions, at which sites, from which point in training, and which of its
settings does that depend on? How does this compare with per-site clustering and CKA?

## Planted answer
Probe set = a balanced subtree of derivations ("nested"): 8 classes × 4 depth-1 strings × 4 depth-2 strings × 16 inputs
= 2,048 inputs (L = 3). Planted partition at depth d: inputs sharing their depth-d string (8 / 32 / 128 groups of
256 / 64 / 16). A random (iid) probe set is the check that the nested design is not doing the work (only class and
depth 1 are testable there; deeper groups are singletons).

## Measured
- **Network ground truth (the paper's quantities):** test error; synonymic sensitivity S[site, depth] (Eq. 8).
- **Score.** For a partition of the probe inputs and planted depth d: **within-parent AMI** (the partition restricted
  to one depth-(d−1) group, against that group's children, averaged over parents; depth 0: ordinary AMI). Ordinary AMI
  is kept but is not a per-level score: a perfect partition at one depth scores 0.57–0.78 against the others.
- **SLaTE, mainline recipe** (union 15-NN kernel, t = t*, scale 'own', K = 24 modes, heat s = 1, sites = hidden layers +
  logits, k-means on (input, site) pairs): the partition induced at each site. Headline readout fixed in advance:
  K = 24, k = 32; the whole K × k grid and the number of clusters realised at each site are reported. Also, to separate
  the embedding from the clustering step: k-means on one site's slice of the coordinates with the planted number of
  groups ("oracle k"), and linear CKA of that slice with the planted indicators (raw, and with parent means removed).
- **Baselines, per site:** k-means on centred normalised activations and on K of the site's own walk modes (the kernel
  with no coupling between sites), both at oracle k and on the same k grid as the pairs; linear CKA(activations,
  planted indicators), raw and with parent means removed; CKA between sites.

## Varied
- Training step (4 checkpoints per octave, init → end) at P = 4 P₀, P₀ = n_c m^L; 3 seeds (grammar and init jointly,
  as in the paper). Training-set size P/P₀ ∈ 2^-4 … 2^3 (≤ 0.8 P_max) at the end of training (the paper's axis).
- SLaTE settings, one at a time around the mainline: kernel (knn 5/15/30/60, per-point perplexity 15/50), coupling
  t/t* (0.01 … 100), scale (own/none), sites (± input, ± logits); inside every setting, modes K ∈ {8, 24, 64, 192} and
  clusters k ∈ {8 … 256}; heat s ∈ {0, 1} at the default.
- Probe design: nested (4,4,16), (2,2,64), (8,8,4); iid.
- Second instance: L = 4 (probe 8 × 3 × 3 × 3 × 9 = 1,944).
- Architecture (added 14 Dec 2026): the CNN is the paper's tailored network (patch = stride = s, L layers, so each
  layer can merge only one tree level). The untailored control is the paper's deep fully-connected network (their
  Fig. 13), depth 6 > L, width 256, at P = 65,536 = 16 P₀ (it first reaches zero test error between 2 and 8 times the
  CNN's P); seed 0 through training, seeds 1 and 2 at the end.
- Baseline method (added 14 Dec 2026): the averaged operator M̄ = mean_ℓ (I + P_ℓ)/2 on the same 15-NN graphs
  (I − M̄ is the averaged normalised graph Laplacian; CoherentModes' "dynamic" operator), first K non-trivial
  eigenvectors, k-means with k clusters (CoherentModes uses SEBA; k-means here so both methods share the clustering
  step). Blocks: all default sites, and each adjacent pair of sites.

## Controls with known answers
Untrained network (step 0). Networks trained with P ≪ P₀ (fit the training set, do not generalise). Inputs relabelled
independently at every site (per-site spectra unchanged, correspondence destroyed), solved at its own t* and at the
unpermuted t. Probe inputs shuffled (k-NN ties are broken by array order), a second shuffle as a repeat. Sampler = the
authors' data set (`test_rhm.py`).

## Replication (before trusting anything else)
1. Test error vs P for s = 2: L = 2 (v = m = n_c = 8); L = 3 (v = m = n_c ∈ {4, 6, 8}; v = n_c = 8 with m ∈ {4, 6}).
   Reader sentence: "the P at which the error falls below 10% of chance (the paper's P*, Eq. 7) is proportional to
   P₀ = n_c m^L" (paper Figs. 3–4). 3 seeds (paper: 10).
2. Sensitivity vs P for L = 3, v = 8 (paper Fig. 6): "invariance to depth-d synonyms appears one layer above, at the
   same P for every level".

## Figures
1. Schematic: the tree, the nested probe set, which site is expected to hold which partition.
2. Replication: test error vs P/(n_c m^L); sensitivity vs P.
3. Main: site × planted-depth heatmaps of within-parent AMI at init / mid / end, for SLaTE pairs, SLaTE slice,
   own-walk modes, activations k-means.
4. Training time: for each planted depth, recovery vs step (SLaTE, baselines, CKA) with test error and sensitivity.
5. Settings: recovery vs each varied setting at the end of training (dot plots), seeds shown.
6. P axis: recovery at the end of training vs P/P*.

## Decisions made on the user's behalf
- Authors' CNN and rules; forward pass rewritten as a strided convolution (same function, tested) for memory.
- Width 256 (paper: 256–512). Bias on, momentum 0.9, 5e-4 mean-square penalty: the code's defaults (paper silent).
- Within-parent AMI as the headline score (GPT review: plain AMI credits a level for its ancestor). Oracle k only in
  the "slice" and oracle baselines, never in the pairs score; pairs and baselines are also compared at equal k.
- Sensitivity uses the paper's exchange (always a different production; the authors' code can leave some unchanged)
  and the exact all-pairs denominator. Input encoding is the code's (1, −(v−1)^-½), not exactly unit variance.
- Stop rule: the paper's train loss 1e-3 is not reached with the code's penalty (loss levels near 2e-3), so training
  also stops when the network interpolates and the loss has fallen < 5% in ten epochs; cap 150 epochs.
- Nested probe as the main probe set (alternative: iid only, which can test two levels).

## Cost
Prices (modal.com/pricing, 2026-12-14): T4 $0.54/h; an analysis container (T4, 4 cores, 16 GiB) ≈ $0.86/h.
Measured on seed 0 (run `20261214-130432`): training 8–120 s per network; analysis 55–75 s per setting per
checkpoint (default sweep, 3 settings ≈ 164 s; full sweep ≈ 520–860 s). Seed 0 in total 4.5 container-hours ≈ $3.90.
Analysis, not training, sets the cost. Remaining plan: two more seeds at 16 checkpoints with the full sweep at the end
only (≈ $0.85 each), replication grid of ~144 training runs (≈ $1.50), L = 4 instance and P-axis end points (≈ $1):
expected ≈ $4, upper bound $6, ~25 min wall-clock. Not launched until agreed.
Actual: the remaining plan cost ≈ $2.30 (run `20261214-142927`). The two additions: averaged-operator pass over the saved
checkpoints ≈ $0.70 (≈ 35 s per unit), fully-connected pilot ≈ $0.15, fully-connected time axis projected ≈ $1.70
(the default sweep takes ≈ 325 s with 7 coupled sites against 164 s with 4).
