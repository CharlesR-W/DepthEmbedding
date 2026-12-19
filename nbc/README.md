# nbc/: does a soft cutoff change neighbour overlap between networks?

Pilot, 2026-12-19. The archived pages (`x1-data`, `ae-objective`, `pre-pipelines`) compare networks by hard
15-nearest-neighbour overlap, mean_i |N_A(i) ∩ N_B(i)| / 15. This directory recomputes it with soft weights, the
Bhattacharyya coefficient of two neighbour distributions,

    BC_i = Σ_j sqrt( p_A(i, j) · p_B(i, j) ),    score = mean_i BC_i,

on the six "Across Training Data" ResNet-20s (cosine Grams in `data/cms/gram/`, N = 2,000 CIFAR-10 test images, 12
layers). Three rules for p, each at neighbourhood size s = 15, 50, 150:

- `hard<s>`: uniform on the s nearest images (BC is then exactly the hard overlap);
- `row<s>`: p(i, j) ∝ exp(−β_i d_ij), β_i set so that row i has perplexity s;
- `glob<s>`: p(i, j) ∝ exp(−β d_ij), one β per network and layer, set so that the mean row entropy is log s.

Run (CPU, about 15 minutes): `uv run --with numpy --with scipy python nbc/run.py scores sub summary`;
figures: `uv run --with numpy --with scipy --with matplotlib python nbc/figs.py`.

Outputs in `nbc/out/`: `scores.npz` (all pairs of networks × all pairs of layers, the free and within-class permutation
references, per-image values against the reference network), `sub.npz` (same-layer scores recomputed inside disjoint
random subsets of 1,000 and 500 probe images), `summary.json` (what the site report reads).

## What came back

1. **Soft overlap is a monotone rescaling of hard overlap.** Over the 15 pairs of networks × 12 layers, Spearman
   ρ(hard15, row15) = 0.999, ρ(hard15, glob15) = 0.998. Values are higher (seed pair: 0.72 → 0.90 at layer 1,
   0.22 → 0.35 at the logits), the curves through depth have the same shape, and the two soft rules agree to 0.03.
2. **Hard overlap was not noisy.** Across four disjoint 500-image subsets the standard deviation is 0.008 for hard15
   and row15 alike, about 1% of the range the statistic covers.
3. **Both depend on the neighbourhood size as a fraction of the probe.** Seed pair at the logits, s = 15: 0.22 with
   2,000 images, 0.33 with 1,000, 0.48 with 500 (hard); 0.35, 0.47, 0.63 (row). At s = 150 of 2,000 (a class has
   200 images) the seed pair no longer falls in the late layers (hard: 0.82 at layer 1, 0.73 at the logits), and the
   within-class permutation reference rises to 0.53.
