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

1. **Soft overlap is close to a monotone rescaling of hard overlap.** Over the 15 pairs of networks × 12 layers,
   Spearman ρ(hard15, row15) = 0.999, ρ(hard15, glob15) = 0.998; 198 (row) and 220 (glob) of the 16,110 pairs of cells
   change order, and within layer 10 alone ρ = 0.91. Values are higher (seed pair: 0.72 → 0.90 at layer 1, 0.22 → 0.35
   at the logits), part of which is a higher chance level (free permutation: 0.008 hard, 0.03 soft at layer 1). The two
   soft rules agree to about 0.03.
2. **Hard overlap was not noisy on this probe.** Across the four disjoint 500-image subsets of one random partition, the
   sample standard deviation (median over pairs × layers) is 0.0075 for hard15 and 0.0079 for row15; largest 0.020 and
   0.025.
3. **Both rise with the neighbourhood size as a fraction of the probe.** Seed pair at the logits, s = 15: 0.22 with
   2,000 images, 0.33 with 1,000, 0.48 with 500 (hard); 0.35, 0.47, 0.63 (row). Over the seven (N, s) settings in order
   of s/N, hard rises at every step in 178 of 180 cells; no two settings share s/N, so this does not show that s/N alone
   sets the overlap. At s = 150 of 2,000 the seed pair's large late fall in hard overlap mostly goes (0.82 at layer 1,
   0.63 at layer 9, 0.73 at the logits) and the within-class permutation reference rises to 0.53; soft overlap at
   s = 150 still falls from layer 9 to the logits (row: 0.87 → 0.83).

Independent recomputation (GPT, 2026-12-19) reproduced the saved scores to 1e-5.
