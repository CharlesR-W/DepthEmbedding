# One partition at every layer (cg follow-up, 2026-12-10)

## Question

Is a single through-depth partition of the images a reasonable coarse-graining at every layer at once, where a
clustering fitted at one layer is good only near that layer?

The measure is unchanged from cg/SPEC.md. Fix a partition. At each source site l in b1..b9 (page layers 2–10):
1. move each held-out image's activation at l a fraction α ∈ {.25, .5, .75, 1} of the way to its cluster's fit-set
   average at l;
2. run the rest of the network;
3. score the displacement-matched log KL ratio against random sets, on a shared 7-point grid, plus top-1 kept at
   α = 1.

Plain-mean centroids only. Replicates: 2 ResNet-20 seeds × 2 disjoint fit/score splits (P-H, P2-H2), as before.

## Partitions (k = 32 and coarse k = 11; class labels at the coarse setting only)

- **a1, through-depth (image level).** k-means on the image's whole-path SLaTE coordinates (full chain stem..logits,
  the heat-weighted joint modes, all sites concatenated). One partition.
- **a2, through-depth (pairs, mainline).** One k-means on (image, site) pairs over the full chain, read at each l.
  This is a consistent family rather than one partition; it is the object the talk uses. k_total is chosen once so
  that the median number of kept clusters over b1..b9 is at least k.
- **b_m, layer m carried everywhere.** k-means on layer m's own walk modes (persite coordinates), m ∈ stem..b9, used
  unchanged at every l. This gives the matrix score(m → l).
- **c, PCA path.** k-means on the concatenation of per-site PCA coordinates: 32 PCs per site, stem..logits, each
  block scaled to unit total variance. No graph.
- **d, averaged walk.** The walk averaged over all 12 sites with no coupling; top 24 eigenvectors, heat-weighted;
  k-means.
- **e, answer-using references.** True classes (coarse only) and k-means on the logits.
- **f, random.** Each partition's own fit and score labels, shuffled. These sets have that partition's size
  distribution.

## Revised after GPT-6.2-astra critique (before any result was seen); supersedes the sections below where they differ

- **k = 32 and k = 10** (10 = CIFAR-10 classes).
- **Every whole-path arm (a1, a2, c, d) also runs without the logits** (suffix `_nl`, chain stem..pool), so a
  benefit of depth can be told from a benefit of grouping by the output being scored. Logit k-means (e_logit) is a
  competitor under the same rules.
- **The main test is rule W**: each score image keeps one label at every layer. The prefix rule P and the
  layer-only rule S answer a second question, whether the partition can be read off the layers so far. They are
  reported with their agreement with W.
- **Regret is a direct paired comparison** (displacement-matched, shared grid) of partition X against b_l, the
  layer's own clustering, at each l under the same rule. It is not a difference of two scores against random. The
  diagonal b_l → l is 0 by construction; it is a reference, not an optimum.
- **Random comparators:** 2 shuffles per cell, score averaged.
- **Known-answer control:** ctl_perm is b5's partition with permuted cluster ids. Its regret must equal b_b5's at
  every l, and be exactly 0 at l = b5.
- **Pairs family:** retained clusters per site and the dropped fit images are recorded.
- **Reports:** the identity of the worst layer, per-layer regret, a b4..b9 (layers 5–10) summary, and regret
  against |m − l| for the carried layers.

### Verdict (pre-registered, rule W, per k)

For partition X in replicate r:
- R̄(X) = mean over l in b1..b9 of the mean regret;
- R_max(X) = the maximum over l.

B* is the carried layer b_m with the lowest R̄ (and separately the lowest R_max), chosen on the other three
replicates and evaluated on r (cross-replicate selection).

- **Against the through-depth partition a1:** B* is at least as good as a1 on both R̄ and R_max (replicate mean of
  a1 − B* ≥ 0 on both); or c or d on the same chain is at least as good as a1 on both.
- **For:** a1 beats B* on both summaries in at least 3/4 replicates, and beats c and d on at least one summary in
  at least 3/4 without being worse on the other (replicate mean).
- **Mixed:** anything else.

"Reasonable at every layer" means R_max ≤ 0.5, i.e. at most about 1.65 times the own-layer clustering's KL at equal
displacement. The same verdict is reported for a1_nl, which is the cleaner test of depth, and for a2 / a2_nl.

## Held-out assignment (the information used)

- **W, natural rule.** Uses the whole path; for b_m, only layer m.
  - a1: nearest centroid of the image's Nyström whole-path coordinates.
  - a2: nearest centroid of its pair coordinate at l on the full chain, which uses all sites via the extension.
  - b_m: its Nyström coordinate at m.
  - c: projection.
  - d: mean of Nyström rows.
  - logits: its logits.
  - class: its label.
- **P_l, prefix rule (only layers ≤ l).** The same rule for every partition: majority among the 15 nearest fit images
  by mean cosine over sites stem..l (centred, unit-normalised activations), tie broken by the nearest. The fit
  partition is unchanged; only the score images' labels change.
- **S_l, layer-l-only rule.** The same vote using site l alone.

## Summaries

For each partition and rule:
- the mean and the worst (maximum) score over l = b1..b9;
- the same two summaries of the regret: score(partition, l) − score(b_l, l), i.e. against the layer's own clustering
  at that layer, under the same rule.

Figure: the heatmap of score(m → l) for b, with the rows of a1, a2, c, d and the references beside it.

## Pre-registered outcome against the through-depth map

[Superseded: the revised section above makes W primary.] Under the prefix rule P (originally the main rule; W shows how much comes from looking ahead), with "at least as good" meaning
no worse on the replicate-mean summary:
- **Against:** some single b_m is at least as good as a1 on both the mean and the worst regret.
- **Against:** c or d is at least as good as a1 on both.
- **For:** a1 is better than every b_m on at least one of the two summaries, in all 4 replicates, and no b_m is
  better than a1 on both.
- **Mixed:** anything else is reported as mixed. a2 is judged the same way, separately.

## Compute

One Modal unit per (net, split) = 4 units on L4. Expected under an hour of GPU in total, under $1.
