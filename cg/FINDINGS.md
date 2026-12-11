# cg findings (centroid patching, full design, 2026-12-10; revised after GPT-6.2 review)

Data: `cg/results/pooled.json` (sha256 c254545a…), from `cg/analyze_cg.py` over the 40 main units plus the 36
td_full_src units (`units_src`, run fc-01M9HDZAXTC4RKNT279AGSAPFA). The per-unit summary `cg/out/summary.json`
(20 MB) is not committed.

Replicates: 2 ResNet-20 seeds × 2 disjoint fit/score splits = 4. The two seeds reuse the same images, so the 4 are
not fully independent.

Statistics: numbers are means over the 4 replicates. "n/4" counts the replicates whose conditional 95% bootstrap
interval (images resampled, partitions held fixed) excludes 0 in the stated direction.

Main measure: the displacement-matched log KL ratio (natural log), with both curves interpolated on a shared 7-point
displacement grid over their overlap. −1 means KL is e times smaller at equal distance moved. Raw-mean centroids
unless stated; norm-rescaled ones tell the same story.

Layers: stem = layer 1, b_k = layer k+1. Cluster count: "k ≈ 32" means target 32; the actual k_l is the prefix
clusters' count (32–41).

1. **Where the measure separates groupings from random.** Against random sets (the td_pairs partition with labels shuffled: the same size distribution as the prefix
   clusters, not each image's or each method's own cluster size; the displacement matching carries the comparison):
   - **Layers 1–3 (stem..b2):** no unlabelled grouping beats random. At the stem they are worse (+0.9 to +1.7).
   - **Layer 4 (b3):** some groupings already beat random at k ≈ 128 (4/4): prefix −0.17, per-site −0.24,
     activation-space spectral clustering (adapted Michaud) −0.27, balls −0.47.
   - **From layer 5 (b4) on, at k ≈ 32:** every activation-space grouping beats random 4/4 (all 60 grouping × layer
     cells from b4 to b9, counting td_full_src; pixel balls and output/label groupings excluded). Not at every k: at k ≈ 8, b4 balls are clear in only 2/4.
   - **Layer 9 (b8), k ≈ 32:** −2.5 (td_traj) to −4.8 (td_full_src); per-site −4.4; td_full −5.3.

   Groupings that use the labels (logit k-means, the true-label gradient clustering) are below random from layer 2.
   Top-1 kept at α = 1: random 0.10 everywhere. Clusters: 0.09–0.15 up to b3, then rising. At b8, k ≈ 32: prefix
   0.61, per-site 0.67. At b9 about 0.92–0.95, but trajectory concatenation keeps only 0.65.

2. **Through-depth prefix clusters (td_pairs) show no consistent advantage over per-site clusterings.**
   They are not uniformly worse either: at b5, k ≈ 32, they beat spherical k-means 4/4 (+0.37).
   - **Per-site:** the site's own walk modes (persite) are gentler than td_pairs from b4 on: −0.1 to −0.8, usually
     3–4/4 (b8 at k ≈ 32: −0.83, 4/4).
   - **Prefix coordinates at l alone:** k-means on these (td_site) is indistinguishable from td_pairs.
   - **Spherical and PCA k-means:** spherical k-means and the averaged-walk modes sit within about ±0.4 of td_pairs.
   - **Trajectory concatenation:** td_traj is the harshest unlabelled grouping: +0.5 to +2.6 against td_pairs from
     b4.

3. **Michaud et al. 2023 spectral clustering, adapted.** The affinity A = 1 − arccos(C)/π with
   SpectralClustering(n_init=30). We use one source site and centred, row-normalised activations, where upstream's
   activation variant (as read by the first reviewer; not re-verified) concatenates uncentred activations with n_init=5.
   - **On activations (sc_act):** level with td_pairs (within about ±0.7, sign varies), gentler at b7–b8.
   - **On per-sample loss gradients (sc_grad; true label; BatchNorm excluded):** gentler than td_pairs at b5–b7 for
     k ≈ 32–128 (−0.5 to −1.2), but harsher at b9 at every k (+0.9 to +2.7) and at b8 for k ≤ 16.

4. **Balls and pixel balls.**
   - **Balls** (each scored image's own nearest fit neighbours at l, sized by that image's td_pairs cluster; one
     neighbourhood per image, so no fixed cluster count): gentler than td_pairs at
     b5–b8 for k ≈ 128 (−0.5 to −0.95, 4/4); smaller and mixed at k ≤ 32 (largest: b7, k ≈ 32, −0.51).
   - **Pixel-space balls:** much weaker than any activation-space grouping, but still below random from b4 to b8
     (−0.1 to −0.9).

5. **Clusters fitted on the whole trajectory.**
   - **td_full** (pair clustering on stem..logits; eval images assigned using their later layers and logits too) is
     an output-informed reference. From b6 it is 1–1.8 gentler than td_pairs, approaching logit k-means.
   - **td_full_src** keeps td_full's fit partition but assigns each eval image from its activation at l alone: the
     majority among its 15 nearest fit images by cosine.
     - Still gentler than td_pairs from b5/b6 to b8: b6 −0.35, b7 −0.83, b8 −1.19 at k ≈ 32 (4/4).
     - Also beats per-site at b7–b8 (difference of means, about −0.3 to −0.4).
     - Top-1 kept at b8, k ≈ 32: 0.76, against prefix 0.61 and per-site 0.67.
     - At b9 the advantage disappears.

   So a partition that knows where images go, yet can be read from the current layer, does coarse-grain the rest of
   the network better than any per-site or prefix partition.

   Caveat: td_full's cluster count is not forced to equal k_l, and is sometimes larger (e.g. 84 against 77). The
   measure is displacement-matched, but the counts are not exactly matched.

6. **Commutation defect at the logits** (raw; the mean of the images' logits against the logits of the patched
   mean; relative to random sets; k ≈ 32): about 0.65–0.82 across the activation groupings at b5–b6, about 0.9–1.0
   at b7, 1.2–1.5 at b8, and 1.3–1.5 at b1–b3. No grouping stands out. Logit groupings are higher (worse)
   everywhere. Ball sets overlap, so their set bootstrap is not valid; the defect has no interval here.

7. **Geometry caveat.** At α = 1 the median displacement over images is 0.71–1.03 D_l (raw) for every grouping, site and k (the page quotes 0.73–0.99 for its narrower set), so replacing an
   activation by its cluster's centroid is a large move in raw activation space. The comparison is therefore about
   which direction hurts least at equal distance, not about centroids being near their members.

Compute: main run about 2.0 GPU-hours, src pass about 1.5 (L4/A10G). About $3–4 in total.

## One partition at every layer (carry experiment, 10 Dec; SPEC_carry.md, results/carry.json)

Pre-registered verdict, rule W: **against** for a1, a1_nl, a2 and a2_nl, at k = 32 and k = 10, in 4/4 replicates.
In every leave-one-out selection, the best single carried layer is layer 10's clustering (b9), and it beats every
through-depth arm on both mean and worst-layer regret. Numbers below are regret against the layer's own clustering,
k = 32, as mean / worst over layers 2–10:

| arm | regret |
|---|---|
| layer 10 carried | −0.84 / 0.00 |
| logit k-means | −0.81 / −0.12 |
| a1 | −0.16 / +1.50 |
| a2 pairs | −0.30 / +0.15 |
| PCA | −0.33 / +1.35 |
| avg walk | −0.36 / +1.57 |

- A carried layer m never does worse than the own clustering at layers before m (36/36 cells below 0). It always
  does worse at layers after m: carried one layer forward, the regret is about +0.5. "Later is better" is not
  strict: layer 9's clusters beat layer 10's at layers 4–6.
- Layer 10's row is the only carried row with no cell above 0. No through-depth arm beats layer 10 in any cell
  except the averaged walk, marginally, at layers 4–6. Removing the logits does not hurt the pairs arm.
- Note: analyze_carry's regret_vs_distance mixes forward and backward carries; the page uses forward-only.
- Every arm's worst layer is 10.
- Without the logits, the path arms do worse.
- Labels voted from layers ≤ l agree with the whole-path labels for about half the images.
- Control: the permuted copy of b5 reproduces b5 to within 1e-7.

Reading: the patching measure rewards grouping by downstream fate, so the partition nearest the output is the best
coarse-graining everywhere. A through-depth partition gains nothing over it. This bears out the premise for this
measure.

Cost: about 0.5 GPU-hour on L4, under $1.
