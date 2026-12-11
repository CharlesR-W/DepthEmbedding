# cg: centroid patching (is a cluster a coarse-graining of the computation?)

Plan: PLAN.md B1 with the binding revisions R-B1 and R-0 (2026-12-10). Code: `stage_cg.py` (what is computed, with
every convention in its docstring), `modal_cg.py` (Modal app `crw-depth-cg`, volume `crw-depth-xp-results`,
outputs under `/results/cg/`), `analyze_cg.py` (local summary to the facts file).

## Question and measured quantities
At source site l, replace an image's activation by the centroid of its cluster (and points on the line towards it),
run the rest of ResNet-20, and ask whether through-depth clusters are replaced more harmlessly than other groupings.

- Output change: KL(p_clean || p_patched), top-1 kept, for alpha in {0.25, 0.5, 0.75, 1}; centroid as the plain mean
  ("raw") and rescaled to the members' median norm ("resc"); a real member (medoid) as reference.
- Commutation defect for each set S of held-out images: |F_{l->m}(mean_l S) - mean_m S| / D_m at every later site m.
- Matching: clusters fitted on image set P (the published 2,000-image probe), scored on H (2,000 other CIFAR-10 test
  images, 200 per class). Cluster counts matched at the source site; random sets matched on size exactly, balls on
  size per image. Displacement and radius are matched in the analysis: (a) per image, KL after moving distance d
  towards the cluster centroid against KL after moving the same distance towards the random-set centroid (alpha
  curves, interpolated); (b) defect regressed on source radius and set size with a method offset.

## Pilot (step 1)
ResNet-20 seed 0, final checkpoint; source sites b2, b5, b8; k_l about 8 and 16. Methods: through-depth prefix
clusters (pairs, mainline; trajectories; site slice), random sets, k-NN balls, spherical k-means at l.
Go / no-go: any method separates from random sets on the matched measures.

## Full design (step 2, only if the pilot works)
Both seeds; source sites stem..b8; k sweep; full baseline list of R-B1; replication with clusters fitted on P2 and
scored on H2 (disjoint from P and H). Defect reported for source sites before b9 only (the suffix from b9 is affine).

## Decisions taken on the owner's behalf
- Primary through-depth clusters: the mainline pair k-means (membership = the pair at the source site); trajectory
  and site-slice k-means on the same coordinates reported beside it.
- Cluster count: the number of pair clusters with at least 5 held-in members at the source site, k_total raised
  until it reaches the target.
- Balls use cosine neighbours in the centred, normalised activations (what the graph sees); centroids in raw space.
- Compute: one L4/A10G container per source site, a few minutes each.

## Full design as run (2026-12-10)
- Run `fc-01M9HB5YGEFHD89G7KNCGCGN4N`: c10-s0 and c10-s1 (ResNet-20 seeds 0 and 1, step 64000) x {P->H, P2->H2} x
  source sites stem..b9 = 40 units, targets 8, 16, 32, 64, 128; all succeeded; about 2.0 L4-hours (about $2 with
  the pilot and smoke tests). Pilot code kept as `stage_cg_pilot.py`.
- Methods (definitions in the `stage_cg.py` docstring): td_pairs (primary, prefix), td_traj, td_site, td_full (full
  chain incl. logits; descriptive), persite, avgwalk (sites l-2..l), sph, pca (32 PCs), sc_act and sc_grad (Michaud
  et al. 2023 QDG spectral clustering, recipe checked against their repo `experiments/clustering-0`: unit-normalised
  vectors, A = 1 - arccos(C)/pi, sklearn SpectralClustering(affinity='precomputed', n_init=30); held-out images by a
  15-NN vote), ball, pixball, logit and class (references that use the output / labels), rand.
- At the stem there is no prefix chain: the reference partition (count and rand/ball sizes) is persite, and avgwalk
  equals persite.  The suffix from b9 is affine, so the defect at b9 is not used.
- Not done: multislice modularity (not cheap: a separate community-detection pass per k on a 12-layer graph);
  membership-retention measure.
- Raw activations saved for later work: `/results/cg/acts/<net>/<P|H|P2|H2>/<site>.npy` on volume
  `crw-depth-xp-results` (float32, rows follow `test_idx.npy`).

### After review (GPT-6.2-astra, 2026-12-10)

- **Added td_full_src.** It takes td_full's fit partition and assigns each eval image from its source activation
  only: the majority among its 15 nearest fit images by cosine.
  - Run separately as tag `src` (run fc-01M9HDZAXTC4RKNT279AGSAPFA, 36 units b1..b9, about 1.5 GPU-hours).
  - Outputs are in `/results/cg/units_src/`; `analyze_cg.py` merges them after checking that the td_pairs labels
    are identical.
- **Displacement matching** now interpolates both curves on a shared 7-point grid over their overlap, which makes it
  antisymmetric. The old version matched one curve's α-points against the other.
- **Defect** is pooled from the plain (raw) mean, because the rescaled mean has a spurious defect even through an
  affine suffix. The defect has no interval for ball sets, which overlap.
- **sc_act** is labelled as adapted from Michaud et al.: one centred source site and n_init=30, where upstream uses
  uncentred concatenated activations and n_init=5.
