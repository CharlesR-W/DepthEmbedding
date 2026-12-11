# Ends only: the depth embedding from the first site and the logits

2026-12-10. Requested by Charles: "do the depth embedding for a model, but do not consider any of the internal
layers, only the first embedding and the logits, so we simply have the two graphs which we couple together."
Their answers to my questions: the goal is **do the inner layers matter?**; ResNets for now; the first site is "the
first embedding and/or pixel space"; networks are the primer's CIFAR set.

Revised after an independent critique (GPT-6.2 Astra, same day); its points are marked [critique].

## Question

If the joint operator is built from two sites only (first site and logits, one coupling link between them), are the
maps it gives at those two sites the same as the first and last frames of the full-depth embedding of the same
network? Equivalently: how much of what the viewer shows at the two ends is put there by the inner layers?

Two different things can change when the chain is shortened, and the page must keep them apart [critique]:
(a) the inner layers' graphs are no longer evidence; (b) the chain is shorter, so the coupling rule `t*` and the
number of links between the ends change. "Shortened viewer construction" (each chain at its own `t*`) answers what a
user would get; the **interior-replaced** chain below isolates (a).

## Networks and sites

ResNet-20, -32, -56 (`resnet{20,32,56}-relu-seed{0,1}`), final weights (step 64000), the 2,000 CIFAR-10 probe images.
Native chains have 12, 18 and 30 sites (stem, every residual block, pool, logits; `data/stnets/*/info.json`,
`upstream/spectral_align/nets.py`), 13/19/31 with pixels prepended. VGG-16 is out of scope.

Kernel and operator as in the live viewer: `xp/dm.py: knn_kernel` (union 15-NN, Sinkhorn, lazy), `xp/xlib.py:
fit_op` (relative site units `c_l`). Exact walk sources and probe-order checks: `README.md` (around line 94),
`spacetime_nets_modal.py` (around line 135). Pixels site: centred-cosine Gram of the flattened normalised probe
images.

## Chains

| Name | Chain | Coupling | Purpose |
|---|---|---|---|
| `full` | native chain | own `t*` | reference; must reproduce the viewer's shipped frames |
| `ends` | stem, logits | own `t*` | the requested experiment, as the viewer would build it |
| `ends@tfull` | stem, logits | the full chain's `t` | same link strength as each link of the full chain |
| `ends@gap` | stem, logits | `t_full * tau_1(L) / 2`, `tau_1(L) = 4 sin^2(pi/2L)` | same cost of the cheapest depth-only mode |
| `ends` sweep | stem, logits | `t* x {1/16, 1/4, 1, 4, 16}` | sensitivity; its maximum is an in-sample upper envelope, labelled so |
| `interior-replaced` | native length L: first half copies of the stem walk, second half copies of the logits walk | the full chain's `t` | same length and coupling as `full`; only the interior graphs differ |
| `own` | each end site alone | none | what each end says by itself |
| `kept-n` | evenly spaced subsets of 2, 3, 4, 6 sites and the native length, ends always kept | own `t*` | how many sites are needed |
| pixel variant | `full+pix` (pixels prepended) against `pix, logits` | as `full` / `ends` | first site = pixel space; the pixels-alone map is the same for every network |

## Measured quantities, at each end site, against `full` at the same site

K = 8 is the stated setting (the viewer's default); K = 3 and 16 as sensitivity. Compute K + 1 modes everywhere and
record the eigenvalue gap at the cutoff, solver residuals and the singular values of each end frame; where the
cutoff splits a near-tie, rerun with the whole band included as a sensitivity [critique].

1. **Neighbour agreement** (headline): share of an image's 15 nearest neighbours (self excluded) in map A's frame
   (Euclidean, K coordinates) that are among its 15 nearest in map B's frame. Report the mean and show the
   distribution over images; no bootstrap interval, since the images share fitted graphs [critique]. Exact chance:
   15/1999, checked by randomly relabelling a fitted frame.
2. **Residual after one rotation**, joint maps only: the primer's residual (reuse the viewer's definition), one
   K x K orthogonal map fitted over both end sites after per-frame normalisation. Not reported for `own`, whose two
   ends have independent gauges; `own` frames are aligned site by site for display only, and labelled so [critique].
3. **Subspace overlap** with rank-aware bases (SVD with a tolerance, not unpivoted QR), reporting the rank.
4. **Class purity** of each frame (share of 15 neighbours with the image's own class).

## Reference scales and controls

- **Another seed**: `full` of seed 0 against `full` of seed 1, one pair per architecture, shown once. Context for
  size, not an equivalence margin [critique].
- **Identical sites** (known answer): chains of 2 and of L copies of the stem walk. Modes are products with energies
  `h_i + t tau_j`; at `t*` the first eight contain only five distinct image directions (as `test_spacetime.py`
  already exercises), so the control is run at a `t` with `h_1 + t tau_1 > h_K`, where the first K modes are the
  stem's own first K eigenvectors in both chains and overlap is 1 to solver tolerance. Also predict the product
  spectrum and rank at `t*` analytically and confirm it [critique].
- **Broken match**: `ends` with rows and columns of the logits walk permuted together, the permutation undone before
  scoring that end by original image id; five permutations. Stated expectation: agreement with `full` at each end
  falls to about `own`'s (the coupling carries no information), not to chance [critique].
- **Reproduction**: `full`'s end-frame geometry against the viewer's saved frames for the same network (allowing for
  quantisation), by neighbour agreement and residual; eigenvalues alone cannot detect a common image permutation
  [critique].

## Figures (x, y, facets; then the sentence the reader should be able to say)

1. **Diagram.** The network as a row of sites, the two kept ones highlighted, one link drawn.
2. **Main, interactive.** First-site and logits frames of ResNet-20 seed 0 as 2-D clouds coloured by class; toggle
   full depth / ends only / each site alone. Beside each panel, that end's 8-D neighbour agreement with full.
   Hovering an image highlights its neighbours in the full map and marks which are kept and lost [critique].
   "With only the two ends, the picture at the logits is ___ and at the first site is ___."
3. **Summary.** x: comparison (ends only, interior replaced, each site alone, broken match, another seed); y:
   neighbour agreement with the full map; one mark per network; facets: first site, logits. "Dropping the inner
   layers changes the end frames ___; of that, ___ is the shorter chain and ___ is the missing graphs."
4. **Sites kept** (folded). x: number of sites kept up to the native length; y: agreement at the ends; line per
   network.
5. **Coupling** (folded). x: coupling as a multiple of `t*`, with `ends@tfull` and `ends@gap` marked; y: agreement.
6. **Pixels instead of stem** (folded). Figure 3 for the pixel variant.

## Decisions made on Charles's behalf (alternative in brackets)

- Headline metric is neighbour agreement at K = 8 [the primer's residual; reported as well].
- Logits enter as a site by the same centred-cosine rule as every other site, as in the viewer [softmax
  probabilities with a Hellinger kernel].
- Both seeds of each ResNet are run; VGG-16 dropped.
- Interior-replaced uses half stem copies, half logits copies [other arrangements].
- No new viewer group; the page's toggle shows the two-site maps [add two-site chains to the viewer picker].

## Unit of work, compute, cost

One unit per network (six). Site Grams from Modal volume `cm-cifar-coherent` or re-extracted the way
`baseline_embed_modal.py` does; largest system 31 x 2,000 = 62,000 unknowns. CPU on Modal with the volume mounted
(no Gram download to the VPS, whose data disk is at 88%); results a few MB per network. Projected spend under $2,
wall-clock under an hour. A short GPU job only if Grams must be re-extracted.

## Deliverable

A story page in the live site's Experiments tab (`site/xsite/AUTHORING.md`, `experiment-notebooks` skill), numbers
audited by `site/xsite/check_numbers.py`, deployed.
