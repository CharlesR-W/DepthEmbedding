# PRE: published pretrained networks at 224 px (2026-12-03)

Exploratory. Request (user, 2026-12-03): include DINO; the ImageNet comparison is unsatisfying because our
ImageNet-32 ResNet-20 reaches only 24% top-1; "not married to a ResNet or to training our own", "similarly for the
autoencoders". Fixed by the user: use published pretrained weights; compute on two probes and put the
upsampled-CIFAR one in the viewer first; ViT sites read the class token; MAE carries a note that its class token gets
no direct loss; the ImageNet-32 and autoencoder entries get a pointer to this one. Everything else below was decided
on the user's behalf. Revised after review by GPT-6.2 Astra (last section).

## Question and measured quantity

On the same images, where through depth do published checkpoints of one architecture agree about which images are
neighbours, and how does that depend on how each was trained?

This is a comparison of published training pipelines, not an isolated effect of the objective. Within a family the
checkpoints share the architecture, the training images (ImageNet-1k) and the input resolution; they differ in loss
and also in augmentation, optimiser, schedule length and, for MAE, in what the encoder sees during training. The
matched-recipe question (only the loss differs) is the one the 32 px autoencoder entry answers; this entry
complements it with strong networks.

Per site l and pair of networks A, B, on one probe of N = 2,000 images:

- neighbour overlap: mean over images of |N_A,l(i) ∩ N_B,l(i)| / 15 (15 nearest by centred cosine). Two references:
  global chance, 15/1999, and the pair's own class-only expectation E_AB,l, the overlap expected if each network
  kept its neighbour counts between every ordered pair of classes but chose the images within them at random. It is
  computed exactly, not by resampling: for each ordered class pair (c, d), the product of A's and B's directed edge
  counts from c to d divided by the number of distinct ordered image pairs (c, d), summed and divided by 15 N. E
  differs from pair to pair (it would be 15/49 on `inval` and 15/199 on `c10up` only for perfectly separated
  classes), so every curve is shown with its own: as overlap minus E_AB,l in a second row of each overlap figure;
- label readout of one network: share of an image's 15 neighbours with its own label (chance 49/1999 on `inval`,
  199/1999 on `c10up`; each panel draws its own chance line);
- supporting: "CKA" as `stage_compare` defines it (linear CKA of the probe-centred, row-normalised features), with
  its permutation reference shown, since that reference is not zero.

Neighbour overlap and the readout are computed from each site's activations directly; no operator is involved. The
viewer shows each network's through-depth modes (kNN-15 walk, relative site units, t = t*) from the unchanged
estimator `xlib.fit_op`, as illustration.

## Networks (weights are downloaded, nothing is trained)

Core, ImageNet-1k training images throughout:

| Family | Name | Weights | Trained with | Score to check against |
|---|---|---|---|---|
| ResNet-50 | `r50-sup-tv1` | torchvision `IMAGENET1K_V1` | labels | own classifier, 76.13 |
| ResNet-50 | `r50-sup-tv2` | torchvision `IMAGENET1K_V2` | labels, long recipe with mixing | own classifier, 80.86 |
| ResNet-50 | `r50-sup-a1` | timm `resnet50.a1_in1k` | labels, binary cross-entropy, LAMB | own classifier, 80.38 |
| ResNet-50 | `r50-dino` | hub `facebookresearch/dino` `dino_resnet50` | DINO v1 | authors' linear head, 75.3 |
| ResNet-50 | `r50-swav` | hub `facebookresearch/swav` `resnet50` (its `fc` is random and unused) | SwAV | authors' linear head, 75.3 |
| ResNet-50 | `r50-vicreg` | hub `facebookresearch/vicreg` `resnet50` | VICReg | none loaded (73.2 linear, published) |
| ResNet-50 | `r50-init` | torchvision default init, seed 0 | nothing | none |
| ViT-B/16 | `vitb-sup-deit` | timm `deit_base_patch16_224.fb_in1k` | labels | own classifier, 81.98 |
| ViT-B/16 | `vitb-sup-augreg` | timm `vit_base_patch16_224.augreg_in1k` (mean/std 0.5) | labels, other recipe | own classifier, 79.15 |
| ViT-B/16 | `vitb-dino` | timm `vit_base_patch16_224.dino` | DINO v1 | authors' linear head, 78.2 |
| ViT-B/16 | `vitb-mae` | timm `vit_base_patch16_224.mae` (encoder only, run on the full image, no masking) | masked reconstruction | none loaded (67.8 linear, published) |
| ViT-B/16 | `vitb-init` | timm default init, seed 0 | nothing | none |

Other training data (a separate comparison, never drawn as members of the core):

| Name | Weights | Notes |
|---|---|---|
| `vitb-dinov2` | timm `vit_base_patch14_dinov2.lvd142m`, `img_size=224` | LVD-142M; 14 px patches, so 256 patch tokens; distilled from a larger teacher |
| `vitb-dinov3` | timm `vit_base_patch16_dinov3.lvd1689m`, `img_size=224`, `global_pool='token'` | LVD-1689M; four register tokens; distilled |
| `vitb-clip` | timm `vit_base_patch16_clip_quickgelu_224.openai` | 400M image-text pairs; the QuickGELU variant matches OpenAI's weights |

Extras for LayerSpace (stored like the rest; outside this entry's figures except the final-site atlas): torchvision
`resnet18`, `resnet101` (`IMAGENET1K_V1`); timm `convnext_tiny.fb_in1k`, `convnext_base.fb_in1k`,
`deit_small_patch16_224.fb_in1k`, `vit_small_patch16_224.dino`, `vit_small_patch14_dinov2.lvd142m`,
`vit_large_patch14_dinov2.lvd142m`. The CLIP ResNet-50 tower is dropped (different stem and attention pooling).

- Shared by the trained core checkpoints of a family: the nominal backbone and the training corpus (not details
  such as MAE's fixed positional embeddings); shared by everything: input pixels, kernel, estimator.
- Replicate: none. Published seed pairs of supervised ResNet-50 exist (Hooker et al.'s TensorFlow checkpoints), but
  no compatible pair is included: converting and validating them is a task of its own (listed as a follow-up). The
  three supervised ResNet-50s and two supervised ViTs are different recipes; each pair is drawn as its own curve, as
  a reference for "labels, trained differently", not as an uncertainty band or a bound. The untrained network is a
  reference too. Results are descriptive.

## Sites and readout rules

- ResNet-50 (18 head-free sites): `stem` (after conv1, BN, ReLU, max-pool), `b1`..`b16` (each bottleneck block's
  output, after the add and ReLU), `pool` (global average of `b16`, 2048-d: a readout of `b16`, not another block).
  Primary rule: the existing one (activations flattened, centred on the probe mean, row-normalised, cosine Gram).
  Check rule `chanmean`: spatial mean per channel at every site (equal to the primary at `pool` by construction).
- ViT (L + 1 head-free sites): the class token after each block, `b1`..`bL`, in the residual stream before the final
  norm, then `out` (class token after the final norm: a readout of `bL`). No site before block 1: the class token is
  the same vector for every image there. Primary rule: class token. Check rules: `meanpatch`, the mean over patch
  tokens only (register tokens excluded), averaged first and then centred and normalised like any site; `alltok`,
  every token of the sequence flattened (class, registers, patches).
- ConvNeXt (extras): `stem`, every block output, `pool` (spatial mean of the last block), `out` (after the head's
  LayerNorm, which is what its classifier reads).
- Endpoint of a network, used wherever one site per network is needed (figure 6): the head-free vector its own
  classifier reads, taken as the prespecified comparison endpoint for networks without one too: `pool` for ResNets,
  `out` for ViTs and ConvNeXts (DINO ViT-B's published linear probe also reads the mean patch token, and CLIP's
  contrastive loss reads `proj`, which comes after `out`). These are different
  kinds of readout across families, and captions say so.
- Head sites, stored and shown apart, never in a joint chain: `logits` where the checkpoint has its own classifier;
  `proj` for CLIP (its 512-d projected image embedding, which is not a set of class logits).
- Chains for the joint modes: one head-free chain per network (all sites above), fitted as such. The pretrained
  group in the viewer uses only these, so a classifier head cannot colour the early modes of some networks and not
  others.
- Prespecified sites for every stated number and claim: ResNet-50 `stem`, `b3`, `b7`, `b13`, `b16`, `pool` (the stem,
  the four stage ends, the readout); ViT-B `b1`, `b3`, `b6`, `b9`, `b12`, `out`. No "first site where curves cross".
- MAE's class token receives no direct loss in pretraining, though gradients reach it and its published linear probe
  reads it. `vitb-mae` is drawn under the class-token rule and under `meanpatch` (the latter with `meanpatch` on both
  sides of each pair). The viewer's MAE entry and every figure showing MAE say so (user's request).

## Probes and preprocessing

- `c10up`: the site's 2,000 CIFAR-10 probe images, same ids and order as `probes.npz` `c10_x`; uint8 → float in
  [0, 1] → bicubic upsample 32 → 224 (`align_corners=False`, no antialiasing) → clamp to [0, 1] → × 255, round to
  nearest → uint8. Its id array is checked against the viewer's `probe.npz` `idx` by hash.
- `inval`: 2,000 ImageNet-1k validation images: 40 synsets drawn with seed 0, all 50 validation images of each, from
  `benjamin-paine/imagenet-1k-256x256` (each original centre-cropped to a square and Lanczos-resized to 256), centre
  crop 224. The synsets and ordered image ids are saved and published with the entry. Numbers only.
- Both probes are stored once as uint8 pixel arrays with a SHA-256; every forward pass reads those stored bytes and
  then applies the network's own published mean and std. Ordered ids and labels are compared across networks before
  any pairwise calculation. The original-resolution validation set is gated and our token has no
  access (checked 2026-12-03), so the probe transform is ours, not any model's evaluation transform.
- `eval()` and inference mode; float32 forward passes without autocast, TF32 off; Grams in float64.

## Loader checks (before any batch extraction)

A manifest row per network records: family, backbone, training pipeline, training data, primary rule; weight
identifier and pinned revision or file hash; missing and unexpected keys at load (none, apart from documented unused
heads); tap modules and tensor shapes; mean and std; counts of class, register and patch tokens; site and head-site
names; and separate score fields (measured on the mirror with its transform; published own-classifier, linear-probe
or zero-shot figure with the benchmark row it comes from; none).

1. Taps, per architecture, on a fixed batch of 16 mirror images: ResNet `pool` equals the spatial mean of its last
   block; ViT `out` equals the final-norm class token of the library's own forward pass; ConvNeXt `out` equals the
   library's pre-logits; for classifiers, head(endpoint) equals the library model's logits. Batch independence (an
   image alone and in a batch). Early-site stability is measured in the embed unit on the full probe, not here: at
   each ViT site, the norm of the centred class token and the cosine gap between an image's 15th and 16th neighbours
   (a near-constant token gives valid but unstable neighbours; reported).
2. Feature parity with an independent implementation, same input and precision, tolerance 1e-4 relative unless
   stated with the result: `vitb-dino` against the authors' hub model; `vitb-dinov2` (and the S and L extras)
   against the authors' hub encoder at 224 px, with the authors' positional-grid interpolation (bicubic, no
   antialiasing, their 0.1 scale offset) used on the extraction path, since timm's default (antialiased) computes a
   different function; the interpolated grid is compared first, then the class token; `vitb-clip` `proj` against OpenAI's tower through `open_clip`
   `encode_image`; `vitb-mae` against `transformers` `ViTMAEModel` (`facebook/vit-mae-base`) with `mask_ratio=0`,
   monotonically increasing `noise` so that patches keep raster order, and LayerNorm epsilon 1e-6 as in the original
   (the released config says 1e-12): final-norm class token and ordered patch tokens are compared. "Relative" means
   the norm of the difference over the norm of the reference. No independent reference is used for `r50-vicreg` and DINOv3 beyond strict
   key matching and check 1; the manifest says "no feature reference" for them, which is separate from "no
   classifier benchmark".
3. Mirror accuracy, a diagnostic: for each own classifier, top-1 on the mirror's 50,000 validation images under the
   transform of one pinned benchmark row (torchvision V1: crop 224 of 256, 76.13; V2: resize 232, crop 224, 80.86;
   timm A1: 224 at crop fraction 0.95, 80.38; DeiT-B and AugReg-B: 224 at crop fraction 0.9, bicubic, 81.98 and
   79.15). For `r50-dino` and `r50-swav`, the authors' linear heads (1000 × 2048) on `pool`; for `vitb-dino`, the
   authors' head (1000 × 1536) on their exact feature construction from `eval_linear.py`. A gap above one point from
   the published figure triggers investigation, it is not a failure by itself: the run proceeds for that checkpoint
   if checks 1 and 2 (or, for library models, agreement of our logits with the library's own pipeline on the same
   decoded images) hold, and the gap is reported; an unexplained discrepancy means the checkpoint is flagged or
   left out. Scores shown anywhere are labelled "ImageNet-1k validation, 256 px mirror" when measured here and
   "published" otherwise.

## Controls with a known answer

1. The new chunked Gram routine reproduces `c10-s0`'s stored 32 px Grams to 1e-5 (the published-Gram control).
2. The new compare stage reproduces `compare/c10.npz` on the old networks: `nn` and `readout` exactly (they are
   counts), `cka` to 1e-5 (float32 products). Self-pairs give overlap 1 and CKA 1 to the same tolerance. The exact
   class-only expectation is checked against the mean of 200 within-class permutations on one pair.
3. Joint operators: `fit_op` residual below 1e-6, the site's existing threshold.
4. Supervised recipe pairs and the untrained network as references (not bounds).

## Figures (captions state what was observed; the sentences here are hypotheses)

1. Lines, ResNet-50 core. x = site, y = neighbour overlap with `r50-sup-tv1`; one line each for `tv2`, `a1`, DINO,
   SwAV, VICReg, untrained; global chance as a grey line; a second row with overlap minus each pair's own
   class-only expectation; facets = probe. "Label-free
   ResNet-50s agree with a supervised one about as well as another supervised recipe does early, and less late."
   A second small panel repeats it with `tv2` as the anchor.
2. Lines, same axes, anchored on `r50-dino`: SwAV, VICReg, the three supervised. "DINO is closer to the other
   label-free checkpoints than to the supervised ones at site X / is not."
3. Lines, ViT-B/16 core, anchored on `vitb-sup-deit`: AugReg, DINO, MAE (class token), MAE (`meanpatch` both sides),
   untrained, with the same second row; second panel anchored on `vitb-dino`. "MAE departs from the other
   ViTs at different depths than DINO does."
4. Lines, label readout by site, one line per core network, facets = family × probe, chance line per panel. "Class
   neighbourhoods at the last site are nearly as pure under DINO as under labels, and much less pure under MAE."
5. Nearest neighbours of four prespecified CIFAR probe images (ids fixed before the run: the first probe image of
   classes 0, 3, 5 and 8) at the last head-free site of supervised, DINO and MAE ViT-B, marking neighbours shared
   with the supervised network. "What 'same class, different images' looks like."
6. Matrix: neighbour overlap at each network's endpoint for all pairs on `inval`, as an atlas, with four checkpoints
   named in advance (`r50-sup-tv1`, `r50-dino`, `vitb-sup-deit`, `vitb-dino`) pulled out as a 4 × 4 table. The
   caption reports its six pairwise values as a comparison of those four endpoints (for example, whether the two
   DINO checkpoints overlap more than the two ResNet-50s do), states that `pool` and `out` are different readouts,
   and does not attribute differences to architecture or to training: there is one checkpoint per cell. The
   other-data ViTs appear here and in one separate panel like 3.
7. Embedding panels from the viewer (`c10up`, head-free chains, fixed reference axes, exact named sites): supervised,
   DINO and MAE at an early and a late site, class colours. Illustration only.
8. Probe sensitivity: at each prespecified site, overlap on `inval` against overlap on `c10up` for every unordered
   pair of trained core checkpoints within a family (15 ResNet-50 pairs, 6 ViT-B pairs), all points shown, with the
   rank correlation given as a description. Read as sensitivity to these two image sets, not as the effect of
   upsampling.
9. Rule sensitivity: overlap curves under `chanmean` (ResNet-50, both sides, at the stem and stage ends before
   pooling) and under `meanpatch` (ViT-B, both sides, at `b1`, `b6`, `b12`) beside the primary curves.
10. Supporting: CKA versions of 1 and 3 with their permutation references.

Site and viewer: a viewer group "Pretrained at 224 px" for the core and other-data networks (final weights only, no
step slider, no PCA/UMAP baselines, as for X1 and the autoencoders). Each network shows its score labelled
"ImageNet-1k validation, 256 px mirror" (measured here) or "published", with its kind (own classifier / linear head /
none), never as accuracy on the displayed images. Pointers to this entry: on the autoencoder entry, "published 224 px networks trained to reconstruct
(MAE) are compared in <entry>; this entry remains the matched-recipe comparison"; on X1's ImageNet-32 rows, "stronger
published ImageNet networks are in <entry>; X1 compares training sets at a fixed small architecture". The site's operator provenance, number
checks and probe-order checks apply to the new group unchanged. README Status line.

## Storage (layout fixed with LayerSpace)

Per (network, probe) on `crw-depth-xp-results`: `embed/<net>/<probe>/gram.npy` ((L, 2000, 2000) float32, primary
rule, head-free sites in order, named by `sites`), `gram_chanmean.npy` or `gram_meanpatch.npy` and `gram_alltok.npy`
(same site order), `gram_head.npy` for head sites (named by `head_sites`, with `head_norms`), `knn*.npy` (computed from the float64 Grams before the float32 save), `meta.npz` (`norms`, `labels`,
`ids`, `sites`, hashes of the probe and of the tap/transform version), `op_knn15_free.npz` for core and other-data
networks. `pre_manifest.json` at the volume root holds the loader-check rows. About 16 MB per site per rule: roughly
30 GB of Grams for the whole roster. Only operators and neighbour lists are fetched to the VPS.

## Decisions made on the user's behalf

| Decision | Alternative |
|---|---|
| DINO v1 is the core (same training images as the supervised networks); DINOv2, DINOv3, CLIP are a separate comparison | DINOv2/v3 as the headline: stronger models, but data and objective both change |
| MAE stands in for "autoencoder", as a different and stronger network, not a replacement of the matched 32 px one | Retrain our ResNet-20 autoencoder with a spatial bottleneck |
| SwAV and VICReg included so DINO can be compared with other label-free checkpoints | DINO only |
| ResNet sites keep the flattened rule; ViT sites use the class token; rule sensitivity is figure 9 | One rule for both |
| No seed pair; recipe pairs as references | Convert Hooker et al.'s TensorFlow ResNet-50 seed checkpoints (follow-up), or train pairs |
| `inval` is 40 classes × 50 | 100 × 20: fewer per class weakens the 15-neighbour readout |
| DINOv2 and DINOv3 run at 224 px | Native 518 / 256 px, which changes resolution relative to the rest |
| knn15 kernel only, one head-free chain per network; extras get Grams and neighbour lists but no operator | Both kernels and chains as in X1 |
| Loader accuracy on the 256 px mirror, as a diagnostic with a one-point investigation trigger | Exact reproduction on the gated originals (needs the user to accept ImageNet's terms on Hugging Face) |

## Work and cost

- Code: `xp/pretrained.py` (network table, loaders, taps, readout rules, chunked Gram that holds one site at a time
  and never all sites on the GPU), a new `embed_pre` unit and an image with torchvision and timm in
  `xp/modal_xp.py`, a ragged-site `stage_compare_pre.py` (named site lists per network; pairs compared on shared
  site names; one declared endpoint per network for the atlas; single-network readouts with their own chance
  values), the `c10up`-to-viewer probe binding, `site/xsite/validate.py`'s hard-coded probe check, site export,
  generator, fragment, number checks. The existing 12-site stage stays as is.
- Order: (1) data unit; loader checks 1 and 2 for all networks (16 images each); (2) pilot: mirror accuracy for one
  ResNet-50 and one ViT-B, and embed units for `r50-sup-tv1` and `vitb-sup-deit` on both probes plus `vit_large` on
  one, recording wall-clock, peak memory and bytes written; (3) from those, project everything that remains (the
  other mirror-accuracy passes, about 650,000 image evaluations in all; extraction; solves; storage; retries) and
  release it only if the total stays under the cap; (4) compare; (5) site.
- Units: 23 networks × 2 probes = 46 embed units; ResNet-101 (35 sites) and ViT-L (25) are the long ones.
- Projected spend about $8, hard cap $20; wall-clock about an hour of compute once the code is ready. Nothing
  existing on the volume is overwritten.

## Revisions after review (GPT-6.2 Astra, 2026-12-03)

1. **Claim.** Restated as a comparison of published training pipelines; the 32 px entries are complemented, not
   superseded; other-data ViTs moved out of the core figures.
2. **Seed pairs.** "None published" was wrong (Hooker et al.). Not included, said so, listed as a follow-up; "floor",
   "bracket" and the range band removed.
3. **Accuracy gate.** Probe pixels are fingerprinted and shared; loader accuracy uses each checkpoint's own transform
   on the mirror and is called accuracy under our transform; the originals are gated for us.
4. **Loaders.** Per-network manifest; SwAV's random `fc`; authors' linear heads and feature construction for DINO and
   SwAV; MAE is the bare encoder on unmasked images; CLIP QuickGELU variant and `proj` apart from `out`; DINOv3 token
   pooling and registers; DINOv2 at 224 gives 256 patches; separate score fields.
5. **Rule sensitivity.** The final-site check was vacuous for ResNets (`chanmean(b16) = pool`); now curves at the stem
   and stage ends, both sides under the same rule; the identity is kept as a tap test.
6. **Class versus image agreement.** Within-class permutation reference drawn with every overlap curve; per-probe
   chance lines; published synsets and ids; probe sensitivity as rank agreement at fixed sites; a neighbours figure.
7. **Comparisons.** DINO-anchored curves, second anchors, prespecified sites, crossed 4 × 4 subset; viewer uses
   head-free chains and is illustration only.
8. **Implementation.** A new embed path and ragged compare stage rather than a parameter change; legacy replays as
   gates; probe binding by id hash; residual threshold 1e-6; pilot timing before the full run; storage estimate.

Second round (same reviewer): the class-only reference is per pair and exact; loader checks are per architecture
with independent feature references for DINO, DINOv2, CLIP and MAE; mirror accuracy is a diagnostic tied to one
benchmark row, with a stated proceed/flag rule; the 4 × 4 table names its checkpoints and makes no attribution; the
pilot precedes the bulk of the validation spend; ConvNeXt endpoint, pixel recipe, tolerances and the two pointers
are spelled out.

Third round (same reviewer): no material objection to the design. Preflight corrections folded in: DINOv2's
positional interpolation follows the authors', the MAE reference keeps raster order and the original epsilon, early
instability is measured on the full probe as a cosine gap, and the endpoint wording is corrected.

## Deviations found in implementation

- 2026-12-03: the MAE feature reference named in loader check 2 (`facebook/vit-mae-base` in `transformers`) holds
  the authors' *visualize* checkpoint (`mae_visualize_vit_base.pth`), a different training run from timm's
  `vit_base_patch16_224.mae`, which is tensor-for-tensor the authors' `mae_pretrain_vit_base.pth` (the published
  linear-probe weights). Compared as written, the two differ by 2.2 (relative), which is a weights difference, not
  a loader fault. The reference is now `transformers`' `ViTMAEModel` code (configured from `facebook/vit-mae-base`,
  `mask_ratio=0`, increasing `noise`, LayerNorm epsilon 1e-6) carrying the authors' pretrain file downloaded from
  fbaipublicfiles and converted to its key names; class token, ordered patch tokens and every block are compared.
- 2026-12-03: the app is a new file `xp/modal_pre.py` (Modal app `crw-depth-pre`) rather than a unit added to
  `xp/modal_xp.py`, so the existing `crw-depth-xp` app is never redeployed. Same volume.
- 2026-12-03: `stage_compare_pre.py` stores, per readout rule, every site of every network in one flat list and
  all site-by-site quantities (S × S), a superset of "pairs compared on shared site names"; same-name curves are
  slices (`same_site()` in the module). The endpoint atlas, exact class-only expectation, permutation references and
  per-site readouts are stored alongside.
- 2026-12-03: names of the extras (not fixed by the spec): `r18-sup-tv1`, `r101-sup-tv1`, `cnxt-t-sup`, `cnxt-b-sup`,
  `vits-sup-deit`, `vits-dino`, `vits-dinov2`, `vitl-dinov2`. ConvNeXt gets the `chanmean` check rule like the
  ResNets. The untrained networks use the ImageNet mean and std. Their published scores come from torchvision's
  weight metadata (ResNet-18/101) and timm's `results-imagenet.csv` at commit 4e5207c (ConvNeXt-T/B at crop 0.875,
  DeiT-S at 0.9); `vits-dino`, the DINOv2 S/L extras and the other-data networks have no score loaded or pinned.
- 2026-12-03: `inval` ids are row indices of the mirror's validation split, which is in the official order (row i
  is `ILSVRC2012_val_{i+1:08d}`; rows 0 and 1 carry labels 65 and 970, as the official ground truth does).
- 2026-12-03: CKA in the new compare stage is computed with float64 products. With `stage_compare`'s float32
  products, the pilot's self-CKA at late ViT-L sites came out as 0.9987 (error 1.3e-3; the old 32 px networks only
  reached 6.7e-6). The legacy replay runs both ways: float32 reproduces `compare/c10.npz` exactly, float64 is
  reported against it.
- 2026-12-03, mirror accuracy (check 3), pilot: `r50-sup-tv1` 73.52 (published 76.13) and `vitb-sup-deit` 79.30
  (published 81.98), both about 2.6 points low, so both trigger investigation. The mirror's JPEGs carry libjpeg's
  quality-75 luminance table (8, 6, 5, 8, 12, 20, 26, 31, ...; 50 images sampled, ~12.6 kB each), so every image
  was re-encoded at quality 75 after the Lanczos resize. The gap is the same for two unrelated architectures under
  two different benchmark transforms, and check 1 (our logits equal the library's on the same decoded images) holds
  for both, so the gap is attributed to the mirror's re-encoding, not to the loaders. Both checkpoints proceed with
  the gap reported. That attribution is inferred, not proven: the originals are gated for us.
