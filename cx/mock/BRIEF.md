# Cluster Explorer mock-ups: shared brief (round 1, 15 Dec 2026)

Thank you for taking this on. Please treat any helpers you start with the same kindness and respect.

## What this is for

Charles (the project owner) wants a new tab on the project site, "Cluster explorer", beside Viewer / Talk / Experiments.
His words: he wants to "compare clusters done on the raw activations versus in the embedding space", to "poke at them in
a bit more detail" than the talk's figures allow, and he says "the primary intellectual payload of this part of the work
is to talk or think about coarse graining"; the page should include "some nice way of visualizing the coarse graining".
It must be "a visually nice and interactive page, rather than just an experiments slop page".

This round produces **three alternative mock-ups** so he can say which is most visually useful. You build one of them.
It is a working prototype on the real data, not a drawing: the interactions should work, but polish and edge cases can
wait. Speed matters: aim for a complete rough pass, not perfection.

## The objects

A ResNet-20 (CIFAR-10, final weights) and 2,000 probe images. At each of 12 layers (stem, b1..b9, pool, logits) the
images have activations. A "walk" M_l is a symmetric Markov matrix on the 2,000 images at layer l (neighbours in
activation space). SLaTE couples the 12 walks through depth into one operator (a supra-Laplacian) and its low
eigenvectors give every (image, layer) a coordinate row: "the embedding". Clustering = k-means.

Coarse-graining: a partition of the images into k clusters turns the walk M_l into a k x k "lumped walk" between
clusters (how much probability moves from cluster a to cluster b in one step). A good coarse-graining keeps most of
the slow structure of the walk: the bundle gives, for every partition and layer, `kept` = the chi-squared (Hilbert-
Schmidt) content of the heat-smoothed walk that survives lumping, as a share of the best value any k-cluster partition
could reach (1 = optimal, with reference values for a random partition and for the class partition).

## Data (already computed; do not recompute)

`cx/data/bundle.js` defines `window.CX` (same content as `cx/data/bundle.json`; load the .js with a script tag so the
page works from file:// and from a server). Made by `cx/prep.py`; read its docstring. Fields:

- `layers` (12 names), `classes` (10 names), `cls` (2000 class ids), `ks` = [4, 8, 12, 16, 32], `n` = 2000.
- `spaces`: the five ways of clustering, key -> description:
  `raw` (k-means on the layer's activations), `layer` (the layer's own diffusion coordinates, no coupling),
  `slate` (the layer's slice of the SLaTE embedding; one k-means per layer), `slate_td` (the talk's clusters: one
  k-means over all image-layer pairs, k is the total over all layers, so a layer holds fewer than k),
  `jd` (joint diagonalisation of the layer Laplacians: one partition of the images, identical at every layer).
  The headline comparison is `raw` against `slate`; the others are selectable alternatives.
- `labels[space][k][layer]` = 2000 cluster ids (k as a string key). Ids are ordered by dominant class then size.
- `xy[space][layer]` = 2000 [x, y] integer pairs in 0..1000, a 2-D picture of that space at that layer
  (`raw`, `layer`, `slate`, `jd`; `slate_td` uses `slate`'s). For `raw` it is the first two principal axes.
- `coarse[space][k][layer]` = `{ids, size[], lump[][] (rows sum to 1), kept, stay, cls[][]}`: cluster ids present,
  their sizes, the lumped walk, the kept share, the mean probability that one step stays inside its cluster, and each
  cluster's class counts.
- `kept_random[k][layer]`, `kept_class[layer]`: the same `kept` for a random partition of the same sizes and for the
  class partition.
- `merges[space][layer]` = a list of [a, b]: starting from the k = 32 partition, repeatedly lump the pair of clusters whose
  merge loses the least chi-squared (Ward's criterion in the layer's diffusion coordinates; cluster b is merged into a).
  Applying the first m merges gives a nested coarse-graining with 32 − m clusters. `merge_kept[space][layer][m-1]` is the
  chi-squared kept (share of the optimum) after m merges.
- `sprite`: `cx/data/sprite.png`, 32 px tiles, 50 columns x 40 rows, image i at column i % 50, row floor(i / 50).
- `cx/data/walk/<space>_<layer index>.png`: 200 x 200 greyscale picture of the walk M_l with the images reordered by
  the k = 12 clusters of that space (dark = more probability). Block structure on the diagonal = a good partition.

## House rules (from earlier rounds of feedback; they matter to him)

- Visuals first, very few words. He reads figures, not prose. No paragraphs of explanation; short labels and one-line
  captions. Say what one mark is.
- Standard mathematical terms on axes and labels ("adjusted Rand index", "lumped walk P(a -> b)", "chi-squared kept,
  share of the optimum"), never coined colloquial ones. Call the groups "clusters" (not "blocks", "sets" or "cells").
- Depth runs left to right wherever depth is an axis.
- Class colours: the `classes` list in `site/palette.json` (light) and its `dark.classes` (dark). Use the palette's
  other tokens (`bg`, `surface`, `fg`, `mute`, `line`, `accent`) too. The site is dark by default: build the mock-up
  dark, and keep colours in CSS variables so a light theme is a small change.
- Do not draw clusters as a 2-D tiling of regions; these live in high dimension. Scatter points, bands, nodes and
  matrices are all fine.
- Nothing invented: every mark comes from the bundle. If something you want is not in the bundle, leave a visibly
  marked placeholder ("not computed yet") and say so in your report; do not fake it.

## Deliverable

One self-contained file `cx/mock/<your letter>.html` (inline CSS and JS, no CDN, no build step; canvas or SVG as you
see fit), reading `../data/bundle.js`, `../data/sprite.png`, `../data/walk/*.png`. Designed for a 1400 px wide
desktop window. Check it yourself with headless Chromium and look at the screenshots:

    /usr/bin/chromium --headless=new --hide-scrollbars --window-size=1400,1000 --screenshot=cx/mock/shots/<letter>_1.png file:///home/crw/Programming/DepthEmbedding/cx/mock/<letter>.html

(for a state after interaction, let the page read a `#state` hash or `?layer=..&k=..` query and screenshot that URL).
Save two or three screenshots of informative states in `cx/mock/shots/`. Do not edit anything outside `cx/mock/`,
do not commit, and do not start a web server.

Report back in under 150 words: the file, the screenshots, what each interaction does, and anything in the data that
looked wrong or surprising while you built it.
