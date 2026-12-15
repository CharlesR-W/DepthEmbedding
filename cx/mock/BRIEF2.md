# Cluster explorer, mock-up D: one readable view

Thank you for taking this on. Please build `cx/mock/d.html`, a single self-contained interactive page (inline CSS and
JS, no libraries, no build step), and screenshots of it. Earlier mock-ups (`a.html`, `b.html`, `c.html` here) looked
good but the reader could not tell what anything meant. This one must be readable by someone who has seen the talk and
nothing else. Reuse the visual style of `c.html` (colour tokens, light and dark themes, type) but not its content.

## What the reader said about the earlier mock-ups (the requirements)

- "I can't read any of them; I don't know what those matrices mean." So: **no matrices anywhere**, and every panel
  carries one plain sentence saying what a mark is.
- "SLaTE vs raw activations can be a switch, no need to show both."
- "Having the images on the side is good."
- Confused by several kinds of "SLaTE" clusters. There is now **one**: the talk's clusters. Call them "SLaTE clusters".
  The others are "raw-activation clusters". Never write blocks, sets, cells, slate_td, per-layer, through-depth labels.
- Clusters must be shown **on the SLaTE embedding scatter**, the picture that runs through the whole talk.
- Unsupervised first. Class is a secondary diagnostic (a thin bar, and an optional colour toggle).

## Data (already built; do not recompute)

`cx/data/x.js` sets `window.CX2`; `cx/data/cg.js` sets `window.CG`. Load both with `<script src="../data/x.js">`.
A readable copy without the big arrays is `cx/data/x.json`. The generator is `cx/prep2.py` (read its docstring).

`CX2`:
- `sites` (12 layer names, depth order: stem, b1..b9, pool, logits), `classes` (10 names), `n` = 2000, `L` = 12.
- `cls`: string of 2000 digits, the class of each image.
- `xy`: base64 of uint8, shape [12 layers][2000 images][2]. Value v is coordinate v/127.5 − 1. These are the talk's
  scatter coordinates (first two SLaTE coordinates). Scale each layer by its 99th percentile of |coordinate| × 1.08 and
  interpolate between layers when the layer changes, exactly as `makeScatter` in `site/js/talk_v2_sets.js` does.
- `slate`: base64 uint8 [12][2000], the talk's cluster id (0..11) of each (image, layer) pair. `names[id]` is the
  talk's label for it (e.g. "early: cat + dog").
- `levels`: 11 entries, `m` = 12 down to 2 (number of clusters over the whole depth after merging). Each has
  `map` (talk id → group id; a group id is the smallest talk id in the group, so colours stay put), `kept` (χ²
  information the m clusters keep on the whole (image, layer) walk, as a share of the most any m clusters can keep),
  `loss` (χ² information lost by the merge that produced this level), `raw` (base64 uint8 [12][2000]: the
  raw-activation cluster of each image at each layer, already relabelled into the same group ids so a colour means
  "the matching cluster"), and `score`: `chi2.slate[l]`, `chi2.raw[l]` (share kept at layer l, 0..1),
  `bits.slate[l]`, `bits.raw[l]` (Shannon information kept, bits), `n.slate[l]`, `n.raw[l]` (clusters at that layer).
- `merges`: 10 entries `{a, b, loss, m}` in order: group b joins group a, leaving m clusters. `leaf`: the order of the
  12 talk ids along a dendrogram with no crossings.
- `ixy[l]`: all the Shannon information there is at layer l, I(X;Y) in bits. `talk.kept` = 0.773.

`CG` (a separate experiment, 32 clusters, layers b1..b9): `methods.<name>[layer].kept.mean` is the share of top-1
predictions that survive when every image's activation at that layer is replaced by the mean of its cluster. Names:
`td_pairs` = "SLaTE clusters", `persite` = "random-walk clusters of that layer alone", `sph` = "raw-activation
k-means", `rand` = "random groups". Ignore `td_full_src`.

Images: `../../site/assets/talk/sets/sprite.png`, 32 px tiles, 50 columns; image i is at column i % 50, row
floor(i / 50). Cluster colours, light then dark theme, index = group id:
`#3451b2 #0f8b8d #8e44ad #c2185b #2e7d32 #6d4c41 #1e88e5 #13a37a #b05cc8 #e0567a #8a9a12 #546e7a` /
`#8da2f5 #3cc6c8 #c08ae0 #f06a9a #66bb6a #c09a88 #64b5f6 #4fd1a5 #d59be6 #ff8fab #c0ca33 #90a4ae`.

## Layout (about 1500 px wide; depth always runs left to right)

**Top line.** Title "Cluster explorer". One sentence: "Each dot is one probe image at one layer. A cluster is a group
of dots that the random walk rarely leaves."

**Controls, one sticky row.**
1. Switch: "Clusters from: SLaTE embedding | raw activations".
2. Layer: 12 stops with the layer names, a play button (about 0.8 s per layer, loops).
3. "Detail" slider: 2 to 12 clusters (picks the level).
4. Small, at the right, visually secondary: "Colour: cluster | class" and "Information: χ² | Shannon".

**Row 1, three panels.**
- *Left, the embedding* (square, about 440 px). The 2,000 dots at the current layer in the talk's coordinates, open
  rings as in the talk, coloured by their cluster under the current switch setting. In raw mode the dots do not move;
  only the colours change, so the reader sees whether raw-activation clusters are compact in the SLaTE embedding.
  Hover a dot: its image (64 px) and its cluster highlighted everywhere. Caption: "The SLaTE embedding at layer
  <name>: the same picture as in the talk. Colour = the cluster each image is in."
- *Middle, through depth* (the widest). The network drawn as a row of 12 small site markers on top, the current one
  lit. Under it one column per layer: a stack of that layer's clusters, height = number of images, in the cluster
  colour. Between neighbouring columns, ribbons: the images that are in one cluster at this layer and in another (or
  the same) at the next, width = number of images, coloured by the cluster they come from, about 35% opacity. A
  vertical cursor at the current layer; clicking a column moves to that layer. Under the columns a strip of 11 small
  bars: "images that change cluster between these two layers" in percent. Caption: "One column per layer, split into
  its clusters. A ribbon is the images going from a cluster at one layer to a cluster at the next. Straight ribbons:
  the group stays together. Fanning ribbons: it is split up or regrouped."
  Keep the vertical order of clusters fixed across layers (order of `leaf`) so straight ribbons really are straight.
- *Right, the clusters at this layer*. One row per cluster present at the current layer, largest first: colour chip,
  name, number of images, 8 images (the members nearest the cluster's mean position in the scatter at this layer), and
  a thin 10-segment bar of class shares (title attribute with the class names; this is the secondary class
  diagnostic). Name: `names[id]` when the group is a single talk cluster in SLaTE mode; otherwise its two largest
  classes, e.g. "cat + dog". Clicking a row, a column segment, or a dot pins that cluster: everything else dims, the
  row expands to 24 images. Click again to release.

**Row 2, three small panels, each with a one-line caption.**
- *How much detail?* A dendrogram of the 12 SLaTE clusters lying on its side: leaves at the left in `leaf` order (chip
  + name), merges further right, horizontal position of a merge = χ² information lost by it (`loss`, on a square-root
  or log axis so the early merges are visible). A draggable vertical cut line tied to the Detail slider; the number of
  branches it crosses is the number of clusters. Beside it a small chart: x = number of clusters 2..12, y = `kept`,
  the current level ringed. Caption: "Clusters that are merged first cost the least information. Slide the cut to
  choose how coarse the description is."
- *Information kept at each layer.* x = the 12 layers, y = share kept, two lines: SLaTE clusters (accent) and
  raw-activation clusters (grey), cursor at the current layer, both for the current Detail level. With "Shannon"
  selected the y axis is bits (`bits`), plus a dashed line `ixy` labelled "all of it". Formula under the chart, small:
  χ²: "χ²(C;Y) ÷ the most any partition with as many clusters keeps"; Shannon: "I(C;Y) = I(X;Y) − mean
  KL(walk from image ‖ mean walk from its cluster)". Caption: "X = an image, Y = one random-walk step from it at this
  layer, C = the cluster of X. How much of what X says about Y does C still say?" Add the note "raw-activation
  clusters are given as many clusters as SLaTE has at that layer".
- *Does the network care?* From `CG`: x = layers b1..b9, y = share of predictions kept (0..1), four lines named as
  above, direct labels at the right end. Caption: "Replace each image's activation by its cluster's mean and run the
  rest of the network. Separate experiment, 32 clusters." Next to it a dashed-border card titled "Planned, not run:
  patch the update, not the activation" with a two-line sketch: "keep h, replace the block's update F(h) by its
  cluster mean".

## Conventions

- Words on screen are few and plain. No jargon beyond what is above. Numbers to 2 significant figures.
- The network glyph is small nodes or squares on a line, never pills.
- State in the URL hash (`#layer=3&m=12&src=slate&colour=cluster&info=chi2&pin=`) so states can be screenshotted.
- Both themes (follow `prefers-color-scheme`, plus a toggle if `c.html` has one).
- Do not start a web server. Check the page with `/usr/bin/chromium --headless=new --screenshot=... --window-size=1500,1400
  --virtual-time-budget=4000 file:///...` and look at the result yourself; fix overlaps and clipped text.
- Do not edit anything outside `cx/mock/d.html` and `cx/mock/shots/`. Do not commit.

## Deliver

`cx/mock/d.html` and `cx/mock/shots/d_1.png` (default: SLaTE, layer b3, 12 clusters), `d_2.png` (raw, same layer),
`d_3.png` (SLaTE, layer b6, Detail 6, one cluster pinned), `d_4.png` (Shannon selected). Report in under 150 words:
what you built, anything in the data that looked wrong, anything you could not do, and whether the console was clean.
