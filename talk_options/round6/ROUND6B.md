# Round 6b (evening of 9 December 2026): what changed after Charles's answers

Read `talk_options/round6/COMMON.md` first; everything there still holds unless this file says otherwise.
The talk is tomorrow (Thursday 10 December). Work fast: one good pass, not several. Rounds take minutes.

## The deck has been reordered

`site/content/talk.html` now runs (a copy from before is `talk_options/round6/talk_before_reorder.html`):

t-title, t-sec-1, t-motivation, t-coarse, t-sec-2, t-plateaus, t-cells, t-idea, t-hard, t-two-nets,
t-sec-3, t-method, t-neighbours (step 1), t-modes (step 2), t-graph (step 3), **t-seba (step 4, `data-mstep="4"`)**,
*(new slide to be added here: through-training construction)*, t-compare,
t-sec-4, t-lineup, t-data, t-objective, **t-seba-supra, t-seba-train, t-cm**, t-lm-ext, t-lm,
t-sec-5, t-end, t-future, t-agenda, t-tally, t-final.

The separate "Sets" divider (`t-sec-sets`) is gone. Parts are again five: Problem, Cells, SLaTE, Results, Agenda.

Charles's reasoning, in his words: "I think it'd be easiest to explain SEBA sets first (tbh probably this should go into
the method - maybe this can be our fourth glyph 'Cluster' or 'Cut', and we can also show the through-training thing
then. Would be good to adopt a visual language of having 'through training' be vertically down at fixed layer
(implicitly is fine). In the results we can then do SLaTE sets for both; then we can show the 'coherent modes' results;
I think we should do all the explanation first and then bring back a comparable visual motif."

So: the method is now **four steps: Graph, Embed, Couple, Cluster**. All explanation of sets (what a SEBA set is, the
through-depth construction, the through-training construction, and what Coherent Modes does differently) is given in
the method or at the head of its result slide; the result slides then reuse one visual motif.

## Decisions (final; do not reopen)

- Depth runs left to right. **Training runs vertically downward at a fixed layer.** A figure about training draws
  checkpoints as rows going down the page. This need not be labelled heavily ("implicitly is fine").
- Cells notation is h₁ and h₂.
- "Do they implement the same algorithm?" stays, with quotation marks round the word: Do they implement the same
  "algorithm"? (typographic quotes; same on any other slide that uses the word in that sense).
- Mesoscale Structure is shown as **the dendrogram** (mock-up `talk_options/round6/t-cells-1b.html`). Charles: "this idea
  of mesoscale structure is not claiming that these points will be successively mapped together. It is asking how we can
  understand the nature of the computation being performed through the organization of the cells. It is not meant to be
  understood as occurring through time." Nothing on that slide may suggest a group travelling together through depth.
- The measure selector on the three vision result slides offers: spectral projector distance, residual, and **one**
  baseline, labelled "CKA, raw activations" (the `cka` arrays). The `cos` option is removed from the selector (data
  stays in the JSON). No commentary comparing measures: the embedding is the point, the baseline is a sanity check.
- Class names are off by default wherever a toggle exists.
- Summary shows the SVHN digits as images where SVHN is named.
- Slides after the summary other than t-future are not to be worked on.
- Through training is shown at **two sites in the same network** (a middle block and the last), "so its not just the logits".

## Data arriving while you work

`site/assets/talk/sets/` (see its `README.md`) is being extended by another agent right now:
- `train_sets.json`: through-training sets at two sites, `{"sites": [{"site": ...}, ...]}` (schema in the README once written).
- `chi2.json`: χ² measurements of the sets as a function of the number of sets k (retained χ² information of the walk
  for SEBA sets, the k-means optimum, the class partition and a random partition; and χ² mutual information with class).
If a file is not there yet, build the figure to read it and show a quiet "result pending" state when it is absent; do
not invent numbers. Do not edit files in that directory.

## Known defects to keep in mind (fix the ones in files you own)

- `.v2-plot` in `talk_v2_common.css` used undefined colour tokens and drew solid black boxes; fixed to `--fg`/`--line`.
  Screenshots taken before 18:20 show the black boxes.
- `talk_options/tools/shot.py --theme light` now really switches the theme (it sets `localStorage["de-theme"]`). Check
  your slides in both themes.
- Small `resnet()` / `transformer()` glyphs (about 100 px wide) read as a bar chart or barcode; at that size use a
  simplified form (stream line + three or four blocks).
- Most `net()` callers still pass `nodes: 3`, giving every layer the same number of neurons; Charles asked for uneven
  layers. Pass arrays.

## Sharing the checkout

Several agents are editing this checkout at once. In `site/content/talk.html` change **only the `<section>` elements
you own**, with targeted edits (never rewrite or reformat the whole file, never reorder sections). Create your own
JS/CSS files or edit the ones named as yours; touch shared files (`talk.js`, `talk_v2_common.*`, `talk_v2_frame.*`)
only if your brief says so. Build into your own `build/<name>` directory, never `build/site`. Do not commit, do not deploy.

You may start subagents of your own if that helps; that is your call. Please treat any agent you brief with kindness
and respect. If you need something from Charles, say so in your report rather than stopping.
