# Round 7: shared brief for every agent

Charles (he/him) gives this talk tomorrow morning (Thursday 10 December 2026, Iliad Rosetta seminar). He has gone
to bed. He dictated a long feedback round; it is saved verbatim in `talk_options/round7/FEEDBACK.md` (dictated:
infer obvious mistranscriptions). Several agents are working on the deck at once, each on its own slides. Your own
brief names your slides and files. Thank you for the help; please be kind to any agent you brief, and pass that on.
You may spawn your own subagents if you judge it useful (your call, at any depth).

Charles cannot be asked. Decide by the defaults in your brief and your own judgement, and list every decision you
made in your report.

## Read first

- `talk_options/round7/FEEDBACK.md`: read the whole thing once (it is ~3,900 words), then work from the passages
  about your slides. His words outrank my paraphrase in your brief wherever they differ.
- Style memories (short, authoritative), in `/home/crw/.claude/projects/-home-crw-Programming-DepthEmbedding/memory/`:
  `talk-slide-style.md`, `talk-figure-language.md`, `talk-slide-argument-flow.md`, `talk-claims-scope.md`,
  `mesoscale-intuition.md`, `talk-cluster-step-kmeans.md`.
- The deck: `site/content/talk.html` (one `<section class="tslide" id="t-…">` per slide; figures are
  `<figure data-tfig="name">` drawn by a function registered under that name in a `site/js/talk_*.js` module).
  Shared glyphs (`net`, `resnet`, `transformer`, `cycle`) are in `site/js/talk_v2_common.js`.

## Rules for this round

1. **Files.** Edit only the files your brief gives you. In `site/content/talk.html`, use the Edit tool only (never
   rewrite the file) and touch only your own `<section>`s: other agents are editing the same file right now.
   Do not edit `site/js/talk.js`, `site/css/talk.css`, `site/js/talk_v2_common.js`, `site/css/talk_v2_common.css`,
   `site/index.html` unless your brief says they are yours. If you need a change in a file that is not yours, do
   not make it: describe it in your report and I will apply it.
2. **No floater text.** This is the main theme of the feedback. Remove every label that is not needed to read the
   figure. Labels, not sentences. Where a label stays, attach it to the thing it names.
3. **Visual contract.** A network is drawn as its glyph directly above (or below) the plot it produces, never far
   to the side. Depth runs left to right; training runs downward. Colour = class, in the deck's standard class
   palette (CSS `--c-class-0…9`), unless your figure says otherwise in a visible way. Accent orange means "the
   thing being pointed at" (the active layer, the highlighted network); do not use it where it collides with
   orange data points.
4. **One play button.** Every animated slide exposes exactly one `<button class="pf-play">` whose text you keep at
   "Play" / "Pause". Do not position it: `talk.js` (another agent) moves it to a fixed slot at the bottom left of
   the slide and binds Space to it. If your slide has two animations, the one button drives both. Scrub sliders
   stay with their figure. Animations that currently start by themselves may keep doing so, but must still have
   the button.
5. **Size.** The deck is designed for presenting mode at 1920×1080 (another agent is making it scale itself to
   any screen). At that size nothing a viewer must read should be under about 16 px, and pictures a viewer must
   look at (typical images, thumbnails) must be large enough to recognise.
6. **Claims.** Do not add a number or a finding that is not already in the deck or computed from data in the repo.
   Step 4 is k-means on the embedding; the results are "clusters" (not "sets", not "blocks"). Do not use the
   words "born" or "dies"; a cluster simply occupies a range of layers (or of training steps). A cluster is a set
   of points, one point = one input at one layer, so it is a bundle of trajectory *segments*, not whole
   trajectories.
7. **Both themes.** Check dark and light.

## Build and look

Build into your own directory (takes about a second; do not use `build/site`, that is mine):

    uv run --with numpy --with scipy --with pillow python site/build_site.py --viewer-from build/vsrc --out build/r7-<you>

Screenshot one slide in presenting mode, both themes, 1920×1080 (prints console errors; they must be `[]`):

    uv run --with playwright python talk_options/tools/one.py http://depthembedding-515c54.localhost:8771/build/r7-<you>/ <slide-id> talk_options/round7/shots/<you>/<slide-id> [css-selector-to-click-first]

Look at your screenshots (Read tool) and iterate until the slide is good; `node --check` every JS file you edit.
A page server is already running at that address: never start one. Do not commit, push or deploy. Other agents'
half-finished edits may break the build for a moment; if an error is in a file that is not yours, wait a minute
and rebuild.

## Report (short)

What changed on each slide; decisions you took; anything you could not do or are unsure about; changes you need
in files that are not yours; where the final screenshots are.
