# Round 8: shared brief for every agent

Charles (he/him) gives this talk **today** (Thursday 10 December 2026, Iliad Rosetta seminar). He dictated one last
feedback round this morning; it is saved verbatim in `talk_options/round8/FEEDBACK.md` with `[slide-id]` markers.
Several agents are working on the deck at once, each on its own slides. Your own brief names your slides and files.
Thank you for the help. Please be kind to any agent you brief, and pass that on. You may spawn your own subagents if
you judge it useful (your call, at any depth; say so in their brief too), but most of these jobs are one agent's work.

**This is a clean-up pass. Be conservative.** He said: "probably the last pass … mostly try to clean things up. Don't
let me get too ambitious." Do what he asked on your slides and fix what you see is broken; do not redesign what he
called good. Speed matters: aim to be done in about 15 minutes. A clean, simple version now beats a clever one later.
He presents in the **dark theme**; check dark first, light second.

Charles can be asked, but only through me: if something on your slides is truly his decision, take the default in
your brief (or your own judgement), carry on, and list the question in your report.

## Read first

- `talk_options/round8/FEEDBACK.md`: the passages marked with your slide ids, and `[overall]`. His words outrank my
  paraphrase in your brief wherever they differ.
- Style memories (short), in `/home/crw/.claude/projects/-home-crw-Programming-DepthEmbedding/memory/`:
  `talk-figure-language.md`, `talk-slide-argument-flow.md`, `talk-slide-style.md`; plus `talk-claims-scope.md` and
  `talk-cluster-step-kmeans.md` if your slides show results or clusters.
- The deck: `site/content/talk.html` (one `<section class="tslide" id="t-…">` per slide; figures are
  `<figure data-tfig="name">` drawn by a function registered under that name in a `site/js/talk_*.js` module).
  Shared glyphs (`net`, `resnet`, `transformer`, `cycle`) are in `site/js/talk_v2_common.js`.
- The deck as it stands, every slide at 1920×1080: `talk_options/round8/shots/before/dark/NN-<slide-id>.png`.

## Rules

1. **Files.** Edit only the files your brief gives you. In `site/content/talk.html`, use the Edit tool only (never
   rewrite the file) and touch only your own `<section>`s: other agents are editing the same file right now. If you
   need a change in a file that is not yours, do not make it: describe it in your report and I will apply it.
2. **No floater text.** Labels, not sentences; a label sits on the thing it names. Remove loose captions.
3. **Visual language, the same on every slide.** A network is its node-and-hairline glyph (or the `resnet` /
   `transformer` glyph). Depth runs left to right; training runs downward. Colour = class in the deck's class
   palette. **Accent orange means "the thing being pointed at right now"** (the active layer, the followed input):
   never a decorative ring round a whole network. A glyph's name is a word ("network A", "ResNet-20"), never a
   bare letter. When an animation steps through layers, the glyph's active layer lights up in step with it.
4. **Boxes.** Hairline boxes do not show in the dark theme on a projector. Every plot box and outline box on your
   slides uses `stroke: var(--t-box); stroke-width: var(--t-box-w)` (or `border: var(--t-box-w) solid var(--t-box)`).
   Both are defined in `site/css/talk.css` already. Dividers between halves or thirds of a slide use the same colour.
5. **Citations and credits.** Paper citations leave the slide face: put them in one `<p class="t-cites">…</p>` that
   is a direct child of your `<section>` (links with class `p-cite`, separated by " · "). The frame agent shows that
   element in the footer at the bottom right, beside the progress line. Do not style or position it. Collaborator
   credits ("joint work with …") appear on the title slide only.
6. **Play and scrub.** Every animated slide exposes exactly one `<button class="pf-play">` (text "Play" / "Pause");
   do not position it: `talk.js` shows it as one orange button at the bottom left. New this round: if your slide has
   a scrub slider, give that one `<input type="range">` the attribute `data-scrub` and do not position it either;
   `talk.js` shows it at the bottom left beside the play button and hides yours (it reads and writes your input's
   `value`/`min`/`max`/`step` and dispatches `input` events on it, so keep your `input` listener and keep setting
   `.value` as the animation runs). Any readout ("layer b5", "step 32,000") stays with your figure, attached to the
   thing it describes. If a slide has two animations, one button and one slider drive both together.
7. **Words.** "transformer LLMs" (not "LMs", not bare "LLMs" where the claim is about transformers). Results are
   "clusters". No "born" / "dies". Do not add a number or finding that is not already in the deck or computed from
   data in the repo. Drop "Fiedler cuts" from every chart and legend on a slide face.
8. **Size.** Designed for 1920×1080 presenting mode. Nothing a viewer must read under about 16 px. Text must sit
   inside its box.

## Build and look

Build into your own directory (about a second; do not use `build/site`, that is mine):

    uv run --with numpy --with scipy --with pillow python site/build_site.py --viewer-from build/vsrc --out build/r8-<you>

Screenshot one slide in presenting mode, both themes, 1920×1080 (prints console errors; they must be `[]`):

    uv run --with playwright python talk_options/tools/one.py http://depthembedding-515c54.localhost:8771/build/r8-<you>/ <slide-id> talk_options/round8/shots/<you>/<slide-id> [css-selector-to-click-first]

Look at your screenshots (Read tool) and iterate until the slide is good; `node --check` every JS file you edit.
A page server is already running at that address: never start one. Do not commit, push or deploy. Other agents'
half-finished edits may break the build for a moment; if an error is in a file that is not yours, wait a minute and
rebuild. For an animated slide, take screenshots at more than one moment (write a small playwright script in
`talk_options/round8/shots/<you>/` if `one.py` is not enough).

## Report (short)

What changed on each slide; decisions you took; questions for Charles (with the default you used); changes you need
in files that are not yours; where the final dark screenshots are.
