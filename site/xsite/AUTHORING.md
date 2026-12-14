# Writing an Experiments page

This guide is for whoever adds or rewrites an entry on the site's Experiments tab, most likely an LLM agent. Since
14 December 2026 the tab is a small number of **reports** (`settings`, `training-choices`, `clusters`, `inversion`),
each answering one question, followed by a collapsed archive of the earlier pages. Read the rendered `settings` report
and its generator `gen_rep_settings.py` before writing. Most of what follows is preference with its reason, so that
you can judge cases it does not cover.

## Reports (the current shape)

The owner on the pages the reports replaced (11 pages, 600 to 2,000 words each): "practically unreadable"; several
were "three or four separate items … which all belong to one idea"; plots labelled their axes "with some unknown
operational term rather than a standard mathematical term". What he asked for: "a report or executive summary" he can
"skim and understand very quickly", "high order bits first especially through high quality visuals and interactives",
a small amount of technical text "as a drop-down", and no vagueness "in the service of removing complexity".

**Before a new report or a new experiment: ask whether it belongs in an existing report.** A new measurement of an
existing question is a new panel (or a replaced panel), not a new page. A new page needs a question none of the
reports asks.

**Before running an experiment, agree its plots.** Send the owner a mock-up of each planned plot, with made-up data
marked as such: the axes named by the standard mathematical quantity, the reference values that will be drawn (chance,
permutation null, second seed, baseline), and what each possible outcome would look like. The operationalisation and
the baselines are his to approve before compute is spent, and a plot that cannot be mocked up is a sign the question
is not yet sharp.

Anatomy (the kit `rep.py` writes all of it; `rep.check_limits` enforces the word limits):

- **Step strip**: the method's six steps, the ones this report varies lit.
- **Question** (`h2`, at most 10 words) and a **one-sentence answer** (at most 25) at the strength the plots support.
  A mixed or negative result is stated as such.
- **Summary figure**: the whole result at a glance (verdict cards under the pipeline, or one ranked plot).
- **Three to six panels**, each one row: *what is varied and how it is scored* (a framed schematic carrying the formula
  of the statistic) then *what came back* (the plot), then a **verdict line** (at most 20 words, tone held / mixed /
  against) and an optional closed Details.
- **Closed at the bottom**: All numbers, Definitions, links to code and to the archived long pages.
- Under about 150 visible words outside figures. No "what this does not show" section and no footnotes: a limit that
  changes the reading goes on the plot or in the verdict; the rest goes in Details.

Figure rules:

- **Axes carry the standard name and symbol** of what is plotted ("subspace overlap o = tr(P_A P_B)/K", "cosine
  similarity after one rotation Q", "KL divergence", "adjusted Rand index"), never a term coined in the project.
  If a statistic has no standard name, write its formula on the axis.
- **Reference values are drawn and labelled on the plot**, with the n they were computed on: chance, the permutation
  null (say which permutation and how many draws), the second seed (a reference, not a ceiling), the baseline method.
- **Compare like with like in one plot.** A column or series computed on a different object (uncoupled eigenvectors
  against the joint embedding, another probe set, another reference-set size) is labelled as such or moved to its own
  plot. An outside review of the first report caught exactly this.
- **Say what one mark is** in the plot's sub-title; label series directly; at most six emphasised series.
- **One visual language**: depth left to right; `rep.ax_layer`, `ax_K`, `ax_t` for the shared axes; `COL`,
  `NET_COLOUR` for anything that already has a colour; tokens only, both themes.
- Schematics carry the "schematic" chip and never look like data. Nothing typed by hand: every number, in text or in
  SVG, comes through `rep.Facts`.

Machinery: `site/xsite/gen_rep_<id>.py` writes the fragment, `assets/x/<id>.json` (`card.answer`, `card.figure`: a
small inline SVG for the overview card) and `assets/x/<id>.facts.json` (copied from the audited facts of older
entries, with drift checks, or computed from saved outputs and registered). The manifest entry has `"tier": "report"`;
archived entries have `"tier": "archive"` and stay reachable from the collapsed list. Run `--check`, `check_fragment.py`,
a build into your own `--out` directory, and look at screenshots at 1200 px (both themes) and 390 px.

Review, in this order of value: an outside critic who checks each plotted quantity against its source and asks what
each comparison is confounded with; a fresh reader who is shown only the rendered page and says what it shows and
where they had to guess.

The sections below were written for the earlier "story pages" (now in the archive). Their notes on the reader, on
words, on numbers and on the commands still apply; "The shape of a page" does not.

## The reader

The owner found the original entries "literally unreadable … so LLM-y and jargon heavy". What he asked for instead:
each page should "convey and explore a single idea … giving good visuals and intuition, building up to one main plot
or interactive, and explaining what it shows and justifying why that relates to the question. Aim to present well,
like in a paper or at a talk, rather than to be maximally comprehensive; it's fine to sweep extremely minor details
under to footnotes."

The readers are people like the LessWrong audience or Richard Ngo's collaborators who have read the primer (`#primer`).
They are willing to follow mathematics but are persuaded by a clear argument, not by notation. Assume "text will not
be read much vs graphics": the page works like a talk, where each figure carries one step and the text is what the
speaker would say over it. Even the primer, which the owner liked ("okay this is really great wow"), was "a little
heavy" on text. The body (title, answer, headings, comments and limits, not captions or notes) has been about 300
words on every page so far.

Plain words should not become evasive. The owner found the primer "a bit overly elliptical in avoiding math to avoid
jargon". The footnotes can be fully technical: "if someone gives a shit about my using snekhorn vs knn, we can trust
that they'll know enough to care." Credit prior work briefly, as inspiration ("we take X mathematical technique as
used in Y"), rather than under a heading asking whether it has been done before.

## The shape of an archived story page, and why

- **Title: a plain question** a reader might ask, with no invented terms. The same words are the manifest `title`
  (the build fails if the fragment's `h2` differs) and the card's `title` (the number audit compares it).
- **Answer**, directly under it, bold first and at the strength the measurement supports, then a sentence or two on
  what was measured and on how many cases. A reader who stops here should not come away believing too much.
- **Recap strip** (`aside.x-recap`): a picture of one network's map at three layers and two sentences, linking the
  primer. Use it when the page relies on the map; `x4-paths` does not, so it has none.
- **Setup figure** with a drawing of the network. The owner: "most of the time it is good to diagram the networks in
  question … a diagram that one can interpret in 3 seconds". Mark which layers are compared and what was held fixed.
- **The main figure, early.** A phone reader should reach its marks, not just its heading, within about three screens.
  Prefer something the reader can point at or step through: hover interaction is "very helpful for intuitions and
  apparent-polish", and the owner accepts putting some of the justification in it if the premise it relies on is
  stated.
- **Headings that state the steps of the argument**, so that skimming the headings gives the argument ("A class
  probability can fall steeply while no layer moves in a burst", not "Results"). The owner asked that section titles
  "more clearly orient around the overall intellectual argument".
- **At most one supporting chart**, usually the aggregate behind the main figure's example.
- **"What this does not show"**: two or three limits a sceptical reader would raise first, each opening with a bold
  phrase. Honest limits make the rest credible.
- **Collapsed check** (`details.x-check`), if there is a control worth showing. Its summary states the result.
- **Notes** (`details.x-notes-wrap`), numbered in order of first mention: controls, caveats, technical choices,
  related work. **Exact definitions** (`details.x-defs`): enough to recompute every printed number, with equations.
- **Links line** (`p.x-links`): findings, code, specification, page data, and the viewer where relevant.

Equations belong where a figure has already given their terms meaning, and only the central one or two reach the body.
Keep the old entries' number tiles, definition tables, caveat lists and decision logs out of the main argument; a
table inside Exact definitions is fine (`x1-data` has one).

## What went wrong before, and how it was caught

Independent critics and readers caught each of these; plan for them rather than hoping to avoid them.

- **Overclaiming answers.** On every page the first draft said more than the measurement did: "almost as a second
  CIFAR-10 network does" where the ranges did not overlap; "the last block does the flipping" when only 155 of 1,000
  images fit that story. Name the reference, the subset, and whether a statement is about the average or each case.
- **A default example presented as typical.** The frog → ship walk ranked 128th of 150 by the quantity the reader
  would compare; an "unusually tidy" truck dominated the adversarial draft. Choose examples by a stated rule, say the
  rule beside the selector, and put the population figure next to the example. Fixed text written for the default
  example broke when a reader selected another; make captions follow the selection, or say what they describe.
- **Marks explained only in the notes.** A reviewer at phone width could not tell whether a grey band was uncertainty
  or variation across walks; it was neither. Say what every band, dot, shade and dashed line is beside or above the
  figure, in the reader's terms.
- **An aggregate read as a single trajectory.** A chart of medians across walks, which rose steeply at its right-hand
  end on a phone, read as the moment a change happens. Headings and a line above the plot ("Each point summarises 150
  walks at one stage. Read across stages, not along a walk") prevent this.
- **Labels colliding or vanishing on phones.** Tick thinning hid the one tick that mattered; rows of buttons did not
  fit 390 px. Estimates of text width do not count as a check; look at the built page.
- **Numbers typed or rounded by hand.** Double rounding printed 0.87 for 0.8649719; a rounded maximum became a false
  bound ("none faster than 3.7" for 3.73655); a note said a gap shrank when it grew. Every printed number comes from
  the generator, rounded once from the unrounded value.
- **A measurement that does not separate the explanations.** Before a figure is built, ask what it would look like if
  the rival explanation were true. If both would look alike, the page needs a control or a weaker claim.

## Words and layer names

Use the primer's words: image, network, layer, map, neighbours or closest images, agreement. Terms such as site,
probe, operator, joint coordinates, mode, overlay, kernel, k-NN and CKA are fine in notes and definitions but should
be explained or avoided in the body.

The ResNet-20 pages number layers 1–10: layer 1 is the stem and layers 2–10 are resblocks 1–9, so layer 7 is
resblock 6. The viewer and the data use `stem` and `b1`–`b9`; never print `b6`. Say the correspondence once, in the
setup caption or a note, and give both names in readouts (the linked maps print "Layer 7 of 10 · resblock 6").
The ViT page numbers its own layers 1–13 and explains them the same way. Name outputs plainly: "pooled", "scores",
"class probability".

## Figures

Story figures are web components that the tab mounts when they come near the screen (`renderFigure` in
`site/js/main.js`). Each reads one object in the entry's payload, `assets/x/<id>.json#<key>`. The header comment of
each file lists its core fields; later pages added options, so search the file for `spec.` and copy from the
generator of the page closest to yours.

- `figure.x-maps[data-maps]` (`js/xmaps.js`): several networks' maps side by side with a layer slider, image picking
  and nearest-neighbour thumbnails. Add `x-wide` to let it extend past the text column. It reads packaged map data
  from `data/sitex/ops/` (format in `SCHEMA.md`).
- `figure.x-chart[data-chart]` (`js/xchart.js`): a line chart labelled at the line ends, with a value readout on
  hover, tap or arrow keys, optional single-pair lines (`pairsLabel`) and extra series (`extra`). A series' `set`
  picks its colour from the CSS variable `--x-set-<set>` in `css/xstory.css`; define new ones there as aliases of
  existing colours so both themes stay right. Put a `div.x-figtitle` (with an optional `span.x-figsub`) inside the
  figure; `p.x-chart-lead` above the plot and `b.x-chart-annot` in the caption are available.
- `figure.x-counts[data-nb][data-kind]` (`js/xnbrs.js`) and `figure.x-walk[data-walk]` (`js/xwalk.js`) were written
  for the adversarial and straight-walk pages; reuse means adapting them.
- `aside.x-recap` with `div.x-recap-pic[data-op]` draws the recap strip.
- Static figures are HTML in `figure.x-static`. Networks are drawn with `div.x-net` (one `<i>` per slab; class `on`
  for compared layers, `res` for a skip-connection arc; `div.x-net-cap` above and `div.x-net-brace` below), or
  `x-net-mini` for a small unlabelled row; see the setup figures of `x4-paths` and `pre-pipelines`.

Every figure needs a non-empty `figcaption`, and colours come from the palette tokens, not literal hex in the
fragment (the fragment check warns). Note anchors are `id="n-<key>-<k>"` linked as `#experiments/n-<key>-<k>`; the
link opens the closed Notes. All entries share one page, so ids must be unique across the tab.

## Numbers

Nothing measured is typed into the page. A generator, `site/xsite/gen_<name>.py`, reads the stored outputs (pinning
their SHA-256 hashes) and writes `site/assets/x/<id>.json` (figure payloads and the `card`) and
`site/assets/x/<id>.facts.json`, using `Out` from `xlib.py`. The page refers to a number as `{{fact:x.<id>.<name>}}`;
the build substitutes the fact's `text` and fails on unknown or malformed tokens. Each fact records its unrounded
`value`, its `text`, a `source` a checker can follow, and a tier: R (recomputable from raw arrays), P (aggregated from
saved per-case measurements) or S (a transcribed summary).

For new facts, round once from the unrounded value, halves away from zero (`Decimal` with `ROUND_HALF_UP`, as `fmt`
in `gen_x4.py` or `story_text` in `gen_ae.py`). `Out.fact` formats with Python's float formatting instead, so those
generators overwrite `text`; `gen_x1.py` still uses `Out.fact` as it is. Never round a value that was already rounded
for storage. A rounded maximum is "the largest was …", not a bound. Plotted arrays stay unrounded or keep a few
significant digits.

Before the generator, write a spec with a table of every token: name, decimals, today's value and an exact
definition. The definitions are what lets someone else recompute the numbers.

The independent audit is `site/xsite/check_numbers.py`. It compares each recomputation an entry's audit submits with
the stored value and printed text. For registered story pages it also checks that every token used on the page and
card was recomputed (unused catalogue facts are not checked) and that the built page matches the resolved fragment.
A new story entry needs:

- an audit module, `audit_<name>.py` (as `audit_x4.py`), that recomputes every fact and also the plotted arrays, since
  a chart can be wrong while every printed number is right (`agree_figure` in `audit_story.py` compares arrays
  element by element);
- registration in `check_numbers.py`: the entry in `ENTRIES` with its checker at the same position in `CHECKS`, its
  figure keys in `STORY_FIGURES` in the order the fragment uses them, and its card string count in
  `STORY_CARD_NUMBERS`. Submit newly rounded rows with `places=` (and list percentages and comma-grouped counts in
  `STORY_PERCENTS` and `STORY_GROUPED`), or the checker falls back to its older rule. Only entries in
  `STORY_FIGURES` have their whole page audited; for the rest only the text before the first `h3` is. The target
  scan recognises `data-chart`, `data-maps` and `data-walk` (not `data-nb`), and `story_asset_problems` assumes a
  `maps` figure except for `x4-paths`, so a page without one needs that function adapted.

The audit must not import the generator or share its code, because a shared bug would then pass; `audit_story.py`
holds primitives shared between audits only.

## Commands

The raw inputs live in `data/` and builds in `build/`, both outside git; a new worktree needs them linked or staged
(`SCHEMA.md`, "Packaging from the pinned inputs"). Run from the worktree root, after the entry is in `index.json`. A
build replaces its `--out` directory entirely, so use your own directory, never the shared `build/site`.
`--viewer-from` reuses an existing build's viewer data; without it the build exports the viewer from `data/`.

```sh
uv run --with numpy --with scipy --with pillow python site/xsite/gen_<name>.py
uv run --with numpy python site/check_fragment.py <id>
uv run --with numpy --with scipy --with pillow python site/build_site.py --out <dir> --viewer-from build/site
uv run --with numpy --with scipy python site/xsite/check_numbers.py <dir>/index.html
python3 -m http.server <port> --bind 127.0.0.1 -d <dir>      # in another process; stop it afterwards
uv run --with pillow python site/check_browser.py http://127.0.0.1:<port>/ <shots-dir> --session <name>
```

Some generators need more packages; the README lists the full set. `check_fragment.py` warns "missing .x-scope" on
every story page, a leftover of the old layout, so its `--strict` mode fails on them; read the warnings instead.
`check_browser.py` visits every tab and entry at 1440 and 390 px and reports console errors, broken images and failed
requests, but it exercises only the old figure types: it does not touch a story figure's controls. So try the page
yourself at both widths and in both themes (the theme is stored in `localStorage` under `de-theme`): scroll to the
marks, change the default selection, and check that marks, caption and readout still agree.

To finish: make the thumbnail (below), rerun the generator so the card picks it up, build with `--strict` (which
requires every fragment, card and thumbnail) into your own directory, and run the audit and browser check on that
build. Release that checked build by the README's route (a single orphan commit on `gh-pages`), from a tree that
includes the other agents' latest work.

## How a page is made, and who reviews it

1. A candid judgement of the experiment before any design: is it a smart experiment, what does it establish, what is
   an artefact of the method, what would a sceptic ask first. Some entries deserve a merge, an appendix or a cut.
2. A spec: the one idea, each slide's heading, figure and comment, and the token table.
3. An independent critic recomputes the numbers from the raw files with its own code and challenges the claims,
   iterated until no material objection remains. This is where overclaims and wrong numbers were caught cheaply.
4. The generator writes the payload and facts; then the figure code and the fragment, with text revised against the
   finished figures so that captions describe what is on screen.
5. An independent reader reviews the built page at desktop and phone widths in both themes, asked where they get lost
   and what the figure does not show, without being told what to conclude. Problems of the reader's path (a band
   read as uncertainty, a median read as a trajectory) surfaced only here.
6. An adversarial code review of the generator, figure code and fragment.
7. The independent numbers audit, written by someone who did not write the generator.
8. Build, audit, browser check, commit, deploy.

Each reviewer is separate because each catches what the author, having seen the intended reading, cannot: the critic
the claims, the reader the page, the code reviewer the code, the auditor the numbers.

## Listing the entry

Add an object to `site/content/experiments/index.json`: `id` (a lower-case slug; the fragment's section id is
`x-<id>`), `title`, `group` (`inverting`, `probing` or `engineering`), `"story": true`, and `"pending": true` if a
non-strict build may skip the fragment while it is missing. Story entries are listed first on the overview, under
"Short pages", in manifest order. The card is the payload's `card`: `title` (the same question), `answer`, three to
five `numbers` strings (fact tokens allowed) and `thumb`, which must be `assets/fig/x_<id>_thumb.webp`. The
generator should add `thumb` only when that file exists. `check_browser.py --capture <id>` makes thumbnails only for
the old figure types, so for a story page take a screenshot of the main figure in the light theme and pass it through
`make_thumb` in `check_browser.py`, which trims it and centres it at 800 × 400 on white, as the existing ones are.
Files in `site/content/experiments/` whose names start with `_` (`_lede.html`, the overview's introduction, and
`_template.html`) are never entries.

## Older entries

Entries without `"story": true` use the old long layout, with `figure.emb-fig` (`js/embfig.js`) and `figure.live`
(`js/live.js`, fed by the `lines`, `heat`, `bars`, `dots` and `hist` helpers in `xlib.py`). They still build. Their
full field reference was in this file before the story pages; see `git show 7f68d6e:site/xsite/AUTHORING.md`.
