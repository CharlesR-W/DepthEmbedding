# Talk tab: handoff, morning of 9 December 2026

Talk: Iliad Rosetta seminar, Thursday 10 December. Everything below was done overnight from your feedback of
8 December. Branch `talk-tab`; the talk files are still uncommitted in git (as before).

## Where to look

- Local build: <http://depthembedding-515c54.localhost:8771/build/site/index.html#talk/t-title>
- Live site: Talk tab on GitHub Pages, deployed 9 December, round 7 (gh-pages commit `ae68a17`).
- Screenshots of every slide: `/tmp/claude-1000/-home-crw-Programming-DepthEmbedding/b88889c4-20ec-4dac-a3e7-b8df961aa7a9/scratchpad/r1/` (and `r2/` for the ones fixed afterwards).
- The deck as it was before this rework: `talk_held/talk_2026-12-08_before_rework.html`.

## Questions for you

Each has the default I used. Nothing else in this file is a question.

1. **Cells slide (`t-plateaus`).** Is the new picture right? It shows: move activation h at layer ℓ along several
   directions; read off at layer ℓ′; all nearby points land on one point; past the edge it lands elsewhere; curve
   flat then jump. *Default: keep.* The curve is drawn to the shape reported in the papers, not measured: the repo
   has no 1-D plateau trace. If Brianna has one, it should replace the drawn curve.
2. **Mesoscale slide (`t-cells`).** Small swirls (cells) inside larger swirls, sparse probe inputs as dots, one
   slider from "cells" to "large groups", a second slider that carries the dots round through the layers. Entirely
   schematic. *Default: keep.* Is this close enough to the eddies picture, or still not passable?
3. **Coherent-structures connection.** *Default: not named on any slide*; it only informs the mesoscale drawing.
4. **Step 1 slide (`t-neighbours`).** "Network 2" is the toy network with its groups moved and rotated, not a
   second trained network. It makes the point "distance differs (2.7 vs 0.6), neighbours agree (10 of 10)".
   *Default: keep as a cartoon.* Say if you want real numbers from two trained networks instead.
5. **Idea 1 with real photographs.** *Default: drawn cartoon* (two different dogs and a cat). A real-image version
   needs a compute run, since those activations are not on disk.
6. **Results order and the language-model slide.** The outside critique suggested opening the results with
   training data (0.95 against 0.36, with the shuffled control), saying aloud that VGG is the exception, and
   moving language models to backup. *Default: order unchanged, language-model slide kept.*
7. **Closing test on the agenda slide.** The critique suggested ending on the test that ties back to cells: do
   groups found from trajectories predict where moving an activation leaves the later layer unchanged?
   *Default: not added.*
8. **Following one pair of inputs** from Idea 1 through the method to the real run. *Default: partly done*: the
   three method-step slides follow one toy input "A" in orange; the Idea slides use the dogs and cat.
9. **Joke slide title.** *Default: "Restraint Shown".* Alternatives: "Restraint, Audited", "Things Left Unsaid".
   Starting tallies are 7, 3, 1, 4; click a row to add a stroke, shift-click to remove one.
10. **Old slides not redrawn.** `t-motivation` (kept as you said), `t-cloud`, the four results slides, `t-end`,
    `t-agenda`. The results slides still carry sentence ledes and the panel names "ViT-B · DINO" / "ViT-B · MAE";
    `t-end` still has a paragraph and a boxed type signature. *Default: left alone.* Say which to strip.
11. **Overview slide (`t-method`).** The two-network player is labelled "network A / network B" (they are
    ResNet-20 and ResNet-56). *Default: keep the plain labels.*

## What changed

**15 December:** the method strip now reads 1 Graph, 2 Couple, 3 Embed, 4 Cluster (the layers are coupled, then
the coupled graph is embedded). `t-modes` is the one-layer warm-up (steps 1 and 3 lit), `t-graph` is the coupling
(sheets and matrix; the embedding stays grey), and the new `t-joint` is the joint embedding (same drawing, paths
playing). The Primer's strips were renumbered to match. The order below is from 9 December.

Order now (26 slides): title · **1 The Problem of Interpretability** (motivation, coarse-graining theorem) ·
**2 Activation Cells** (point clouds, plateaus and cells, mesoscale, Idea 1, Idea 2) · **3 Building SLaTE**
(overview, 1 Graph, 2 Embed, 3 Couple, first real run, 4 Compare) · **4 Preliminary Results** (architectures,
training data, objectives, language models) · **5 Summary and Agenda** (summary, agenda, scorecard).

- Five dividers with your titles and subtitles, plus a five-station progress line.
- χ² theorem moved from the old "Aim" slide to `t-coarse`, right after the motivation.
- Removed: the Face 1 / Face 2 slides, the separate Laplacian slide, the Aim slide.
- **Network glyph**: the pills are gone everywhere. Networks are columns of small nodes joined by hairlines
  (`net()` in `site/js/talk_v2_common.js`; the older `stream()` now draws the same).
- **Text**: new slides have no lede sentences, only labels. Method slides keep one "Why" line with one to three
  papers and the collapsed details.
- **Pictograms**: number and one word only. Couple is three tilted sheets with each dot tied to its own copy
  below; Compare is one bundle of paths being turned onto another. They form the overview pipeline and a slim
  strip under the title of each method slide.
- **Method steps** use the toy network throughout (`toys.json`), following input A.
- **Spectral slide** no longer claims that distance in the embedding is random-walk distance (the plotted
  coordinates are not eigenvalue-weighted). Its "Why" line points to the coarse-graining theorem instead.
- **Real-run slide** (PCA / UMAP / SLaTE) moved into the method section, with brackets under the panels:
  "one fit per layer" twice, "one fit for all layers" once.
- **Compare slide** is new: one rotation for all layers, match depths, what is left.
- Results slides: the declutter and alignment fixes from earlier in the evening are included.

## How the cells are measured (checked against the papers)

The activation is moved at an early layer (Janiak et al.: residual stream after layer 1; Heimersheim & Mendel:
GPT-2 `blocks.1`), towards another real activation or along random directions. The rest of the network is run.
The change is read off later: Janiak at the final residual stream (L2 distance), Heimersheim & Mendel mainly as
KL divergence of the output. Near real activations the change stays flat, then jumps. Shinkle & Heimersheim find
the jump sharper the more layers lie between the move and the read-off.

## Files

| Slides | Code |
|---|---|
| deck source | `site/content/talk.html` (backups: `site/content/talk_backup.html`) |
| shared glyph, divider subtitle, "Why" line, theorem layout | `site/js/talk_v2_common.js`, `site/css/talk_v2_common.css` |
| cells, mesoscale | `site/js/talk_v2_cells.js`, `site/css/talk_v2_cells.css` |
| Idea 1, Idea 2, Compare | `site/js/talk_v2_ideas.js`, `site/css/talk_v2_ideas.css` |
| pictograms, strip, overview, dividers, brackets, scorecard | `site/js/talk_v2_frame.js`, `site/css/talk_v2_frame.css` |
| One layer (Graph + Embed), Couple, Embed jointly | `site/js/talk_v2_steps.js`, `site/css/talk_v2_steps.css` |
| registration | `site/js/talk.js` (imports, `DRAWN`, strip hook), `site/index.html` (stylesheets) |

Mock-ups from the option round: `talk_options/g*.html`. `talk_options/glyph_test.html` is a test sheet for the
network glyph.

## Build and deploy

```bash
cd ~/Programming/DepthEmbedding
uv run --with numpy --with scipy --with pillow python site/build_site.py --viewer-from build/vsrc
```

`build/vsrc/d` is a copy of the viewer data (the `--strict` build fails: `data/r20s0b/meta.json` is missing).
`build/v2_*` are the designers' scratch builds and can be deleted.

Deploy: copy `build/site/` into an empty directory, one orphan commit on `gh-pages`, force-push (README, line 80).

## Not checked

- Presenting mode (P, full screen) was not screenshotted; all checks were in the page view at 1600×900.
- Light theme was checked by the designers for the new figures only.
