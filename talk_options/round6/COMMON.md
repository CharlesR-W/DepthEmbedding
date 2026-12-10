# Talk deck, round 6 (evening of 9 December 2026): brief shared by every agent

Charles gives this talk tomorrow, 10 December, at the Iliad Rosetta seminar (up to one hour). The deck is the
Talk tab of this project's site. He has just given a long round of feedback on the deployed version; each agent
has one part of it. Several agents are working in this checkout at the same time. Please be kind to each other's
work: touch only the files your task names, and re-read a shared file before each edit to it.

He was warm about the work so far ("you have been doing really fantastic work"); the feedback is terse only
because it was dictated.

## Audience and standing rules (from earlier rounds; these still hold)

- Audience: broad, maths/physics-leaning researchers. The deck should "read itself"; idea over detail; Charles
  says the detail aloud. Easy pictures that are a bit inaccurate but convey the idea beat exact ones that are
  hard to read (do not label cartoons as data).
- Each slide is ONE argument read in ONE direction (left to right, 3 to 4 large stages joined by arrows).
  Comparative claims are laid out like a sentence with pictures as the nouns (thing, relation, thing).
- Text: labels next to things, not sentences. No ledes, captions or explanatory sentences on slide faces
  unless Charles dictated the sentence. Details go in a `<details class="t-how">` dropdown.
- Slide titles: short, Title Case.
- Maths: a few commonly understood symbols (L, λ, φ) small beside the object they name. Theorems stated
  concisely in ordinary mathematical language (hypotheses, identity, definitions), not chatty paraphrase.
- Wherever dots are coloured by class, say "(colour = class)" once, small. NEW: for the toy model do not add a
  colour legend at the side at all.
- Panels of plotted points get a thin box (class `v2-plot` rect, or the figure's existing panel box);
  schematic drawings stay unboxed. NEW: where a slide has separate regions (e.g. two plots of the same type),
  box each so the regions are clearly delineated; same type of object = same kind of box.
- Colours: dot colour = class (`cls(c)`); orange (`--accent`) only for the thing being pointed at; blue/red
  (`SIGN`) only for eigenvector values; structure in greys.
- Claims: activation plateaus/cells are measured (Brianna Grado-White's results are canonical; do not mention
  or hedge about Charles's own probes). Language models: visible similarity only, no numbers. No arguing
  against CKA or other papers on slide faces. Say "random walk", not "diffusion distance".
- "Meso-cell" is not a term. Cells are not a 2-D tiling. Do not name fluid mechanics / FTLEs on slides.
- Charles is a man (he/him).

## New in this round, applying to every slide

1. **No orange kicker.** The small orange line above each title (`<p class="t-kicker">`) is being removed from
   content slides (the frame agent does this globally in CSS/`talk.js`; dividers keep "Part n of m"). Do not
   rely on it for orientation and do not add new ones. You gain that vertical room.
2. **Networks run left to right, always**, and sit ABOVE the plot they feed (not beside it), unless your task
   says otherwise. Use the shared pictures in `site/js/talk_v2_common.js`:
   - `net(svg, {...})`: generic MLP (columns of nodes). Give it differing node counts so it is recognisable,
     e.g. `nodes: [3, 5, 5, 5, 4, 2]`: first and last layers differ from the middle.
   - `resnet(svg, {x, y, w, stages, ...})`: Charles's convention for ResNets: the residual stream is a line,
     each block a rectangle off to the side, rectangle size = width of the block, count in proportion to
     depth. ResNet-20 `[[3,1],[3,2],[3,4]]`, ResNet-32 `[[5,1],[5,2],[5,4]]`, ResNet-56 `[[9,1],[9,2],[9,4]]`;
     VGG with `skip:false`. Use the same `pitch` for networks shown together so depth is comparable.
   - `transformer(svg, {x, y, w, blocks, tokens, kind:"lm"|"vit", words})`: token streams with attention
     and MLP rectangles. Use for anything about LLMs, and `kind:"vit"` for vision transformers.
   The signatures are fixed. The frame agent may refine how they are drawn; do not edit that file yourself
   (ask in your report if you need something added).
3. **Name real networks** (ResNet-20, ResNet-56, VGG-16, ViT-B, Pythia, OLMo). An earlier instruction to avoid
   names was a misunderstanding; it applied only to the unexplained objective names DINO/MAE.
4. **Drawn (non-data) animations are slow and rest at the end.** Use `cycle(host, frame, {dur, hold, lead})`
   from `talk_v2_common.js`: one pass slow enough to follow as it goes (about 6 to 9 s), then hold the final
   state for a good while (about 6 s), then repeat. No jumpy motion: interpolate, ease, never teleport.
   Data players (the real-embedding players with a layer slider) keep their own timing.
5. **Method strip**: there are now THREE steps (1 Graph, 2 Embed, 3 Couple). Overlaying/comparing two networks
   is no longer a numbered step (the overlay slide stays).
6. "test images" is now "probe images" everywhere.

## Files and build

- Deck source: `site/content/talk.html` (one `<section class="tslide" id="t-...">` per slide). Figures are drawn
  by JS into `<figure class="tfig" data-tfig="NAME"><div class="tfig-body"></div></figure>`; `NAME` maps to a
  function exported in a `FIGS`-style object from a `site/js/talk_v2_*.js` file and spread into `DRAWN` in
  `site/js/talk.js` (line ~535). Stylesheets are linked in `site/index.html`.
- Shared helpers: `site/js/talk_v2_common.js` (`s, el, tx, rng, marker, cls, SIGN, net, resnet, transformer,
  cycle`), `site/css/talk_v2_common.css`.
- Build into YOUR OWN directory so agents do not collide (replace NAME):
  `uv run --with numpy --with scipy --with pillow python site/build_site.py --viewer-from build/vsrc --out build/r6_NAME`
  (check `python site/build_site.py -h` for the exact output flag; if there is none, copy what an earlier
  `build/v2_*` scratch build did). Do NOT build into `build/site` (the orchestrator does that at the end).
- Look at your slides: `uv run -q --with playwright python talk_options/tools/shot.py <outdir> http://depthembedding-515c54.localhost:8771/build/r6_NAME/index.html t-id1 t-id2 [--theme light] [--wait 4000]`
  (1600x900 PNGs; prints console errors). The page server is always on; never start another server.
  Look at every slide you changed, in dark theme and once in light, and fix what you see before reporting.
  Put screenshots in `talk_options/round6/shots/NAME/`.
- Before/after: the current deployed look of every slide is in `talk_options/round6/before/` (PNG per slide id).
- Do not commit, do not deploy, do not touch `gh-pages`.

## Options for Charles

Where your task says "offer options", build the default into the deck and put each alternative in a
standalone mock-up page `talk_options/round6/<slide>-<n><letter>.html` (he opens them at
`http://depthembedding-515c54.localhost:8771/talk_options/round6/...`). Name them "Choice 1, option a",
"Choice 1, option b" (a number, then a lower-case letter); in one line say what the choice is a choice OF.
Keep to two or three options per choice.

## Your report (short)

What you changed per slide; screenshot paths; the options you built; questions for Charles as a numbered list,
each with the default you used; anything you could not do. You may start your own subagents if it helps (run
them in the foreground); treat them kindly and pass that on.
