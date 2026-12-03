# pre: published pretrained networks at 224 px (2026-12-03)

Exploratory. Spec with the review revisions and the deviations found in implementation: `SPEC.md`. Results page: the
Experiments entry `pre-pipelines` (“Do published ImageNet networks trained in different ways agree on which images are
neighbours?”); all 23 networks are in the Viewer under “Pretrained at 224 px”.

| Path | What |
|---|---|
| `xp/pretrained.py` | Network table (23 networks: 12 core, 3 other-data, 8 extras), loaders with pinned weights, taps, readout rules, the chunked float64 Gram, and the data / check / acc / embed units. |
| `xp/modal_pre.py` | Modal app `crw-depth-pre` (new; `crw-depth-xp` is not touched): stages `data`, `check`, `acc`, `embed_pre`, `op_pre`, `compare_pre`, `controls`. |
| `xp/stage_compare_pre.py` | Ragged-site comparison: per readout rule, every site of every network in one list; overlap, exact class-only expectation, permutation references, readouts, CKA, endpoint atlas. Also the legacy replay against `compare/c10.npz`. |
| `xp/runs/*_pre_*.json` | One record per launch (stage, cfg, call id). |
| `site/xsite/fetch.py` (`PRE_*`), `pin_pre.py`, `inputs.json` | Staged and pinned inputs: operators and neighbour lists only (never the Grams), compare outputs, loader manifest (`pre-<net>-free` operator records). |
| `site/build_site.py` (`export_pre`, `pre_describe`), `site/js/embedding.js`, `site/css/site.css` | The viewer group “Pretrained at 224 px”: published weights, score with its kind and source, the MAE note, the upsampling note. |
| `site/xsite/gen_pre.py`, `site/content/experiments/pre-pipelines.html`, `site/xsite/check_numbers.py` (`pre`) | The Experiments entry; every number is a generator fact, recomputed independently from the staged neighbour lists by `check_numbers.py`. Pointers added to `ae-objective` and `x1-data`; a line in `_lede.html`. |

On the volume `crw-depth-xp-results` (layout in the `pretrained.py` docstring; the `embed/` part is the contract with
LayerSpace):

| Path | What |
|---|---|
| `pre/mirror/` | The two validation parquet files of `benjamin-paine/imagenet-1k-256x256` @ `1bd04004` (703 MB) and `labels.npy`. |
| `pre/probes/{c10up,inval}.npz`, `probes.json` | Both probes as uint8 (2000, 3, 224, 224) with SHA-256, labels, ids; `inval` synsets and wnids. |
| `pre/check/<net>.json`, `pre/acc/<net>.json` | Loader checks 1-2 and mirror accuracy (check 3), one part per network. |
| `pre_manifest.json` | One row per network, merged from the parts. |
| `pre/controls/gram_c10-s0.json` | Control 1. |
| `embed/<net>/<probe>/` | `gram.npy`, `gram_<rule>.npy`, `gram_head.npy`, `knn*.npy`, `meta.npz`, `op_knn15_free.npz`, `DONE`. |
| `compare_pre/legacy_c10_float{32,64}.{npz,json}` | Control 2 (the legacy replay). |
| `compare_pre_pilot/{inval,c10up}.{npz,json}` | Smoke test of the compare stage on the pilot networks only; superseded by `compare_pre/` after the full run. |

## Reproduce

```bash
set -a; source ~/.config/agent-keys/env; set +a           # HF_TOKEN is passed to Modal as a secret at deploy
uv run --with modal python xp/modal_pre.py deploy          # wait ~30 s before launching (warm containers keep old code)
uv run --with modal python xp/modal_pre.py launch data
uv run --with modal python xp/modal_pre.py launch controls
uv run --with modal python xp/modal_pre.py launch check                 # all 23 networks
uv run --with modal python xp/modal_pre.py launch compare_pre '{"units":[{"legacy":"c10"}],"cka_dtype":"float32"}'
uv run --with modal python xp/modal_pre.py launch compare_pre '{"units":[{"legacy":"c10"}],"cka_dtype":"float64"}'
# pilot
uv run --with modal python xp/modal_pre.py launch acc '{"nets":["r50-sup-tv1","vitb-sup-deit"]}'
uv run --with modal python xp/modal_pre.py launch embed_pre '{"units":[["r50-sup-tv1","c10up"],["r50-sup-tv1","inval"],["vitb-sup-deit","c10up"],["vitb-sup-deit","inval"],["vitl-dinov2","inval"]]}'
uv run --with modal python xp/modal_pre.py launch compare_pre '{"units":[{"probe":"inval"},{"probe":"c10up"}],"out":"compare_pre_pilot","nets":["r50-sup-tv1","vitb-sup-deit"]}'   # after the embed units finish; the original pilot ran before "nets" was required
# full run (units already done are skipped)
uv run --with modal python xp/modal_pre.py launch acc                   # the 11 remaining scored networks
uv run --with modal python xp/modal_pre.py launch embed_pre             # the 41 remaining (network, probe) units
uv run --with modal python xp/modal_pre.py launch compare_pre '{"units":[{"probe":"c10up"},{"probe":"inval"}]}'   # after embed_pre
uv run --with modal python xp/modal_pre.py launch op_pre                # CPU backfill of missing c10up operators for the 8 extras
uv run --with modal python xp/modal_pre.py status <call id>
uv run --with modal python xp/modal_pre.py fetch embed /data/tmp/<dir> op_knn15_free knn    # only operators and neighbour lists
```

## Status (2026-12-03)

All stages complete, including the site. Pilot first, then (after code review) the full run and the site. Launch records with call ids are in `xp/runs/20261203-*_pre_*.json`.
GPU queueing (another project's app held GPUs in the workspace) added about 10 minutes before the pilot's workers
started; container times below exclude it.

| Stage | Units | Container time | Result |
|---|---|---|---|
| data | 1 (CPU) | 13 s | Mirror files hashed; `c10up` ids hash equals the viewer's `probe.npz` `idx`; `inval` = 40 synsets × 50. |
| controls | 1 (L4) | ~1 min | Chunked Gram (1,000-feature chunks) on `c10-s0` against the published float64 Grams: max abs difference 1.6e-6 (sites stem..logits, all below 1e-5); against the stored float32 Grams 7e-9; kNN lists identical at every site. |
| check | 23 (L4) | 1-27 s each, plus start-up | Check 1 passes for all 23 (library pool / pre-logits / logits reproduced exactly; batch independence ≤ 6.1e-6). Check 2 passes for all 7 references (max relative ≤ 1.0e-5). MAE needed a corrected reference, see `SPEC.md` deviations. |
| compare (legacy) | 2 (CPU) | 38-42 s | `nn`, `readout`, `nn_perm`, `nn_within` exact; `cka` exact in float32 and within 6.7e-6 in float64; self-pairs 1 (float64: 1.4e-13); exact class-only expectation against 200 within-class permutations (`c10-s0` × `c10-s1`, 12 sites): max abs difference 2.4e-4, max z 1.96. |
| acc (pilot) | 2 (A10) | 66 s, 202 s | `r50-sup-tv1` 73.52 (published 76.13), `vitb-sup-deit` 79.30 (published 81.98), ImageNet-1k validation, 256 px mirror. Both 2.6-2.7 points low: investigated, attributed to the mirror's quality-75 JPEG re-encoding (`SPEC.md` deviations); both proceed. |
| embed (pilot) | 5 (A100) | 50, 78, 51, 50, 88 s | `r50-sup-tv1` and `vitb-sup-deit` on both probes, `vitl-dinov2` on `inval`. Peak GPU 16-29 GB, peak RSS 8-9.4 GB; 0.61 GB written per ResNet-50 unit, 0.65 GB per ViT-B, 1.21 GB for ViT-L. `fit_op` residuals 5.8e-13 to 1.7e-12 (below 1e-6). No tied 15th/16th neighbours at any site. |
| compare (pilot) | 2 (CPU) | 15-18 s | Runs on the pilot outputs; self-overlap 1 and self-CKA within 1.5e-13 for every rule. |
| acc, embed_pre (full) | 11 + 41 | see the launch records | All 23 networks on both probes; the 15 operators (core and other-data, `c10up`) have residuals below 1e-6 (checked again at site build). Mirror accuracies 1.8 to 4.3 points below the published figures for all 13 measured networks (the largest gap, `r50-dino`, 71.04 against 75.3); attributed to the mirror's re-encoding as for the pilot, not proven. |
| compare (full) | 2 (CPU) | 195 s (`c10up`), 166 s (`inval`) | Call `fc-01M8Y5DVFJNAJH99ANV2DGWA2R`; `compare_pre/{c10up,inval}.{npz,json}`: 23 networks, 399 primary sites, 231 channel-mean, 168 mean-patch and all-token sites, 11 head sites. |
| site | local | – | Fetched about 600 MB (operators, neighbour lists, compare outputs) to `data/fetch/`; viewer group, generator, fragment, number checks. Private strict build checked with `check_fragment.py --strict`, `check_numbers.py` (0 failures) and `check_browser.py`; not deployed. |

### Viewer backfill: the 8 extras (2026-12-03)

The 8 extras were embedded in the full run, but the viewer only had operators for the 15 core and other-data
networks. Stage `op_pre` of `crw-depth-pre` backfilled their `c10up` operators on CPU (call
`fc-01M8Z2SVZS0JBEEN0N74FCJXJ3`, in `xp/runs/20261203-151102_pre_op_pre.json`). Each unit reused the archived
primary float32 Gram and the original kNN lists computed from the float64 Gram, with no new forward passes.
The neighbour graph is unchanged; only the out-of-sample kNN radii are limited by float32 cosine precision.
Each unit wrote `op_knn15_free.npz` and updated its `DONE`. All eight passed the residual check
(max 6.2e-10, below 1e-6). The workers took 15–111 s each, 377 s in total (about $0.06 estimated).
The viewer now has all 23 networks; the `pre-pipelines` entry’s figures and numbers did not change.

Spend so far: about $2.0 estimated from container times and Modal's 2026-12 prices (checks ~$1.1 over two runs, embed
~$0.5, acc ~$0.2, compares ~$0.2, data and controls ~$0.05); not an invoice.

Projected before the full run (estimated from the pilot, prices from modal.com/pricing on 2026-12-03): `acc`, 11 units,
~30 min of A10 time, ~$0.8; `embed_pre`, 41 units, ~65 min of A100 time, ~$3.5 (+20% for retries, ~$4.2);
`compare_pre`, 2 units, ~10-15 min each on 16 CPUs, ~$0.5. Total about $5.5, so about $7.5 for the whole entry
(spec: about $8, hard cap $20). Wall-clock about 30-45 min once GPUs are free. Storage: about 32 GB new on the volume
(within Modal's 1 TiB free volume allowance if the workspace is under it; otherwise about $3 a month).

Reviews: spec by GPT-6.2 Astra (three rounds); the site entry and viewer group by GPT-6.2 Astra (fixes folded in before the build).
