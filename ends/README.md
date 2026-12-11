# Ends-only computation

This run implements the chains and controls in [SPEC.md](SPEC.md) at step 64000. It uses the viewer's original
2,000-image CIFAR-10 probe, with stem, residual-block, pool and logits sites. It writes the measurements used by
the experiments page to the git-ignored `data/ends/`.

## Inputs

- The viewer's rule 0 uses centred-cosine distance, union 15-NN affinity weights of 1 and off-support weights
  of `1e-6`, symmetric Sinkhorn balancing, a lazy walk and relative site units. These are the default
  `own` viewer variant at `t = t*`.
- ResNet-20 seed 0 reads the stored lazy walks from `cm-cifar-coherent:/work/r20s0b/operators_64000_<site>.npy`.
  The old `/work/salign` scratch directory was absent. The other five networks replay their step-64000
  checkpoints on an A100, using the archived extraction's 128-image batches, TF32 disabled and full-precision
  centred cosines. The GPU workers save only directed neighbour indices. The CPU workers rebuild the
  balanced walks with `xp/dm.py` and reuse the shared site spectra and path operator.
- The ResNet-56 seed 0 replay also records the single pixel walk's neighbourhoods from ModelZoo-normalised
  inputs. It checks both test labels and raw image bytes against the archived probe.
- The reproduction gate pins the archived 16-bit frames and the actual built 8-bit viewer assets at
  `data/build_viewer/d/`. It checks probe order, coupling, shipped bytes, eigenvalues, neighbour agreement
  and a joint rotation residual. The viewer reconstructs each mode slice's scale from its archived squared
  norm. We apply the same decoding and use the viewer's default per-site Frobenius normalisation for residuals.

## Rerun

Run from the repository root. Prerequisites are the local viewer build and frame archives, access to the two
named Modal volumes, and the ModelZoo checkout used by the original runners. Use a fresh run name below.
The Modal coordinator calls are detached. Deploy each app before launching its work and wait for that app's
call to finish before redeploying it.

```sh
scratch=/data/tmp/DepthEmbedding-ends
run=ends-YYYYMMDD
mkdir -p "$scratch/fetch"
OPENBLAS_NUM_THREADS=2 uv run --with numpy --with scipy --with pillow python ends/viewer.py "$scratch/viewer"

uv run --with modal modal deploy ends/extract_modal.py
extract_call=$(uv run --with modal python ends/extract_modal.py launch "$run")
uv run --with modal python ends/extract_modal.py status "$extract_call"
uv run --with modal modal volume put cm-cifar-coherent "$scratch/viewer" "/analysis/ends/$run/viewer"

uv run --with modal modal deploy ends/run_modal.py
compute_call=$(uv run --with modal python ends/run_modal.py launch "$run" r20s0 r20s1 r32s0 r32s1 r56s0 r56s1)
uv run --with modal python ends/run_modal.py status "$compute_call"
uv run --with modal modal volume get cm-cifar-coherent "/analysis/ends/$run/parts/" "$scratch/fetch/"
```

Repeat each status command while it reports `running`. Save the finished call results and call IDs in a JSON object at `"$scratch/timing.json"`. After the six workers
succeed, merge and verify the data.

```sh
OPENBLAS_NUM_THREADS=2 uv run --with numpy --with scipy python ends/summarize.py \
  "$scratch/fetch/parts" data/ends --viewer "$scratch/viewer" --timing "$scratch/timing.json"
OPENBLAS_NUM_THREADS=2 uv run --with numpy --with scipy python ends/check_results.py data/ends --viewer "$scratch/viewer"
```

## Output layout

- `summary.json` stores scores under `networks[short][chain][site][str(K)][metric]`. `joint` holds the aggregate
  through-depth rotation residual. `aggregates` contains means and ranges over networks or architecture pairs.
  `chain_metadata` records site selections and completed cutoff bands. The headline broken-match rows average
  five draws, whose individual scores remain under the numbered chain names. The coupling-sweep maximum is an
  in-sample upper envelope. Seed 0 owns the single seed comparison for each architecture.
- `r<depth>s<seed>.npz` stores each chain's raw float32 `<chain>/frames` in `(2, 2000, 24)` order, with
  float64 `eigenvalues`, `residuals` and `scales` alongside. Joint eigenvalues and residuals are repeated across
  both ends. The first 17 columns cover K=16 plus its cutoff check. Each `<chain>/agreement.<site>.<K>` is an
  array of neighbour-intersection counts in probe order, divided by 15 to obtain agreement. The chance arrays
  have a leading draw axis. The joint rotation maps a candidate into its reference's coordinates. The
  `site_display_rotation` arrays for own-site frames are sitewise fits for display.
- `comparisons.npz` records the pooled broken-match counts, with an axis for the five draws, and the three
  distinct cross-seed comparisons per variant. Keys prepend the network to the chain and metric.

## Analysis choices

- Neighbour distances use the raw eigenslices, which the viewer obtains before optionally scaling a whole
  site. The residual fits a single orthogonal rotation to both ends after dividing each frame by its Frobenius
  norm. Reported rank uses singular values greater than `1e-7` times the largest. Subspace overlap sums
  squared principal cosines and divides by the larger rank, so unmatched directions contribute zero.
- A near-tie gap is at most 0.5% of the lower eigenvalue's magnitude or 100 times the maximum solver residual,
  whichever is greater. The completed comparison extends both frames until both cutoffs clear that threshold.
  The solve retains 24 modes to cover those wider-band readings.
- The pixel replacement puts the midpoint of an odd-length chain on the pixels half. The pixel figure's
  controls use the same five broken-match permutations as the native chain, with `t*` recalculated for
  each permuted graph. Both variants restore the logits rows to probe order before scoring. Chance uses 20
  independent relabellings of each fitted frame at each requested K.
- The identical-site control uses both path lengths. Its stronger coupling puts the first depth-varying
  product above the first 24 image-only modes. Its `t*` rank is measured and checked against the product
  spectrum for each network and chain length.

## Recorded run

Run `ends-20261210` used `cm-cifar-coherent:/analysis/ends/ends-20261210/`.

| Modal call | ID | Coordinator wall time |
|---|---|---:|
| A100 walk extraction | `fc-01M9HH5HXP07N7FTVFFXQBQG9B` | 19 s |
| ResNet-56 seed 0 CPU pilot | `fc-01M9HHDQRWEFE2XDT3PTQNHXMT` | 360 s |
| Other five CPU units | `fc-01M9HHHCB50DWBJ188KKT4KF0A` | 237 s |
| ResNet-20 seed 1 CPU retry | `fc-01M9HHS7D0Y96GA87QTDJ9T993` | 82 s |

Wall time from extraction launch to the last CPU result was about 12 minutes, including a Modal preemption,
overlap between the CPU calls and the reproduction investigation. Successful workers and coordinators account
for about $0.09 at the published rates. The interrupted attempts bring the conservative compute estimate to
about $0.11. The estimate charges each requested vCPU at the physical-core rate. [Modal pricing](https://modal.com/pricing)

The first ResNet-20 seed 1 attempt stopped at the reproduction gate. Its three-dimensional logits neighbour
agreement against the 16-bit archive was 99.88%, below the initial 99.9% gate. The squared rotation residual was
`4.1e-10`, and the comparison to the 8-bit viewer agreed with the archive-to-viewer rounding baseline. The
retry verified that each 16-bit code differed by at most one quantisation step after signing the modes, and
retained the eigenspectrum and geometry checks. The local audit repeats the code check for every network.

The local artifact audit passed for all six networks, and all nine `test_spacetime.py` tests passed. The output
directory contains 77.7 MB, including the consolidated scalar summary and per-image agreement arrays.
