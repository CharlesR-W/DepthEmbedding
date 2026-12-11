# Stage-one run, 10 December 2026

The fit and permutation protocol is in [SPEC.md](SPEC.md). [selection.json](selection.json) records the development decision, the input hashes, the exclusions, and the comparator fixed before fresh extraction. [evidence](evidence) contains the worker records and complete-stage manifests in compressed JSON. Each record carries the worker parameters, elapsed seconds, numerical diagnostics and source run name. The through-depth fit arrays and augmented activation Grams are on crw-depth-xp-results under rob/v1 and rob/inputs. No model was trained.

## Rebuild the facts

From the project root:

```bash
for f in rob/evidence/*.json.gz; do
    name=$(basename "$f" .json.gz)
    python -m rob.archive unpack "$name"
done
uv run --with numpy python -m rob.report --id robustness --require-complete
python rob/figures.py --merge
python rob/check_report.py
uv run --with numpy python site/check_fragment.py robustness --strict
```

The report verifies the frozen source hashes. The measurements file gives per-network, per-site and per-arm results, the retained ranks and energies, and the calibration thresholds. The K-comparison family uses 39 synchronized permutations per scheme. A p-value of 0.025 means no sampled permutation reached the observed score.

## Re-run measurements

`rob.design.units` enumerates input, fit, control, comparison and confirmation jobs. `rob.modal_job` deploys the workers, launches a named list of units as a detached coordinator, queries a returned function-call ID, and fetches worker records. Set ROB_APP and ROB_REV to isolate a deployment. The read-only checkpoint volume is cm-cifar-coherent. The output volume also contains the original X1 Grams and top-15 lists. Use a separate output prefix for an independent replay.

Dependencies run in this order: prepare augmented inputs, fit all eligible operators and both halves, prepare QDG partitions, then score fits and split containment. Prepare archived coupling states and the two shuffled controls before their summaries. The empirical decision was locked before the two fresh networks' inputs were prepared. Repeat the locked comparison on both fresh seed networks, including both half fits and independent evaluation images. The raw activation comparisons use a separate balanced 200/200 fit/evaluation split.

QDG uses the [authors' notebook](https://github.com/ejmichaud/quantization-model/blob/4f4f1a20cc37f62ae56d5772a4fed234355b4266/tinystories/spectral_clustering.ipynb). The three TorchDR candidates failed the straight-through numerical criteria. The built-in LBFGS check at perplexity 50 uses `solver=LBFGS` on those units. The seven other affinities completed. The site data continue to use the original operator.

Raw reports use the checkpoint, site and CIFAR test IDs in the source records. Delayed score reads that raced the final full fit were rerun under dev-scores-retry2. dev-raw-retry2 adds the activation QDG comparison. The report selects successful retries by unit key.

The coupling supplement covers seven finite factors and both limits on all seven reference–target pairs. It uses 16-in-42 slice containment and K-independent heat estimates with matched image permutations. The 60 split supplements include both directions of stacked 16-in-16 and 16-in-42 containment, clustering agreement, and free and within-class permutations on common held-out identities. See `coupling_spectra` and `split_nulls` in the exported measurements. The expensive shuffled-link ResNet-56 solve used the preconditioned method in long_chain.py after the first attempt stalled. Its score and numerical residual are in the retry receipts.

The original [pilot estimate](pilot-estimate.json), [supplement estimate](extras-estimate.json) and [Modal cost receipt](receipt.json) document compute. The receipt includes stopped app IDs and the charge reported for each resource at retrieval time. Generated data in the public entry are backed by the archives; [the independent check](check_report.py) also accepts the packed records directly.
