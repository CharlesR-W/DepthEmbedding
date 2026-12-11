# What the stem and logits recover

For each of six CIFAR-10 ResNets, we fitted the viewer's full-depth embedding and a new embedding coupled only
at the stem and logits. At each end, we counted how many of an image's 15 nearest neighbours the two fits shared
in eight dimensions. On average the two-site fit recovered **39.2% at the stem** and **59.3% at the logits**.
Logits agreement ranged from 46.9–47.5% for ResNet-56 to 72.5–73.9% for ResNet-20.

| Comparison at K=8 | First-site agreement | Logits agreement |
|---|---:|---:|
| Stem and logits at their own balance coupling | 39.2% | 59.3% |
| Full length and coupling, interior replaced by copies of the ends | 39.1% | 58.2% |
| Stem and logits at the full chain's per-link coupling | 6.1% | 42.2% |
| Stem and logits at the full chain's cheapest depth-only energy | 40.9% | 60.3% |
| Stem and logits fitted independently | 33.9% | 50.3% |
| Broken stem–logits correspondence | 35.7% | 56.7% |
| Full-depth fit of another seed | 47.6% | 15.4% |
| Pixels and logits at their own balance coupling | 12.6% | 56.5% |

The rows with stems use the native full chain as reference. The pixels row uses the full chain with pixels
prepended. The broken-correspondence row averages five permutations per network. The other-seed row counts
one pair per architecture. The other rows average six networks.

Replacing the interior walks was enough to produce nearly the same loss of agreement as shortening the chain,
even at the original length and coupling. The choice of coupling also matters on the short chain. Giving its
single link the full chain's per-link strength sharply reduced agreement. Matching the cheapest depth-only
energy moved it back near the two-site balance rule. Across the five tested multiples of that rule, choosing the
best fit separately at each end raised the mean agreement to 39.5% at the stem and 59.5% at the logits. Those
maxima were selected on the same probe. Keeping six evenly spaced sites improved agreement over keeping two
at both ends of all six networks.

When pixels were the first site, their independent map shared 15.5% of its neighbours with the full pixel map,
and the two-site fit shared 12.6%. Its logits result was close to the native two-site fit. The logits remained
similarly class-pure in the native full and two-site fits, at 88.6% and 88.3%, despite the changes in individual
neighbours.

## Controls and sensitivity

- **Viewer reproduction passed for all six.** At K=8, agreement with the archived 16-bit frames was at least
  99.93% at both ends. Agreement with the actual 8-bit assets was 96.8–98.1% at the stem and 90.1–93.1% at the
  logits. Direct archive-to-viewer comparisons reproduced that loss from rounding. Even at K=3, where rounding
  reduced logits agreement to 81.3–84.9%, the new and archived 16-bit end frames agreed on at least 99.88% of
  neighbours.
- **Identical sites passed.** At the stronger coupling, both chain lengths recovered the stem's eight-dimensional
  image subspace with overlap 1 to solver tolerance. At the balance coupling, the eight modes contained five
  image directions for every network and both chain lengths. The measured product spectra agreed with their
  analytic values within `9.6e-14`.
- **Chance passed.** Randomly relabelled frames averaged 0.752% agreement at K=8, against the exact 0.7504% from
  `15/1999`.
- **Breaking the match moved agreement toward the independent fits at K=8.** The broken stem fit was 1.7
  percentage points above the independent stem fit. The broken logits fit stayed 6.4 points above independent
  logits and only 2.6 points below the correctly matched fit. At K=16, the broken and matched logits fits
  agreed with full at almost the same rate, 64.8% and 65.0%, versus 40.8% for logits alone. The independent
  fits and the permuted joint fits thus provide different baselines.
- **Cutoff sensitivity.** The native two-site stem/logits means were 19.4%/47.2% at K=3 and 39.8%/65.0% at K=16.
  No K=8 cutoff crossed the near-tie threshold. The five flagged comparisons at other cutoffs include
  completed-band scores. The largest change outside the identical-site controls was from 6.8% to 10.7% at the
  ResNet-20 seed 0 pixel end when the K=3 replacement comparison was extended to four modes.

The table uses the unquantised fitted modes. The complete scalar results, end frames and per-image neighbour
counts are in `data/ends/`.
