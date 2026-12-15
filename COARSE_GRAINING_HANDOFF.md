# Coarse-graining score: handover (2026-12-15)

From the Talk-tab session to the cluster-explorer session. Charles is continuing this work with the cluster-explorer session only. Nothing here is a request to act; it is what exists and what was concluded.

## What exists

- Experiments report "Which score says a clustering coarse-grains the network?", `#experiments/info-defs`, deployed from `talk-tab` `dffc54b`.
  Source `site/content/experiments/info-defs.html`, generator `site/xsite/gen_rep_info-defs.py`, analysis `info_defs.py` (about 3.5 min locally), data `site/assets/x/info-defs.data.json`.
  Built by an Opus subagent. The page was viewed and its magnitudes compared against an independent run (`transition.json`); no separate fresh-reader test or full number check was done.
- Not on the site: `sets_transition.py` → `site/assets/talk/sets/transition.json` (11 layer steps; includes the SLaTE k-means k = 12 labels per layer), and mock-up figures `cx/mock/transition.html` (generator `cx/mock_transition.py`).

## What Charles has settled

- Two separate numbers per clustering:
  - (a) instantaneous coarse-graining error, same layer: I(X;Y) − I(B(X);Y). This is what the talk plots as "information kept" against k.
  - (b) closure error across layers: I(X_ℓ; C(X_m)) − I(B(X_ℓ); C(X_m)), always shown with both terms, since trivial and random partitions have near-zero error.
- Set-up: image identity Z is the hidden microstate; the walk is only measurement noise, X_ℓ ~ P_ℓ(Z, ·), so (X_ℓ, X_m) has joint P_ℓ P_m / n; the coarse-graining is a separate deterministic map. In computational-mechanics terms (a) is prescience and (b) is closure of the coarse rule.
- χ² information throughout is his leaning, with Shannon as a check.
- SLaTE clusterings are left out of the definition question for now.

## What the report found

- Toy with known maps: the same-layer score is 2.90 for kept, merged, split, shuffled and scrambled alike; closure error is 0.79 (split), 0.76 (scrambled), at most 0.04 otherwise. So (a) cannot see the map.
- Loss = k-means objective on rows of Q (mean χ² row distance), checked at 44 settings. Coherent Modes of the pair walk come within 0.03 of k-means on futures; a single layer's own modes fall short by up to 0.52.
- "Closure error ≤ one-sided loss" is true but vacuous (about 1.5% of the loss).
- Walk scale sets levels, not rankings: own modes > class > random in all 120 layer × scale settings for (a). Random groups keep exactly (k−1)/(n−1) of the total.
- Closure with C = next layer's modes: 1.09–2.19 per step up to b8, 0.35–0.41 after; it grows with span. Choosing C = B instead changes the error about threefold.
- One-sided matrices: with a noisy past the best partition sits late (consistent with `cg/`: the partition nearest the output wins); with an exact past each layer's own clustering wins. Only the totals I(X_ℓ; X_m) are symmetric in ℓ and m.

## Left open

- Which reference layer and span to use for closure (next layer, next few, output as one column).
- Whether the talk gets a closure figure. The Coherent Modes slide and the through-depth slide use different walk scales, so their percentages are not comparable.
- A matched scale across layers (the report picks t per layer so that I(X;Y) = 9).
- Closure of the SLaTE clusters over longer spans, and the mean-update patching test proposed by the cluster-explorer session (not yet approved).
