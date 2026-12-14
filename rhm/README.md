# Random Hierarchy Model: planted-structure test of SLaTE

Question, measured quantities and decisions: `SPEC.md`. Paper: `../papers/cagnetta2024_rhm_2307.02129.pdf`;
the authors' code is vendored in `upstream/hierarchy-learning/` and `rhm.py` wraps it.

```bash
uv run --with torch --with numpy --with pytest python -m pytest -q rhm/test_rhm.py
uv run --with modal python rhm/modal_rhm.py deploy
uv run --with modal python rhm/modal_rhm.py launch rhm/cfg_seed0.json   # saves rhm/runs/<id>.json
uv run --with modal python rhm/modal_rhm.py status <id>
uv run --with modal python rhm/modal_rhm.py fetch main rhm/out
uv run --with numpy python rhm/aggregate.py main                         # rhm/out/main/summary.json
uv run --with numpy --with matplotlib python rhm/draft_check.py          # rhm/out/main/draft/check_*.png
```

## Status

| run id | what | spend | status |
|---|---|---|---|
| `20261214-125553` | first pilot, three networks (old checkpoint rule) | < $0.50 | stopped before analysis; superseded |
| `20261214-130432` | seed 0: time axis at P = 4 n_c m^L, two smaller P, L = 4 network; 57 analysis units | ≈ $3.90 (4.5 container-hours) | finished, 0 failed |

Modal app and Volume: `crw-depth-rhm`. Remaining runs (two seeds, replication grid) await agreement on spend.
