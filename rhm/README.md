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
| `20261214-142927` | `cfg_main.json`: replication grid (six grammars × P × three seeds), two more time-axis seeds, P-axis end points, L = 4 network (trained, not analysed) | ≈ $2.30 (2.6 container-hours) | finished, 142 networks, 0 failed |
| `20261214-143633` | `cfg_fcn_pilot.json`: fully-connected network, depth 6, at five P (app `crw-depth-rhm-b`) | ≈ $0.15 | finished, 0 failed |
| `20261214-143634` | `cfg_avg.json`: averaged-operator baseline on the saved checkpoints of the CNN runs, 83 units, written to `an_avg/` (app `crw-depth-rhm-b`) | ≈ $0.70 (0.8 container-hours) | finished, 0 failed |
| `20261214-145915` | `cfg_fcn.json`: fully-connected network, depth 6, P = 65,536: time axis for seed 0, end of training for seeds 1 and 2 (app `crw-depth-rhm-b`) | ≈ $2.00 (2.3 container-hours; the seed-0 settings sweep alone took 54 min) | finished, 17 analysis units, 0 failed |

Modal app and Volume: `crw-depth-rhm`.
