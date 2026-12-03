# 02456 Project 3: Predicting CYP Inhibition (Group 4)

Everything we need to agree on to not trip over each other. Read once, then use `scripts/`.

- `02456-2026-project-3-cyp.pdf`: the project description. Parts 1-5 required, Part 6 optional.
- `z_starter_code/`: the supervisors' starter code. **All code lives here.** Its own README
  has the install instructions, the model table, and how to add a readout or a model.
- `notebooks/`: `01_data_overview` (Part 1), `02_baseline_exploration` (Part 2).
- `results/`: committed run results, so we can all see each other's numbers (see below).
- `scripts/`: `sweep.sh` to run experiments, `collect.py` to compare them, `save_run.sh` to share them.
- [Leaderboard](https://khelverskovp.github.io/dtu-cyp-leaderboard/)

**What we hand in is a report.** The project description asks us to document methods,
experiments and results there, with one consolidated test-set comparison table for Part 5. The
notebooks and `results/` are working material that feed it, not the submission. Nobody has
checked the required format or page limit on DTU Learn yet.

## Getting started

Verified end to end on an Apple Silicon Mac, Python 3.12. Roughly 15 minutes, most of it waiting.

```bash
cd z_starter_code
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install torch==2.6.0            # hpc: use the --index-url .../cu124 line
python -m pip install -r requirements.txt
python -m pip install -r ../requirements-analysis.txt
python -m ipykernel install --user --name cyp --display-name "Python (CYP project)"
```

On a **Mac** install plain `torch==2.6.0`; the README's `--index-url .../cu124` wheel is
CUDA-only and does not exist for macOS. The kernel registration matters: without it Jupyter
falls back to a system Python that has none of these packages, and every notebook fails on the
first import.

Then prepare the data and check it:

```bash
python prepare_data.py --out data --workers 8 --seed 42     # ~10 min, writes 28 mb
python finetune.py model=morgan_mlp task=regression train.epochs=2 device=cpu   # ~15 s
```

`data/manifest.json` should show `"failed_conformers": 2`; two molecules have impossible
stereochemistry, documented upstream. Expect 4,905 regression and 4,820 classification
molecules, split 70/15/15.

You do **not** need the HPC for Parts 1 and 2; a 3-epoch baseline run takes 15 seconds on a
laptop, so sweeping locally beats queueing. You **do** need it for Parts 3 and 4. Set up HPC
access early anyway: the VPN, MFA, SSH key and first-login chain is a day's work if it goes
badly, and you don't want to hit it while blocked.

## Running experiments

```bash
# sweep: comma lists multiply out, 3 x 2 = 6 runs
./scripts/sweep.sh arch regression morgan_mlp readout.hidden_dim=256,512,1024 readout.num_layers=2,3

# compare: varying knobs only, best first, validation only
python scripts/collect.py z_starter_code/runs/sweeps/regression/morgan_mlp/arch

# share the chosen one
./scripts/save_run.sh z_starter_code/runs/sweeps/regression/morgan_mlp/arch/4 "part2 final"
```

`collect.py` hides test scores unless you pass `--test`. That is deliberate: `finetune.py`
evaluates the test split at the end of *every* run, so the numbers are sitting there whether or
not you should be looking at them. Use `--test` only when filling in the Part 5 table.

On the HPC, `DEVICE=cuda ./scripts/sweep.sh ...`.

## Ground rules

These are the ones that quietly void results if someone breaks them.

- **Seed 42, always.** Never re-run `prepare_data.py` with different settings. The leaderboard
  scores against this exact test split.
- **Verify we're on the same data.** Every run writes a `split_sha256` block into `config.json`.
  Compare yours against someone else's once, at the start. `rdkit` is pinned only as `>=`, so
  different machines *could* resolve different versions and produce different splits.
- **Select on validation, never on test.** Choose configs, hyperparameters and epochs by
  validation score. Test is for the final Part 5 table only, and leaderboard feedback must not
  steer tuning.
- **Don't commit `data/` or `runs/`.** Already gitignored. Results go in `results/` instead.

## Sharing results

`runs/` is gitignored and, on the HPC, sits in your personal `$BLACKHOLE`, which gets wiped at
service windows and deleted at the end of January 2027. So results do not reach the rest of the
group, and are not safe where they land.

After any run worth keeping:

```bash
./scripts/save_run.sh z_starter_code/runs/regression/morgan_mlp/2026-11-08_14-22-01 "lr1e-3 bs64"
```

That copies the metrics and config JSON into `results/<task>/<model>/<timestamp>_<who>_<label>/`.
Small files only, no checkpoints and no predictions. Commit and push it.

Doing this consistently means Part 5's comparison table can be built from `results/` directly,
from the metrics actually recorded, rather than reconstructed from memory at the deadline.

## Avoiding merge conflicts

Everything in the starter code is one-file-per-thing **except** two registries:

- `models/__init__.py`: the `MODELS` dict
- `models/readouts.py`: the `READOUTS` dict

If two of us add a model or head in the same week, those conflict. So: put each new model in its
own `models/<name>.py` with its own `conf/model/<name>.yaml`, keep the registry change to a single
line, and push it early instead of sitting on a branch.

## Pulling supervisor updates

The starter code is a real remote, merged into a subfolder. To get their updates:

```bash
git merge -X subtree=z_starter_code upstream/main
```

A plain `git pull upstream main` puts their files in the repo root instead. lazygit can't pass
`-X subtree`, so run this one in a terminal.

## Who does what

| Part | Owner | Notes |
|---|---|---|
| 1, setup and data | Maglehoj | everyone still installs on their own machine |
| 2, baseline | Maglehoj | pick one of four; laptop is enough |
| 3, Atom-JEPA | Andreas(Thoradur) Oscar(oscarsvenstrup) | Andreas did readout architechture Oscar did Freezing strategies  Both on combining freeze and skipMLP|
| 4, second foundation model | _unclaimed_ | check checkpoint, deps and compute cost *before* committing |
| 5, final comparison table | _unclaimed_ | owns `results/` |
| 6, ensemble (optional) | none | only if time |

Oscar, Andreas and Ashwath: claim 3, 3 and 4 by editing this table. Part 3 wants two people
working independently, and whoever takes Part 4 should start the model-selection research now,
since it gates everything downstream.

Part 3 carries the most grading weight: rationale, depth of investigation, and quality of the
controlled comparisons. Two routine changes combined (e.g. weight decay + freezing) is explicitly
called insufficient.

## Leaderboard

Optional, doesn't affect the grade. One team name for all submissions, one submission per task
per day. Nominate one person to submit so we don't burn the daily slot twice.
