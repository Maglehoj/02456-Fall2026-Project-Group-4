#!/usr/bin/env bash
# run the same model many times with different settings, using hydra's multirun
# training seed comes from conf/config.yaml (42); override with seed=42,1,2 to repeat runs
set -euo pipefail

usage() {
    echo "Usage: sweep.sh <sweep-name> <task> <model> <override=a,b> [more overrides...]" >&2
    echo "  e.g.   sweep.sh bs regression morgan_mlp train.batch_size=32,64 model.readout_lr=1e-3,1e-4" >&2
    echo "         comma lists multiply out, so 2 x 2 is 4 runs" >&2
    echo "  task:  regression | classification" >&2
    echo "  model: atom_jepa | morgan_mlp | rdkit_mlp | morgan_rdkit_mlp | morgan_rdkit_lgbm" >&2
    exit 1
}

[ $# -ge 4 ] || usage
name="$1"; task="$2"; model="$3"; shift 3

case "$task" in regression|classification) ;; *) echo "Invalid task: $task" >&2; usage;; esac

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo/z_starter_code"

[ -f "conf/model/$model.yaml" ] || { echo "Unknown model: $model" >&2; usage; }
for split in train val test; do
    [ -f "data/$task/$split.csv" ] || {
        echo "Missing data/$task/$split.csv - run prepare_data.py first" >&2; exit 1; }
done

# use the project venv, so this works even if you forgot to activate it
python="python"
[ -x .venv/bin/python ] && python=".venv/bin/python"

sweep_dir="runs/sweeps/$task/$model/$name"
echo "Sweeping $model on $task -> $sweep_dir"

# single quotes on subdir so bash leaves it alone and hydra fills it in
"$python" finetune.py -m \
    task="$task" model="$model" device="${DEVICE:-cpu}" \
    hydra.sweep.dir="$sweep_dir" hydra.sweep.subdir='${hydra.job.num}' \
    "$@"

echo
echo "Done. Compare the runs with:"
echo "  python scripts/collect.py z_starter_code/$sweep_dir"
