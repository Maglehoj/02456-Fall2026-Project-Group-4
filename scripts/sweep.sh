#!/usr/bin/env bash
# hydra multirun sweep over one model
#   ./scripts/sweep.sh bs-lr regression morgan_mlp train.batch_size=32,64 model.readout_lr=1e-3,1e-4
# comma lists multiply out
set -euo pipefail

usage() {
    echo "Usage: sweep.sh <sweep-name> <task> <model> <override=a,b> [more overrides...]" >&2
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

python="python"
[ -x .venv/bin/python ] && python=".venv/bin/python"   # works unactivated

sweep_dir="runs/sweeps/$task/$model/$name"
echo "Sweeping $model on $task -> $sweep_dir"

# subdir single-quoted: hydra interpolation, not bash
"$python" finetune.py -m \
    task="$task" model="$model" seed=42 device="${DEVICE:-cpu}" \
    hydra.sweep.dir="$sweep_dir" hydra.sweep.subdir='${hydra.job.num}' \
    "$@"

echo
echo "Done. Compare the runs with:"
echo "  python scripts/collect.py z_starter_code/$sweep_dir"
