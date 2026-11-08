#!/usr/bin/env bash
# Copy the small, durable parts of a finetune run into results/ so the whole group can see them.
#
#   ./scripts/save_run.sh z_starter_code/runs/regression/morgan_mlp/2026-11-08_14-22-01 "lr1e-3 bs64"
#
# Checkpoints and predictions are deliberately left behind: results/ is committed to git, and
# runs/ on the HPC sits in $BLACKHOLE, which gets wiped. What we keep is the record of which
# configuration produced which number.
set -euo pipefail

run="${1:?Usage: save_run.sh <run directory> [label]}"
label="${2:-}"

[ -d "$run" ] || { echo "No such run directory: $run" >&2; exit 1; }
[ -f "$run/config.json" ] || { echo "Not a finetune run (no config.json): $run" >&2; exit 1; }

repo="$(cd "$(dirname "$0")/.." && pwd)"

# Hydra writes runs/<task>/<model>/<timestamp>, so the path tells us task and model.
abs="$(cd "$run" && pwd)"
timestamp="$(basename "$abs")"
model="$(basename "$(dirname "$abs")")"
task="$(basename "$(dirname "$(dirname "$abs")")")"

slug() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -cs '[:alnum:]' '-' | sed 's/^-//;s/-$//'; }

who="$(slug "$(git -C "$repo" config user.name || echo "${USER:-unknown}")")"
name="$timestamp${who:+_$who}"
[ -n "$label" ] && name="${name}_$(slug "$label")"

dest="$repo/results/$task/$model/$name"
mkdir -p "$dest"

# history.jsonl only exists for the torch models; best_iterations.json only for LightGBM.
copied=0
for f in config.json validation_metrics.json test_metrics.json baseline_metrics.json \
         history.jsonl best_iterations.json; do
    if [ -f "$run/$f" ]; then
        cp "$run/$f" "$dest/"
        copied=$((copied + 1))
    fi
done

echo "Saved $copied file(s) to ${dest#"$repo"/}"
echo "Now: git add results && git commit -m 'Results: $task/$model' && git push"
