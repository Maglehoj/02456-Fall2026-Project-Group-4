#!/usr/bin/env bash
# copy a run's metrics and config into results/ so the group can see them, no checkpoints
set -euo pipefail

run="${1:?Usage: save_run.sh <run directory> [label]}"
label="${2:-}"

[ -d "$run" ] || { echo "No such run directory: $run" >&2; exit 1; }
[ -f "$run/config.json" ] || { echo "Not a finetune run (no config.json): $run" >&2; exit 1; }

repo="$(cd "$(dirname "$0")/.." && pwd)"
abs="$(cd "$run" && pwd)"

python="python3"
[ -x "$repo/z_starter_code/.venv/bin/python" ] && python="$repo/z_starter_code/.venv/bin/python"

# read task and model from config.json, since sweep runs sit a folder deeper than normal ones
info="$("$python" -c '
import json, sys
try:
    c = json.load(open(sys.argv[1]))
    m = c.get("model") or {}
    print(c.get("task", ""), m.get("name", "") if isinstance(m, dict) else "")
except Exception:
    pass' "$abs/config.json" 2>/dev/null || true)"
read -r task model <<<"$info" || true
[ -n "${task:-}" ] && [ -n "${model:-}" ] || {
    echo "Could not read task and model from $run/config.json" >&2; exit 1; }

slug() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -cs '[:alnum:]' '-' | sed 's/^-//;s/-$//'; }

# a sweep run is just numbered 0, 1, 2..., so put the sweep name in front of it
timestamp="$(basename "$abs")"
case "$timestamp" in
    *[!0-9]*) ;;
    *) timestamp="$(basename "$(dirname "$abs")")-$timestamp" ;;
esac

who="$(slug "$(git -C "$repo" config user.name || echo "${USER:-unknown}")")"
name="$timestamp${who:+_$who}"
[ -n "$label" ] && name="${name}_$(slug "$label")"

dest="$repo/results/$task/$model/$name"
mkdir -p "$dest"

# history.jsonl only exists for the torch models, best_iterations.json only for lightgbm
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
