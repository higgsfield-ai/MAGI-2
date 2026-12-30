#!/usr/bin/env bash
# Generate a batch on one H100, the experts streamed from host memory (configs/magi2.json).
#
#   bash scripts/run_1gpu.sh
#   RESOLUTION=540p FPS=12.5 bash scripts/run_1gpu.sh
#   SAMPLES=my_samples.json OUTPUT_DIR=output/mine bash scripts/run_1gpu.sh --all-steps
#
# Clips that exist are skipped, so an interrupted batch goes on where it stopped. What stays on the GPU is planned for
# the longest clip of a run: the clips of up to SPLIT seconds run first, the longer ones after them, on their own.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

OUTPUT_DIR=${OUTPUT_DIR:-output/demo_1gpu}
SEED=${SEED:-42}
SAMPLES=${SAMPLES:-assets/demo_samples.json}
RESOLUTION=${RESOLUTION:-720p}
FPS=${FPS:-25}
SPLIT=${SPLIT:-10}
PYTHON=${PYTHON:-python}

export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}

mkdir -p "$OUTPUT_DIR"
for part in short long; do
    # Samples without a name are called after their place in the whole batch, as entry.py does.
    "$PYTHON" - "$SAMPLES" "$SPLIT" "$part" "$OUTPUT_DIR/$part.json" <<'PY'
import json, sys
samples, split, part, target = sys.argv[1:]
named = [{"name": f"sample_{i:03d}", **s} for i, s in enumerate(json.load(open(samples)))]
chosen = [s for s in named if (s.get("seconds", 10) <= float(split)) == (part == "short")]
json.dump(sorted(chosen, key=lambda s: s.get("seconds", 10)), open(target, "w"), indent=1)
PY
    [ "$(tr -d '[:space:]' < "$OUTPUT_DIR/$part.json")" = "[]" ] && continue
    echo "[1gpu] $(date '+%F %T') $part clips, $RESOLUTION, $FPS fps -> $OUTPUT_DIR"
    "$PYTHON" inference/pipeline/entry.py --skip-existing \
        --resolution "$RESOLUTION" --fps "$FPS" --seed "$SEED" --samples "$OUTPUT_DIR/$part.json" \
        --output "$OUTPUT_DIR" "$@"
done
echo "[1gpu] $(date '+%F %T') done"
