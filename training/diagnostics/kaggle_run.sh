#!/usr/bin/env bash
# Push a diagnostics notebook to Kaggle, run it on GPU T4 x2, wait for the end, then download the executed notebook
# (with outputs) and everything it wrote in /kaggle/working into results/<task>/kaggle_<UTC time>/.
#
#   training/diagnostics/kaggle_run.sh [notebook] [slug]
#   defaults: T14_step_memory_diag.ipynb  t14-step-memory-diag
#
# Needs: the Kaggle CLI (`kaggle`, or set KAGGLE=/path/to/kaggle) and an API token (~/.kaggle/kaggle.json, or the
# folder in KAGGLE_CONFIG_DIR, or KAGGLE_USERNAME + KAGGLE_KEY). The notebook clones REPO_BRANCH from GitHub: push the branch first.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$(cd "$HERE/../.." && pwd)"
NB="${1:-T14_step_memory_diag.ipynb}"; SLUG="${2:-t14-step-memory-diag}"
KAGGLE="${KAGGLE:-kaggle}"
ACCEL="${ACCEL:-NvidiaTeslaT4}"          # 'NvidiaTeslaT4' = GPU T4 x2 (kaggle kernels push --help)
POLL_S="${POLL_S:-300}"                  # status check every 5 min
TASK="$(echo "$NB" | grep -oE '^T[0-9]+' || echo misc)"

USER_NAME="${KAGGLE_USERNAME:-$(python3 -c 'import json,os;print(json.load(open(os.path.join(os.environ.get("KAGGLE_CONFIG_DIR",os.path.expanduser("~/.kaggle")),"kaggle.json")))["username"])' 2>/dev/null || true)}"
[ -n "$USER_NAME" ] || { echo "kaggle_run: no Kaggle username (set KAGGLE_USERNAME or ~/.kaggle/kaggle.json)" >&2; exit 2; }
KID="$USER_NAME/$SLUG"

# local changes are not used by the run (it clones the branch); warn if the branch is not pushed
if [ -n "$(git -C "$ROOT" log '@{u}..' --oneline 2>/dev/null)" ]; then
  echo "kaggle_run: WARNING: local commits not pushed; the run clones origin's branch, not them" >&2
fi

STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
cp "$HERE/$NB" "$STAGE/"
cat > "$STAGE/kernel-metadata.json" <<META
{"id": "$KID", "title": "$SLUG", "code_file": "$NB", "language": "python", "kernel_type": "notebook",
 "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
META

echo "kaggle_run: push $NB -> $KID (accelerator $ACCEL)"
"$KAGGLE" kernels push -p "$STAGE" --accelerator "$ACCEL"

START=$(date +%s)
while :; do
  sleep "$POLL_S"
  ST="$("$KAGGLE" kernels status "$KID" 2>&1 || true)"
  echo "kaggle_run: $(date -u +%H:%M) +$(( ($(date +%s) - START) / 60 )) min: $ST"
  echo "$ST" | grep -qiE 'complete|error|cancel' && break
done

OUT="$ROOT/results/$TASK/kaggle_$(date -u +%Y%m%d_%H%M)"
mkdir -p "$OUT"
"$KAGGLE" kernels output "$KID" -p "$OUT" -o
echo "kaggle_run: downloaded to $OUT"; ls -la "$OUT"
echo "$ST" | grep -qi complete || { echo "kaggle_run: run did not complete: $ST" >&2; exit 1; }
