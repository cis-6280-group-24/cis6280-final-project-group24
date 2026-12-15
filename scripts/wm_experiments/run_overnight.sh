#!/usr/bin/env bash
# Run manually, preferably inside tmux. Repeating this command resumes the same workflow.
set -euo pipefail
WORKTREE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROJECT="$WORKTREE"
if [[ "$(basename "$(dirname "$WORKTREE")")" == ".worktrees" ]]; then
    PROJECT="$(cd "$WORKTREE/../.." && pwd)"
fi
OUT="$PROJECT/runs/wm-overnight-priority-v1"
mkdir -p "$OUT/logs"
if [[ -n "${TMUX:-}" ]]; then
    tmux set-option -w remain-on-exit on
fi
source "$PROJECT/.venv/bin/activate"
cd "$WORKTREE"
export PYTHONUNBUFFERED=1
LOG="$OUT/logs/driver-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
echo "Overnight workflow output: $OUT"
echo "Driver log: $LOG"
python -m scripts.wm_experiments.overnight --out "$OUT" 2>&1 | tee "$LOG"
