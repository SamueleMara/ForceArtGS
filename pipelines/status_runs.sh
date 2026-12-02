#!/usr/bin/env bash
# One-shot status of the running jobs: tmux sessions, live processes, GPU, and the last lines of every run log.
#   bash pipelines/status_runs.sh [N_LINES]
N="${1:-3}"
SSD="/media/samuelemara/Extreme SSD/Samuele"
echo "== $(date '+%F %T')"
echo "== tmux"; tmux ls 2>&1
echo "== processes"
ps -eo pid,etime,cmd | grep -E "suspend_resilient|joint_aware_reconstruction|ns-train|ns-export|joint_discovery|forceartgs_g9.cli" \
  | grep -v grep | sed -E 's/--scene [^ ]+ //' | cut -c1-140
echo "== gpu"; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
show() { [[ -f "$1" ]] && { echo "-- $(basename "$1")"; tail -n "$N" "$1" | cut -c1-220; } || echo "-- $(basename "$1"): not started"; }
echo "== q(t) extension (joint frozen)"; show "$SSD/results_26_11_26/joint_states_extended/extend_joint_states.log"
echo "== rest-to-rest parameter estimation"; show "$SSD/results_26_11_26/rest_to_rest_compare/g9_rest_to_rest_compare_batch.log"
echo "== joint-aware reconstructions (dog / drawer)"
for f in "$SSD/results_25_11_26/forceartgs_joint_aware/"*.full.log; do show "$f"; done
