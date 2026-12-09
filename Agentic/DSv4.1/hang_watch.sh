#!/usr/bin/env bash
# Stop an SGLang DEP8 lane whose schedulers stopped logging. Run inside the SGLang container next to the recipe.
# usage: RESULT_DIR=<dir> [BACKEND_PORT=6768] [STALL=300] bash hang_watch.sh
# Once the server has logged a scheduler line, if no "DPn TPn" line appears for STALL seconds while the server is up
# and the client's measured phase is still running, it dumps every scheduler (py-spy native stacks, GPU use, and the
# kernel each GPU runs from rocgdb), writes $RESULT_DIR/HANG and stops the lane, so a sweep moves on to the next point.
# Two hang kinds seen on DEP8 (c512_opt_summary.md): HiCache write_back waits that form a cycle across ranks, and all
# ranks stuck on the GPU with MegaMoE spinning for a peer.
set -u
RESULT_DIR=${RESULT_DIR:?RESULT_DIR}; STALL=${STALL:-300}
BACKEND_PORT=${BACKEND_PORT:-6768}
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=$RESULT_DIR/server.log
log() { echo "$(date -Is) $*"; }
until grep -qE "DP[0-9]+ TP[0-9]+ .*(Decode|Prefill) batch" "$LOG" 2>/dev/null; do sleep 30; done
log "watching $LOG (stall $STALL s)"
while ss -ltn | grep -q ":$BACKEND_PORT "; do
  # Once the measured phase is over the schedulers go idle and stop logging: not a hang.
  if grep -qE "Phase profiling \(profiling\) (sending )?complete|All requests have completed" "$RESULT_DIR/benchmark.log" 2>/dev/null; then
    log "measured phase complete, stop watching"; break
  fi
  last=$(grep -E "DP[0-9]+ TP[0-9]+ .*(Decode|Prefill) batch" "$LOG" | tail -1 | grep -oE "^\[[0-9-]+ [0-9:]+" | tr -d '[')
  age=$(( $(date +%s) - $(date -d "$last" +%s) ))
  if [ "$age" -gt "$STALL" ]; then
    log "no scheduler line for $age s (last $last): dumping and stopping the lane"
    # GPU use 100% on every rank: kernels spinning on peers (a collective deadlock); 0%: waiting on the host or a copy.
    for _ in 1 2 3; do
      echo "$(date -Is) GPU use%: $(rocm-smi --showuse 2>/dev/null | grep -oE "GPU use \(%\): [0-9]+" | awk '{print $NF}' | tr '\n' ' ')"
      sleep 2
    done > "$RESULT_DIR/hang_gpu_use.txt" 2>&1
    for p in $(ps -eo pid=,stat=,args= | awk '$2 !~ /Z/ && $3 ~ /sglang::scheduler_DP/ {print $1}'); do
      echo "== $p $(cat /proc/$p/comm)"; timeout 30 py-spy dump --pid "$p" --native 2>&1 | head -45
    done > "$RESULT_DIR/hang_pyspy.txt" 2>&1
    # Which kernel each GPU is running: MegaMoE on 7 ranks and something else on one names the rank that left.
    for p in $(ps -eo pid=,stat=,args= | awk '$2 !~ /Z/ && $3 ~ /sglang::scheduler_DP/ {print $1}'); do
      echo "== $p $(cat /proc/$p/comm)"
      timeout 90 rocgdb -p "$p" -batch -ex "info agents" -ex "info queues" -ex "info dispatches" 2>&1 | grep -vE "^\[(New (Thread|LWP)|Thread )" | head -200
    done > "$RESULT_DIR/hang_gpu_dispatch.txt" 2>&1
    echo "HANG $last" > "$RESULT_DIR/HANG"
    bash "$HERE/kill_sglang.sh"
    break
  fi
  sleep 30
done
log "done"
