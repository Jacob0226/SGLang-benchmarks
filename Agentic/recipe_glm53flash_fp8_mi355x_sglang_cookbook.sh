#!/usr/bin/env bash
# Upstream InferenceX's GLM-5.3-Flash FP8 MI355X launch, flag for flag, as a reference arm
# for our recipe on the same image. Source: SemiAnalysisAI/InferenceX
#   inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3flash/sglang/mi355x-fp8-mtp/agentic.yaml
# (#4720, the SGLang cookbook Low Latency recipe), HBM-only points (c1-c32). Only the
# golden-AL simulation is added, which the InferenceX harness injects for every MTP point.
# The driver's per-concurrency memory, ReplaySSM and HiCache choices are ignored on purpose.
#
# Driven by ix_agentx_glm53flash.sh --precision fp8 --ep 4 --recipe <this file>.

set -eo pipefail
set -x

source "${INFMAX_CONTAINER_WORKSPACE:?INFMAX_CONTAINER_WORKSPACE must point at the InferenceX checkout}/benchmarks/benchmark_lib.sh"

check_env_vars MODEL MODEL_PATH TP EP_SIZE CONC PORT RESULT_DIR DURATION SPEC_DECODING
[ -d "$MODEL_PATH" ] || { echo "Error: MODEL_PATH=$MODEL_PATH does not exist" >&2; exit 1; }
if [ "${KV_OFFLOADING:-none}" != none ]; then
    echo "Error: the cookbook reference arm only covers the HBM-only points" >&2
    exit 1
fi

mkdir -p "$RESULT_DIR"
SERVER_LOG="$RESULT_DIR/server.log"
resolve_trace_source
install_agentic_deps

if [ "${EVAL_ONLY:-false}" != "true" ] && [ "${ACC_MODE:-real}" = "golden" ]; then
    check_env_vars GOLDEN_AL
    export SGLANG_SIMULATE_ACC_LEN="$GOLDEN_AL"
    export SGLANG_SIMULATE_ACC_METHOD=match-expected
    export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi

export PYTHONNOUSERSITE=1
export SGLANG_TIMEOUT_KEEP_ALIVE=900
export SGLANG_USE_AITER=1
export AITER_ONLINE_TUNE=0
export SGLANG_OPT_FUSED_KDA_VERIFY=1
export SGLANG_DSA_FUSE_TOPK=0
export SGLANG_ENABLE_WAR_BARRIER=1
export SGLANG_FORCE_COARSE_WAR_BARRIER=1
export ROCM_QUICK_REDUCE_QUANTIZATION=NONE
export AIPERF_HTTP_TCP_USER_TIMEOUT=900000
export AIPERF_REQUIRED_SERVER_METRIC_PREFIX='sglang:'

find "${AITER_JIT_DIR:-/sgl-workspace/aiter/aiter/jit}/build" -maxdepth 1 -name 'lock_*' -delete 2>/dev/null || true

SGLANG_CMD=(
    python3 -m sglang.launch_server
    --model-path "$MODEL_PATH"
    --served-model-name "$MODEL"
    --host 0.0.0.0
    --port "$PORT"
    --trust-remote-code
    --quantization fp8
    --tp "$TP"
    --ep-size "$EP_SIZE"
    --page-size 256
    --mem-fraction-static 0.82
    --max-running-requests 96
    --cuda-graph-max-bs-decode 96
    --min-free-slots-delay 1
    --chunked-prefill-size 8192
    --max-prefill-tokens 8192
    --prefill-decode-interval 0
    --dsa-prefill-backend tilelang
    --dsa-decode-backend tilelang
    --linear-attn-verify-backend triton
    --kv-cache-dtype fp8_e4m3
    --moe-runner-backend aiter
    --speculative-algorithm EAGLE
    --speculative-num-steps "$SPEC_NUM_STEPS"
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens "$SPEC_NUM_DRAFT_TOKENS"
    --speculative-attention-mode prefill
    --speculative-accept-threshold-single 1.0
    --speculative-accept-threshold-acc 1.0
    --speculative-moe-a2a-backend none
    --mm-feature-transport cpu
    --reasoning-parser auto
    --tool-call-parser auto
    --watchdog-timeout 1800
    --dist-timeout 600
    --enable-metrics
)

printf '%q ' "${SGLANG_CMD[@]}" | tee "$RESULT_DIR/sglang_command.txt"
printf '\n' | tee -a "$RESULT_DIR/sglang_command.txt"
{
    echo "=== SGLANG_SIMULATE_ACC_* at launch (empty => real verification) ==="
    env | grep -E '^SGLANG_SIMULATE_ACC_' | sort || true
    echo "==================================================================="
} | tee "$SERVER_LOG"

echo "Starting SGLang server for MI355X (GLM-5.3-Flash FP8 cookbook, TP${TP}/EP${EP_SIZE}, conc=${CONC})..."
"${SGLANG_CMD[@]}" >> "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
wait_for_server_ready --port "$PORT" --server-log "$SERVER_LOG" --server-pid "$SERVER_PID"
bash "$(dirname "$0")/log_numa_policy.sh" "$SERVER_PID" "$RESULT_DIR/numa_policy.txt" || true

build_replay_cmd "$RESULT_DIR"
REPLAY_CMD+=" --server-metrics http://localhost:$PORT/metrics"
run_agentic_replay_and_write_outputs "$RESULT_DIR"
