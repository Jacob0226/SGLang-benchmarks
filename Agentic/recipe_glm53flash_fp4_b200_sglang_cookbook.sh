#!/usr/bin/env bash
# The SGLang cookbook's tuned TP4 AgentX launch for GLM-5.3-Flash, flag for flag, as a
# reference arm for recipe_glm53flash_fp4_b200_sglang_mtp.sh on the same image. Source:
# docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx at sglang v1.0.0, "Tune B300 TP4 for
# long-context agent traffic" (B300, FP8 weights, AgentX S19 C64). The cookbook has no
# tuned B200 TP4 command; its B200 NVFP4 recipes are TP8 with every scheduling knob at
# default. Departures, all forced by the checkpoint or the harness:
#   --quantization modelopt_fp4      the NVFP4 checkpoint (cookbook's B200 NVFP4 rows)
#   SGLANG_SIMULATE_ACC_LEN          the driver's golden AL instead of the cookbook's 3.5,
#                                    so both arms are pinned to the same acceptance
#   --reasoning/--tool-call-parser   auto, as upstream InferenceX's B200 recipe; AgentX
#                                    replays tool calls and the cookbook command sets none
#   host / port / served name        the driver's
# The driver's per-concurrency memory, ReplaySSM, mamba and HiCache choices are ignored on
# purpose: max-running-requests stays 32 at every concurrency, as in the cookbook's C64 run.
#
# Driven by ix_agentx_glm53flash.sh --platform b200 --hicache-size 0 --recipe <this file>.

set -eo pipefail
set -x

source "${INFMAX_CONTAINER_WORKSPACE:?INFMAX_CONTAINER_WORKSPACE must point at the InferenceX checkout}/benchmarks/benchmark_lib.sh"

check_env_vars MODEL MODEL_PATH TP EP_SIZE CONC PORT RESULT_DIR DURATION SPEC_DECODING
[ -d "$MODEL_PATH" ] || { echo "Error: MODEL_PATH=$MODEL_PATH does not exist" >&2; exit 1; }
if [ "${KV_OFFLOADING:-none}" != none ]; then
    echo "Error: the cookbook reference arm is HBM-only; pass --hicache-size 0" >&2
    exit 1
fi
if [ "$SPEC_DECODING" != mtp ]; then
    echo "Error: the cookbook arm is the MTP 5/1/6 launch" >&2
    exit 1
fi

mkdir -p "$RESULT_DIR"
SERVER_LOG="$RESULT_DIR/server.log"

nvidia-smi

resolve_trace_source
install_agentic_deps

if [ "${EVAL_ONLY:-false}" != "true" ] && [ "${ACC_MODE:-real}" = "golden" ]; then
    check_env_vars GOLDEN_AL
    export SGLANG_SIMULATE_ACC_LEN="$GOLDEN_AL"
    export SGLANG_SIMULATE_ACC_METHOD=match-expected
    export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi

export PYTHONNOUSERSITE=1
export TORCH_CUDA_ARCH_LIST=10.0
export AIPERF_HTTP_TCP_USER_TIMEOUT=900000
export AIPERF_REQUIRED_SERVER_METRIC_PREFIX='sglang:'
export SGLANG_TIMEOUT_KEEP_ALIVE=900

SGLANG_CMD=(
    python3 -m sglang.launch_server
    --model-path "$MODEL_PATH"
    --served-model-name "$MODEL"
    --host 0.0.0.0
    --port "$PORT"
    --trust-remote-code
    --tp-size "$TP"
    --ep-size "$EP_SIZE"
    --quantization modelopt_fp4
    --dsa-prefill-backend trtllm
    --dsa-decode-backend trtllm
    --kv-cache-dtype fp8_e4m3
    --moe-runner-backend flashinfer_trtllm
    --speculative-algorithm EAGLE
    --speculative-num-steps "$SPEC_NUM_STEPS"
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens "$SPEC_NUM_DRAFT_TOKENS"
    --enable-linear-replayssm-spec
    --max-running-requests 32
    --cuda-graph-max-bs-decode 32
    --cuda-graph-backend-prefill breakable
    --cuda-graph-max-bs-prefill 8192
    --mem-fraction-static 0.9
    --prefill-decode-interval 1
    --chunked-prefill-size 16384
    --mamba-max-states-per-path 2
    --mamba-full-memory-ratio 0.5
    --random-seed 316023864
    --weight-loader-prefetch-checkpoints
    --weight-loader-prefetch-num-threads 16
    --reasoning-parser auto
    --tool-call-parser auto
    --watchdog-timeout 3600
    --enable-metrics
    --enable-cache-report
)

if [ -n "${EXTRA_SERVER_ARGS:-}" ]; then
    read -r -a _extra <<< "$EXTRA_SERVER_ARGS"
    SGLANG_CMD+=("${_extra[@]}")
fi

printf '%q ' "${SGLANG_CMD[@]}" | tee "$RESULT_DIR/sglang_command.txt"
printf '\n' | tee -a "$RESULT_DIR/sglang_command.txt"
{
    echo "=== SGLANG_SIMULATE_ACC_* at launch (empty => real verification) ==="
    env | grep -E '^SGLANG_SIMULATE_ACC_' | sort || true
    echo "==================================================================="
} | tee "$SERVER_LOG"

echo "Starting SGLang server for B200 (GLM-5.3-Flash NVFP4 cookbook TP4 AgentX, TP${TP}/EP${EP_SIZE}, conc=${CONC})..."
"${SGLANG_CMD[@]}" >> "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "Server PID: $SERVER_PID"

wait_for_server_ready --port "$PORT" --server-log "$SERVER_LOG" --server-pid "$SERVER_PID"
bash "$(dirname "$0")/log_numa_policy.sh" "$SERVER_PID" "$RESULT_DIR/numa_policy.txt" || true

build_replay_cmd "$RESULT_DIR"
REPLAY_CMD+=" --server-metrics http://localhost:$PORT/metrics"
run_agentic_replay_and_write_outputs "$RESULT_DIR"
