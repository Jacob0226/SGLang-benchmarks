#!/usr/bin/env bash
# GLM-5.3-Flash AgentX recipe for MI355X / SGLang with the checkpoint's
# built-in nextn (MTP) head. One recipe serves both the Quark MXFP4 and the
# block-FP8 checkpoint: it passes no --quantization, so the checkpoint's
# quantization_config decides.
#
# The MI355X sibling of recipe_glm53flash_fp4_b200_sglang_mtp.sh, kept as a
# separate file the way upstream keeps glm5.2_fp4_b200_sglang_mtp.sh and
# glm5.2_fp4_mi355x_sglang_mtp.sh apart. Structure, env contract and every
# agentic-specific choice (radix cache on, extra_buffer, 2xCONC running
# requests, metrics) are the B200 recipe's; only the backend flags differ, and
# those come from the validated ROCm launch in GLM53-Flash-ROCm-PrStack_Repro.md:
#   modelopt_fp4       -> Quark MXFP4, auto-detected from quantization_config
#   DSA trtllm         -> tilelang
#   flashinfer_trtllm  -> aiter MoE
# That launch disables radix cache because it is a fixed-length test; here it
# stays on, since cross-turn prefix reuse is what the agentic scenario measures.
#
# Driven by ix_agentx_glm53flash.sh --platform mi355x, which supplies the CI
# env; it is not meant to be run standalone.
#
# Architecture facts that drive the settings below (config.json):
#   45 layers, hybrid: 11 DeepSeek-sparse-attention (MLA+DSA) layers at
#   [3,7,...,43] and 34 KDA linear-attention layers. kv_lora_rank 512,
#   qk_rope_head_dim 0, index_topk 2048, num_nextn_predict_layers 1,
#   max_position_embeddings 1048576.
# Only 11 layers hold per-token KV, so even at bf16 the KV pool is not what an
# agentic working set runs out of on a 288 GB part, and HiCache is OFF by
# default. The 34 KDA layers carry recurrent state, so prefix caching needs the
# hybrid-mamba radix path: extra_buffer requires linear_attn_backend=triton,
# which is SGLang's default on ROCm. The strategy is pinned below so a backend
# change fails extra_buffer's validation at startup instead of auto-resolving
# to no_buffer (page_size 1, which DSA's forced page_size 64 rejects).

set -eo pipefail
set -x

source "${INFMAX_CONTAINER_WORKSPACE:?INFMAX_CONTAINER_WORKSPACE must point at the InferenceX checkout}/benchmarks/benchmark_lib.sh"

check_env_vars MODEL MODEL_PATH TP EP_SIZE CONC PORT RESULT_DIR DURATION
check_env_vars KV_OFFLOADING TOTAL_CPU_DRAM_GB DP_ATTENTION EVAL_ONLY
check_env_vars MEM_FRACTION_STATIC CHUNKED_PREFILL_SIZE SPEC_DECODING

[ -d "$MODEL_PATH" ] || { echo "Error: MODEL_PATH=$MODEL_PATH does not exist" >&2; exit 1; }

mkdir -p "$RESULT_DIR"
SERVER_LOG="$RESULT_DIR/server.log"

rocm-smi || true

resolve_trace_source
install_agentic_deps

# ---- HiCache host tier (opt-in) -----------------------------------------
# HICACHE_SIZE is an absolute per-rank GB figure, the same units the GLM-5.2
# MI355X lane settled on after the ratio form proved unstable across boots.
# Unset/0 leaves the whole cache device-resident.
CACHE_ARGS=()
if require_agentic_kv_offload_backend hicache; then
    : "${HICACHE_SIZE:=0}"
    if ! [[ "$HICACHE_SIZE" =~ ^[0-9]+$ ]]; then
        echo "Error: HICACHE_SIZE must be a non-negative integer, got $HICACHE_SIZE" >&2
        exit 1
    fi
    # TOTAL_CPU_DRAM_GB is the aggregate budget for all TP ranks on the node
    # (1199 GB for TP4 on mi355x-amds at dram-utilization 0.80).
    MAX_HICACHE_SIZE=$((TOTAL_CPU_DRAM_GB / TP))
    if [ "$HICACHE_SIZE" -gt "$MAX_HICACHE_SIZE" ]; then
        echo "Error: HICACHE_SIZE=$HICACHE_SIZE GB/rank exceeds the ${TOTAL_CPU_DRAM_GB} GB node budget split over TP=$TP (${MAX_HICACHE_SIZE} GB/rank)" >&2
        exit 1
    fi
    if [ "$HICACHE_SIZE" -le 0 ]; then
        echo "Error: KV_OFFLOADING=dram was requested but HICACHE_SIZE is 0" >&2
        exit 1
    fi
    # The kernel backend gathers many pages per launch; it cannot read the
    # page_first_direct layout, so each backend brings its own layout.
    HICACHE_IO="${HICACHE_IO:-kernel}"
    case "$HICACHE_IO" in
        direct) HICACHE_MEM_LAYOUT=page_first_direct ;;
        kernel) HICACHE_MEM_LAYOUT=page_first ;;
        *) echo "Error: HICACHE_IO must be direct or kernel, got $HICACHE_IO" >&2; exit 1 ;;
    esac
    echo "HiCache CPU tier: ${HICACHE_SIZE} GB/rank, node budget ${TOTAL_CPU_DRAM_GB} GB, write_back / $HICACHE_IO / $HICACHE_MEM_LAYOUT"
    CACHE_ARGS=(
        --enable-hierarchical-cache
        --hicache-write-policy write_back
        --hicache-io-backend "$HICACHE_IO"
        --hicache-mem-layout "$HICACHE_MEM_LAYOUT"
        --hicache-size "$HICACHE_SIZE"
    )
fi

# ---- speculative decoding ------------------------------------------------
# GLM-5.3-Flash ships one nextn layer, so EAGLE drafts off the checkpoint with
# no separate draft model. num-draft-tokens is steps+1 (the verify step covers
# the bonus token).
SPEC_ARGS=()
if [ "$SPEC_DECODING" = "mtp" ]; then
    check_env_vars SPEC_NUM_STEPS SPEC_NUM_DRAFT_TOKENS
    SPEC_ARGS=(
        --speculative-algorithm EAGLE
        --speculative-num-steps "$SPEC_NUM_STEPS"
        --speculative-eagle-topk 1
        --speculative-num-draft-tokens "$SPEC_NUM_DRAFT_TOKENS"
    )
fi

# Acceptance policy: see the B200 recipe. Both chips simulate the same local
# golden AL by default. Simulation skips ROCm's automatic rejection sampling.
if [ "${EVAL_ONLY}" != "true" ] && [ "${ACC_MODE:-real}" = "golden" ]; then
    check_env_vars GOLDEN_AL
    export SGLANG_SIMULATE_ACC_LEN="$GOLDEN_AL"
    export SGLANG_SIMULATE_ACC_METHOD=match-expected
    export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi

# ---- parallelism and scheduling -----------------------------------------
PARALLEL_ARGS=(--tp "$TP" --ep-size "$EP_SIZE")
if [ "$DP_ATTENTION" = "true" ]; then
    echo "Error: DP attention is not wired for this recipe; GLM-5.3-Flash at TP4 is the low-latency arm." >&2
    exit 1
fi
# DCP shards the 11 MLA layers' latent KV by token across the TP group (the
# KDA state is already head-sharded by TP and stays as is), so the same HBM
# holds ~3.7x the tokens. It needs the DSA DCP branch
# (Jacob0226/sglang jacob/glm53-1012-prstack-dcp42618, via --env PYTHONPATH);
# a stock image rejects --dcp-size for the k-pool indexer.
# The headroom keeps HBM outside the torch cache once serving starts: the
# cache otherwise grows into all free HBM and the first Triton load or HIP
# scratch allocation mid-run dies with HSA_STATUS_ERROR_OUT_OF_RESOURCES.
# Non-torch use grows ~5.7 GiB during a DCP4 conc128 run (new prefill GEMM
# shapes and kernels load lazily), so 4 GiB still crashed in warmup; 8 GiB
# ran 3600 s clean with >= 2.3 GiB free.
if [ "${DCP_SIZE:-1}" -gt 1 ]; then
    PARALLEL_ARGS+=(--dcp-size "$DCP_SIZE")
    export SGLANG_SERVING_DEVICE_MEM_HEADROOM_GB="${SGLANG_SERVING_DEVICE_MEM_HEADROOM_GB:-8}"
fi

# AgentX concurrency counts live session trees, not requests: a trajectory can
# fan out to subagents, so the engine must accept more than CONC in flight or
# the client's bursts queue behind an artificial cap.
#
# At conc 64 the device KV pool is the wall (100% full, no HiCache). Cutting
# max-running from 128 to 80 frees the KDA intermediate buffer for KV and,
# together with HiCache 169 and mamba-ratio 0.5, is the measured winner:
# interactivity 2.7 -> 20.6 and 12,349 -> 55,272 tok/s/GPU on a 1200s window.
# Conc 32 peaks at 49% of the pool with 2x and no HiCache, so it stays at 2x.
# At conc 128 running requests peak at ~122, and every slot costs ~207 MB of
# MTP intermediate KDA state per GPU (6 draft positions x 34 layers), so 192
# (39.6 GB) rather than 2x (256, 53 GB).
MAX_RUNNING_REQUESTS=$((2 * CONC))
case "$CONC" in
    64) MAX_RUNNING_REQUESTS=80 ;;
    128) MAX_RUNNING_REQUESTS=192 ;;
esac
[ -n "${MAX_RUNNING_REQUESTS_OVERRIDE:-}" ] && MAX_RUNNING_REQUESTS="$MAX_RUNNING_REQUESTS_OVERRIDE"
[ "$MAX_RUNNING_REQUESTS" -lt 8 ] && MAX_RUNNING_REQUESTS=8

# --cuda-graph-max-bs-decode counts requests; the spec-decode graph runner
# scales by --speculative-num-draft-tokens itself.
#
# The decode graphs must cover max_running_requests. A decode batch wider than
# the largest captured bs runs eager, and on MI355X the eager draft/verify path
# grows the torch cache by ~20 GB until RCCL cannot get kernel scratch (HSA
# OUT_OF_RESOURCES). CUDA_GRAPH_MAX_BS_CAP may only raise the captured size.
CUDA_GRAPH_MAX_BS=$MAX_RUNNING_REQUESTS
if [ -n "${CUDA_GRAPH_MAX_BS_CAP:-}" ]; then
    if [ "$CUDA_GRAPH_MAX_BS_CAP" -lt "$MAX_RUNNING_REQUESTS" ]; then
        echo "Error: --cuda-graph-max-bs $CUDA_GRAPH_MAX_BS_CAP is below max_running_requests $MAX_RUNNING_REQUESTS; wider decode batches would run eager." >&2
        exit 1
    fi
    CUDA_GRAPH_MAX_BS=$CUDA_GRAPH_MAX_BS_CAP
fi

CONTEXT_ARGS=()
if [ -n "${CONTEXT_LENGTH:-}" ]; then
    CONTEXT_ARGS=(--context-length "$CONTEXT_LENGTH")
fi

# Hybrid memory split; see the B200 recipe. Left unset SGLang solves for the
# KDA state pool itself, and the driver greps the resulting pool sizes out of
# server.log after each point.
MAMBA_ARGS=()
[ -n "${MAMBA_FULL_MEMORY_RATIO:-}" ] && MAMBA_ARGS+=(--mamba-full-memory-ratio "$MAMBA_FULL_MEMORY_RATIO")
[ -n "${MAX_MAMBA_CACHE_SIZE:-}" ] && MAMBA_ARGS+=(--max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE")
# KDA state pool in BF16 (SGLang reads FP32 from the checkpoint otherwise): half the
# state traffic per decode and verify step. Measured on the 20261106 image + PR stack,
# P90 interactivity vs FP32: conc 1 / 4 / 8 +3.4% / +8.1% / +5.9% (monokernel),
# conc 32 +3.0%, conc 64 +6.1%. It needs sglang#49036 for the HIP prefill (Triton
# otherwise) and sgl-amd-mono#141 for the monokernel, which turns itself off on a
# BF16 state without it. MAMBA_SSM_DTYPE=float32 for an image that has neither.
MAMBA_ARGS+=(--mamba-ssm-dtype "${MAMBA_SSM_DTYPE:-bfloat16}")

# Where the radix cache keeps KDA state checkpoints. A cached prefix is only
# reusable up to a position that also has a state checkpoint. sglang#49886
# (first in the 20261115 image) added --hybrid-cache-checkpoints-level and
# defaults it to 2: checkpoints only at fork points and request ends, soft cap
# one per path. Level 3 keeps one every prefill chunk and every
# --mamba-track-interval tokens with no cap, which is what every image before
# it did. On this lane level 2 is a regression, measured 2026-11-19 on the
# 20261115 image, conc 8, MTP3, 3600s, no HiCache:
#   level 2: prefix hit 94.47%, 13.39M prefill tokens, TTFT p90 0.688s, P90 int 262.3
#   level 3: prefix hit 96.59%,  8.27M prefill tokens, TTFT p90 0.461s, P90 int 285.1
#   (20261106 image: 96.59%, 8.26M, 0.418s, 293.9)
# The flag is only passed when the server knows it; older images already
# behave like level 3. HYBRID_CACHE_CHECKPOINTS_LEVEL=2 to measure the default.
HYBRID_CKPT_ARGS=()
_launch_help=$(python3 -m sglang.launch_server --help 2>&1 || true)
if grep -q -- "--hybrid-cache-checkpoints-level" <<< "$_launch_help"; then
    HYBRID_CKPT_ARGS=(--hybrid-cache-checkpoints-level "${HYBRID_CACHE_CHECKPOINTS_LEVEL:-3}")
fi

# ReplaySSM MTP verify; see the B200 recipe. On ROCm the KDA verify kernel that
# writes the ring is triton, which extra_buffer already requires here.
REPLAY_ARGS=()
[ "${REPLAYSSM:-0}" = 1 ] && REPLAY_ARGS=(--enable-linear-replayssm-spec)

export PYTHONNOUSERSITE=1
# Agentic warmup dispatches hundreds of long prompts at once; allow up to 15
# minutes of TCP progress before AIPerf calls a connection dead, and keep
# uvicorn's keep-alive longer than an inter-turn idle gap (its 5s default lets
# a pooled socket close exactly as AIPerf reuses it -> ECONNRESET at warmup).
export AIPERF_HTTP_TCP_USER_TIMEOUT=900000
export SGLANG_TIMEOUT_KEEP_ALIVE=900
# The DSA indexer's fp32 MQA-logits scratch sits outside every pool that
# --mem-fraction-static sizes. On ROCm it is budgeted as this fraction of free
# HBM (and capped at aiter's 2 GiB); 0.04 is what the GLM-5.2 MI355X lane runs.
export SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION="${SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION:-0.04}"
# The image bakes in INT8 quick-reduce. InferenceX MODELS.md forbids integer
# quantized all-reduce on new models (including GLM-5.3-Flash), and for SGLang
# ROCm requires an explicit NONE (unset/0 is not enough). QUICK_REDUCE_QUANT
# remains an escape hatch for local A/B only.
export ROCM_QUICK_REDUCE_QUANTIZATION="${QUICK_REDUCE_QUANT:-NONE}"
export AITER_QUICK_REDUCE_QUANTIZATION="${QUICK_REDUCE_QUANT:-NONE}"

# aiter's JIT baton records the builder's pid in the lock file and only breaks
# the lock when that pid is gone. A server killed mid-build leaves the lock
# behind, and every rank of the next boot blocks in file_baton.wait() with the
# GPUs idle. Nothing is building before launch, so any surviving lock is stale.
find "${AITER_JIT_DIR:-/sgl-workspace/aiter/aiter/jit}/build" -maxdepth 1 -name 'lock_*' -delete 2>/dev/null || true

SGLANG_CMD=(
    python3 -m sglang.launch_server
    --model-path "$MODEL_PATH"
    --served-model-name "$MODEL"
    --host 0.0.0.0
    --port "$PORT"
    --trust-remote-code
    "${PARALLEL_ARGS[@]}"
    # No --quantization: Quark MXFP4 (with its block-FP8 attention and MTP
    # exceptions) or block FP8 is resolved from the checkpoint's
    # quantization_config.
    # fp8_e4m3 matches B200. GLM-5.3-Flash needs --dsa-backend triton and an
    # SGLang with the FP8 Triton sparse-MLA gate (glm53-1103-fp8kv-triton);
    # conc 64 vs bfloat16: out/GPU 562 vs 543, interactivity P90 52.8 vs 49.3,
    # GSM8K 97.04%.
    --kv-cache-dtype fp8_e4m3
    # The driver's --dsa-backend; see its MI355X block for why TileLang is the
    # default and what triton / aiter_sparse_mla need.
    --dsa-prefill-backend "${DSA_BACKEND:-tilelang}"
    --dsa-decode-backend "${DSA_BACKEND:-tilelang}"
    --moe-runner-backend aiter
    # Prefix caching across turns is the whole point of the agentic scenario, so
    # unlike the fixed-length sweeps radix cache stays on, and the KDA half of
    # the model needs the ping-pong state donation path to be cacheable at all.
    --mamba-radix-cache-strategy extra_buffer
    # GLM-5.3 keeps GLM-4.7's tool-call format; glm45 leaves calls as raw text.
    --tool-call-parser glm47
    --reasoning-parser glm45
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
    --mem-fraction-static "$MEM_FRACTION_STATIC"
    --max-running-requests "$MAX_RUNNING_REQUESTS"
    --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS"
    # Breakable prefill graphs (B200's default; ROCm defaults to none) cut a
    # small extend on a cached prefix from ~100 to 40-55 ms, since eager it is
    # bound by launching ~1,600 kernels. They only replay with an SGLang whose
    # ROCm prefix gate sees DSA inside the hybrid KDA backend
    # (glm53-1105-bcg-hybrid-dsa); without it they are captured (17.6 GB) and
    # never used. Conc 64 on one node: total/GPU 75,203 vs 73,098, P90
    # interactivity 58.9 vs 54.0; GSM8K 96.44%.
    --cuda-graph-backend-prefill breakable
    # Graphs only up to 2,560 tokens. From ~3K new tokens an eager extend is
    # already GPU-bound (95 ms GPU vs 88 ms CPU at 3,072), so a graph saves
    # nothing there and its bucket padding costs 2-4 ms. Small extends on a
    # cached 100K prefix match the better of graph and eager at every size;
    # conc 64 on one node, run side by side: total/GPU 75,797 vs 75,353, P90
    # interactivity 59.7 vs 59.1. B200 keeps every bucket: capped, its eager
    # 3K-6K extends lose 30-70 ms.
    --cuda-graph-max-bs-prefill 2560
    --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 32}'
    "${CONTEXT_ARGS[@]}"
    "${MAMBA_ARGS[@]}"
    "${HYBRID_CKPT_ARGS[@]}"
    "${SPEC_ARGS[@]}"
    "${REPLAY_ARGS[@]}"
    "${CACHE_ARGS[@]}"
    --watchdog-timeout 1800
    --enable-metrics
)

# Escape hatch for A/B-ing a flag without editing this file; see the B200 recipe.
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

echo "Starting SGLang server for MI355X (GLM-5.3-Flash ${PRECISION:-fp4}, TP${TP}/EP${EP_SIZE}, conc=${CONC})..."
"${SGLANG_CMD[@]}" >> "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "Server PID: $SERVER_PID"

wait_for_server_ready --port "$PORT" --server-log "$SERVER_LOG" --server-pid "$SERVER_PID"
bash "$(dirname "$0")/log_numa_policy.sh" "$SERVER_PID" "$RESULT_DIR/numa_policy.txt" || true

if [ "${EVAL_ONLY}" = "true" ]; then
    export SWEBENCH_AGENT_STEP_LIMIT=150
    run_eval --port "$PORT"
else
    build_replay_cmd "$RESULT_DIR"
    REPLAY_CMD+=" --server-metrics http://localhost:$PORT/metrics"
    run_agentic_replay_and_write_outputs "$RESULT_DIR"
fi
