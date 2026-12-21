#!/usr/bin/env bash
# DeepSeek-V4.1-Flash AgentX DEP8 server for MI355X on the image InferenceX already uses for SGLang
# (lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261209: sglang 03f956ead, aiter 09497204 + @cache, FlyDSL 0.5.0,
# sgl-router 0.1.0), with nothing from the DSV4.1 stack: no PYTHONPATH override, no patches, no kernel PRs.
# It is the srt-slurm recipe InferenceX would run, written out as a script: the base of
# dsv41flash/sglang/mi355x-fp4-mtp/agentic.yaml plus a DEP8 override carrying only the config of
# recipe_dsv41flash_mi355x_sglang_dep8.sh that this image supports (PDI per conc, HiCache off, DEP8 + MegaMoE,
# DP envs, platform envs). Started by ix_agentx_dsv41flash.sh with SGLANG_RECIPE pointing here and SGLANG_NO_STACK=1.
# Frontend: the image's sgl-router, session_aware as InferenceX's DEP points; the session header is the client's
# x-correlation-id (InferenceX derives x-smg-routing-key from the same id).
set -eo pipefail

: "${CONC:?CONC}" "${RESULT_DIR:?RESULT_DIR}" "${MODEL_PATH:?MODEL_PATH}"
PORT=${PORT:-6767}
BACKEND_PORT=${BACKEND_PORT:-$((PORT + 1))}
MODEL=deepseek-ai/DeepSeek-V4.1-Flash

case "$CONC" in
  256) DEF_PDI=96 ;;
  384) DEF_PDI=80 ;;
  512) DEF_PDI=48 ;;
  *) DEF_PDI=48; echo "CONC $CONC has no measured PDI; using 48" ;;
esac
PDI=${PDI:-$DEF_PDI}
# This image's SGLang (and main as of 12-21) refuses decoder SWA bounded replay with DP attention + MegaMoE on HIP
# (sglang#54844 lifts it), and its V4.1 model refuses MegaMoE on HIP anyway ("MoE A2A requires CUDA MegaMoE"), so the
# config-only DEP8 is --moe-a2a-backend none (all-gather + aiter fused MoE + reduce-scatter) with bounded replay.
MOE_A2A=${MOE_A2A:-none}
if [ "$MOE_A2A" = megamoe ]; then REPLAY_ARGS=(); else REPLAY_ARGS=(--enable-decoder-swa-bounded-replay); fi

export HIP_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}
unset ROCR_VISIBLE_DEVICES PYTHONPATH SGLANG_SIMULATE_ACC_LEN SGLANG_TORCH_PROFILER_DIR
[ -d /shared_nfs/hf_cache ] && _hf=/shared_nfs/hf_cache || _hf=$HOME/.cache/huggingface
export HF_HOME=${HF_HOME:-$_hf} HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME:-$_hf}/hub}

# ---- base env of agentic.yaml ----------------------------------------------------------------------------------
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 SGLANG_TIMEOUT_KEEP_ALIVE=900
export SGLANG_DEFAULT_THINKING=1 SGLANG_DSV41_REASONING_EFFORT=high
export SGLANG_USE_AITER=1 SGLANG_USE_ROCM700A=0 TRITON_HIP_USE_ASYNC_COPY=0 ROCM_QUICK_REDUCE_QUANTIZATION=INT8
export SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true SGLANG_OPT_HIP_FLYDSL_MXFP8=1 SGLANG_HIP_FP4_INDEXER_ROWGROUP=1
export TORCH_BLAS_PREFER_HIPBLASLT=1 HSA_NO_SCRATCH_RECLAIM=0 GPU_MAX_HW_QUEUES=2
# The harness's golden acceptance (srt_slurm synthetic_acceptance); accuracy runs (GATE=gsm8k) verify for real.
if [ "${GATE_GOLDEN:-0}" = 1 ] || { [ "${ACC_MODE:-golden}" = golden ] && [ -z "${GATE:-}" ]; }; then
  export SGLANG_SIMULATE_ACC_LEN=${GOLDEN_AL:-3.51} SGLANG_SIMULATE_ACC_METHOD=match-expected
  export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi

# ---- DEP8 override env -----------------------------------------------------------------------------------------
export GPU_MAX_HW_QUEUES=5 AITER_BF16_FP8_MOE_BOUND=0
export HSA_ENABLE_SDMA=0 GPU_FORCE_BLIT_COPY_SIZE=1048576
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=1
export SGLANG_DP_USE_GATHERV=1 SGLANG_DP_USE_REDUCE_SCATTER=1 SGLANG_AITER_CAPTURE_COPY_IN=1
export SGLANG_HIP_DP_FUSED_PAD_GATHER=1 SGLANG_HIP_DSV41_MEGA_MHC=1 SGLANG_HIP_DSV41_MEGA_MHC_MAX_ROWS=65536
export SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1 SGLANG_HIP_DP_MASK_PAD_TOPK=1
export SGLANG_HIP_DP_ROUTED_MXFP8_GATHER=1 SGLANG_HIP_DP_ROUTED_MXFP8_GATHER_PREFILL=1
export SGLANG_DSV4_KV_LAYOUT=v41_new SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp8 SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=0
export SGLANG_ENABLE_DP_GATHER_FP8=1 SGLANG_HIP_FP4_INDEXER_OPUS_PREFILL=1
export SGLANG_HIP_SILU_MXFP8_FLYDSL=1 SGLANG_HIP_DSV41_Q_ROPE_QUANT=1 SGLANG_HIP_DSV41_RADIX_TOPK=1
export SGLANG_HIP_DSV41_INDEX_K_PAGE8=1
export SGLANG_ENABLE_MLP_SYNC_METADATA_FILL=1 SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=0
if [ "$MOE_A2A" = megamoe ]; then
  export SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=16384 SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR=1024 SGLANG_AITER_MEGA_RANK_SYNC=1
  export MORI_SHMEM_HEAP_SIZE=15032385536
fi
export SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1
export SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH=1 SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED=1
# Bisecting a start-up hang: UNSET_ENVS drops envs set above, DROP_ARGS drops server flags (no value) below.
for _v in ${UNSET_ENVS:-}; do unset "$_v"; done

# ---- server: base args of agentic.yaml, then the DEP8 override ---------------------------------------------------
# The base's enforce-shared-experts-fusion is left out: the DEP8 shared expert runs per rank (SHARED_EXPERT_TP1).
SERVER_CMD=(
  python3 -m sglang.launch_server
  --model-path "$MODEL_PATH" --served-model-name "$MODEL" --host 0.0.0.0 --port "$BACKEND_PORT" --trust-remote-code
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5
  --fp8-gemm-backend aiter "${REPLAY_ARGS[@]}" --cuda-graph-backend-prefill disabled
  --reasoning-parser auto --tool-call-parser auto --watchdog-timeout 3600 --enable-metrics
  --tokenizer-backend fastokens
  --tensor-parallel-size 8 --ep-size 8 --attn-dp-size 8 --enable-dp-lm-head --moe-a2a-backend "$MOE_A2A"
  --engram-config '{"placement": "cpu", "replication": "per_node", "lookup": "auto"}'
  --enable-prefill-delayer --enable-dp-attention-local-control-broadcast --tokenizer-worker-num 8
  --stream-interval 1 --prefill-delayer-token-usage-low-watermark 0.7 --load-balance-method total_requests
  --mem-fraction-static "${MEM_FRAC:-0.80}" --chunked-prefill-size 131072 --prefill-decode-interval "$PDI"
  --swa-prefix-tails 6144 --max-running-requests "$CONC" --cuda-graph-max-bs-decode 128
  --schedule-policy shortest-prefill-first
)
for _a in ${DROP_ARGS:-}; do
  _kept=(); for _x in "${SERVER_CMD[@]}"; do [ "$_x" = "$_a" ] || _kept+=("$_x"); done; SERVER_CMD=("${_kept[@]}")
done
[ -n "${ADMIN_KEY:-}" ] && SERVER_CMD+=(--admin-api-key "$ADMIN_KEY")
if [ -n "${EXTRA_SERVER_ARGS:-}" ]; then
  read -r -a _extra <<< "$EXTRA_SERVER_ARGS"
  SERVER_CMD+=("${_extra[@]}")
fi
ROUTER_CMD=(
  sgl-router --model-id "$MODEL" --tokenizer-path "$MODEL_PATH/tokenizer.json"
  --worker-urls "http://localhost:$BACKEND_PORT" --host 0.0.0.0 --port "$PORT"
  --dp-aware --policy session_aware --session-id-header x-correlation-id
  --request-timeout-secs 14400 --stream-idle-timeout-secs 14400 --stale-request-timeout-secs 14400
)

mkdir -p "$RESULT_DIR"
printf '%q ' "${SERVER_CMD[@]}" > "$RESULT_DIR/sglang_command.txt"; echo >> "$RESULT_DIR/sglang_command.txt"
printf '%q ' "${ROUTER_CMD[@]}" > "$RESULT_DIR/router_command.txt"; echo >> "$RESULT_DIR/router_command.txt"
env | grep -E '^(SGLANG_|MORI_|AITER_|HSA_|GPU_|PYTHONPATH)' | sort > "$RESULT_DIR/env.txt"
if [ "${DRY_RUN:-0}" = 1 ]; then
  cat "$RESULT_DIR/env.txt" "$RESULT_DIR/sglang_command.txt" "$RESULT_DIR/router_command.txt"; exit 0
fi

ulimit -n 65535
SERVER_PID=""; ROUTER_PID=""
cleanup() {
  [ -n "$ROUTER_PID" ] && kill -- -"$ROUTER_PID" 2>/dev/null || true
  [ -n "$SERVER_PID" ] && kill -- -"$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM INT
fail() { echo "$(date -Is) $*" | tee "$RESULT_DIR/FAILED" >&2; exit 1; }
wait_health() {  # port pid log
  for _ in $(seq 1 "${HEALTH_TRIES:-720}"); do
    curl -sf "http://localhost:$1/health" > /dev/null && return 0
    kill -0 "$2" 2>/dev/null || fail "process on port $1 died, see $3"
    sleep 5
  done
  fail "port $1 not ready after $((${HEALTH_TRIES:-720} * 5)) s, see $3"
}

find /sgl-workspace/aiter/aiter/jit/build -maxdepth 1 -name 'lock_*' -delete 2>/dev/null || true
echo "$(date -Is) warming page cache for $MODEL_PATH"
find "$MODEL_PATH" -maxdepth 1 -name '*.safetensors' -print0 | xargs -0 -P 24 -I{} dd if={} of=/dev/null bs=16M status=none
setsid "${SERVER_CMD[@]}" > "$RESULT_DIR/server.log" 2>&1 &
SERVER_PID=$!
wait_health "$BACKEND_PORT" "$SERVER_PID" "$RESULT_DIR/server.log"

if [ "${GATE:-}" = gsm8k ]; then
  python3 -m sglang.test.few_shot_gsm8k --host 127.0.0.1 --port "$BACKEND_PORT" \
    --num-questions "${GSM_N:-1319}" --parallel "${GSM_PAR:-128}" > "$RESULT_DIR/gsm8k.log" 2>&1
  grep -E "^(Accuracy|Invalid|Latency|Output)" "$RESULT_DIR/gsm8k.log" | tee "$RESULT_DIR/DONE"
  exit 0
fi

setsid "${ROUTER_CMD[@]}" > "$RESULT_DIR/router.log" 2>&1 &
ROUTER_PID=$!
wait_health "$PORT" "$ROUTER_PID" "$RESULT_DIR/router.log"
echo "$(date -Is) READY router :$PORT server :$BACKEND_PORT pdi=$PDI moe_a2a=$MOE_A2A replay=${#REPLAY_ARGS[@]} image-only (SA)" | tee "$RESULT_DIR/READY"
wait "$SERVER_PID"
