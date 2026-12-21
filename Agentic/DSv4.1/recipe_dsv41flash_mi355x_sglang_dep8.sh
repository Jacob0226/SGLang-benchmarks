#!/usr/bin/env bash
# DeepSeek-V4.1-Flash AgentX server for MI355X / SGLang, DEP8: TP8 with DP8 attention, EP8 MoE through the aiter
# MegaMoEv2 fused routes (--moe-a2a-backend megamoe), DSpark block 5, HiCache write_back, plus an sglang_router in
# front of the 8 DP ranks. Started by ix_agentx_dsv41flash.sh --framework sglang inside the SGLang container; it
# writes $RESULT_DIR/READY once the router is healthy and stays up until the driver stops it.
#
# ---- Environment (as of 2026-12-11; setup_sglang_stack.sh rebuilds it in /sgl-workspace) ---------------------------
# Without Jacob's NFS, setup_sglang_stack.sh takes the same trees from the Jacob0226/sglang and Jacob0226/aiter
# branches dsv41-agentx-mi355x-1211, FlyDSL from PyPI, the router from build_router.sh, and the clang 22 .so from
# local/ if one was built (HANDOVER-1211.md section 2). Jacob's NFS is /shared_nfs/jacchang/dsv41_1125 on the Crusoe
# nodes crsuse2-m2m-v3-150..153 only.
# 12-11 changes on top of the 12-09 text below: SGLang also gets patches/0004 (wo_a fused quant, prefill fused
# attention, DSpark draft fp8 wo_a / greedy draft / markov fold, radix bytes key) and patches/0005 (q norm + K store
# fused, flag QNORM_KSTORE, off by default). Aiter runs from /sgl-workspace/aiter_dsv41 = aiter_86f6e +
# patches/aiter/0002-0003 with the clang 22 build of module_fused_norm_rope_attn_rope_cast.so (setup_sglang_stack.sh).
# Image:   rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261202
#          (sha256:9e8f3e796f74a82df24565fd7ae7a85219664a2fd06ed397fa02d96f8d6de674; ROCm 10.0.0, torch 2.11.0+rocm10.0.0,
#          triton 3.8.0+git669b31ac). The image's own sglang / aiter / flydsl are NOT used: PYTHONPATH below puts
#          the trees from STACK_TAR (/shared_nfs/jacchang/dsv41_1125/stack_pkg/stack.tar) in front of them.
# Aiter:   ROCm/aiter main 86f6e5161 (2026-12-04), /sgl-workspace/aiter_86f6e, with one local change: the
#          pa_mqa_logits_fp4_prefill compile cache is @functools.cache instead of @lru_cache(maxsize=32)
#          (patches/aiter/0001-pa-mqa-logits-fp4-prefill-unbounded-cache.patch, already applied inside stack.tar).
#          The image's aiter is 581579ab5 (11-07), which lacks the DSV4.1 kernels (#8878 shared_in, #9076, #8975, ...).
# FlyDSL:  0.5.5 (flydsl-0.5.5-cp312-cp312-manylinux_2_27_x86_64.whl, pip --target /sgl-workspace/pydeps_fly055);
#          the image has 0.4.2. A cold start compiles for ~25 min; later starts reuse ~/.flydsl.
# MORI:    the image's /sgl-workspace/mori, f39fa765 (2026-10-12).
# SGLang:  /sgl-workspace/sglang_dsv41 = sglang_56082 + patches/*.patch, where sglang_56082 (6d8d0af8e1) is
#          sgl-project/sglang main 1cc128b59b (2026-12-02, already has #51265 #51269 #52769) plus, in merge order:
#            #51266 #51267 #51268 #52770 #53023   DSV4.1 DP / MoE / indexer (merged into main since)
#            #53528 #52771                         DSV4.1 (open)
#            e2b83bf337                            fix: _shortest_prefill_work is an instance method since #53192
#            #54844                                MegaMoEv2 fused routes for DSV4.1 (open)
#            #56082 (6d8d0af8e1)                   shared expert into MegaMoEv2 fused routes, shared_in (open)
#          patches/0001  K1 HIP mega_mhc + K2 fused attention + wo_a   (on: SGLANG_HIP_DSV41_MEGA_MHC_HIP,
#                                                                        SGLANG_HIP_DSV41_FUSED_ATTN_WO_A)
#          patches/0002  K3 top-k CSR cache                            (off: SGLANG_HIP_DSV41_TOPK_CSR_CACHE=0)
#          patches/0003  static EPLB inside the ROCm router gate       (on at c512: EPLB=1, map eplb/c512_map_all.pt)
#          The same trees as git branches: Jacob0226/sglang dsv41-agentx-mi355x-1209 (main 1cc128b59b + one snapshot
#          commit of sglang_56082 + patches/0001-0003, python/ identical to the run tree) and Jacob0226/aiter
#          dsv41-agentx-mi355x-1209 (86f6e5161 + patches/aiter/0001).
# Router:  sglang_router 0.3.2 from kk's tree (request-id / routed_dp_rank routing), /sgl-workspace/pydeps_router_rdr
#          (built by build_router.sh from kkHuang-amd/sglang kk/dsv41-1123 @ 88894091e9, sgl-model-gateway/).
# Mono:    not used (sgl-amd-mono 48b650e is in the image, no --enable-amd-monokernel).
# Client:  InferenceX benchmark_lib.sh (~/InferenceX bee3405ca), aiperf scenario inferencex-agentx-mvp, golden AL 3.51.
# Model:   Hugging Face deepseek-ai/DeepSeek-V4.1-Flash (FP4), path in MODEL_PATH.
# Nodes:   crsuse2-m2m-v3-150..153, 8 x MI355X, DEP8, one lane a node.
#
# ---- Per-concurrency settings ---------------------------------------------------------------------------------------
# 12-10 best, 3600 s, golden AL, the defaults of this script (EPLB on at c256-c512, HiCache off at c512 only):
#   conc  PDI   HiCache  TTT/GPU / P90 Int   run (copies in handover_1211/results/)
#    256   96   on       212,982 / 221.3     exp_c256_pdi96_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_hicache
#    384   80   on       291,083 / 194.0     exp_c384_pdi80_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_hicache_r2
#    512   48   off      374,619 / 162.4     exp_c512_pdi48_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_nohicache
#                                            (4 more 1 h runs: 373,527-374,674 / 161.4-162.4)
# 12-09 results (before patches/0004, aiter_dsv41 and NO_HICACHE), tok/s/GPU / P90 interactivity:
#   conc  PDI   result                    alternatives
#    256   96   209,313 / 209.5           PDI64 207,948 / 189.3 (+ fp8 draft lm_head); K1K2 off: PDI64 208,456 / 188.5
#    384   80   282,010 / 182.0           PDI64 287,608 / 172.7 (+ fp8 draft lm_head); K1K2 off: PDI64 286,272 / 169.5
#    512   48   368,966 / 151.4 (EPLB=1)  EPLB=0 361,350 / 144.8; PDI56 EPLB=1 (no shader copies) 306,974 / 152.2
#   1024    8   489,125 / 45.1 (K1K2 off) PDI32 (K1K2) 394,811 / 107.8; PDI16 (K1K2) hung (ROCr blit queue)
# Not in the defaults: fp8 draft lm_head (--speculative-dspark-lm-head-dtype fp8, GSM8K 0.908) hung 2 of 2 c512 runs
# with EPLB=1; HiCache io backend kernel + page_first hung once before shader copies (being re-measured).
# Every point schedules like c1024 (decode graphs to bs 128, MegaMoE decode MTPR 1024, no adaptive prefill chunk,
# no engram host staging): the c512 defaults (PDI32 + adaptive chunk + coalesce delayer) hung 3 runs out of 3.
set -eo pipefail

: "${CONC:?CONC}" "${RESULT_DIR:?RESULT_DIR}" "${MODEL_PATH:?MODEL_PATH}"
PORT=${PORT:-6767}
BACKEND_PORT=${BACKEND_PORT:-$((PORT + 1))}
ROUTER_METRICS_PORT=$((PORT + 10000))
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
W=/sgl-workspace
SRC=${SRC:-$W/sglang_dsv41/python}
AITER=${AITER:-$W/aiter_dsv41}
FLYDSL_DIR=${FLYDSL_DIR:-$W/pydeps_fly055}
ROUTER_DIR=${ROUTER_DIR:-$W/pydeps_router_rdr}
MORI=${MORI:-$W/mori}

HERE=$(cd "$(dirname "$0")" && pwd)
DEF_EPLB=0
# HiCache is off up to c512: the 1 h working set (~48M tokens a rank at c512, less below) fits the 84.5M-token
# device pool, so the host tier gets almost no hits (0.0001 at c512) and only adds write_back copies before prefill.
# 1 h off vs on: c384 297,244 / 208.1 vs 295,600 / 203.7; c512 374,619 / 162.4 vs 375,212 / 157.3.
# 20 min c256: 186,251 / 232.7 vs 185,543 / 231.9. Off still hangs (platform hang), so this is not a hang fix.
DEF_HICACHE=0
case "$CONC" in
  256) DEF_PDI=96; DEF_EPLB=1 ;;
  384) DEF_PDI=80; DEF_EPLB=1 ;;
  512) DEF_PDI=48; DEF_EPLB=1 ;;
  # c1024 was never measured with HiCache off.
  1024) DEF_PDI=8; DEF_HICACHE=1 ;;
  *) DEF_PDI=48; echo "CONC $CONC has no measured PDI; using 48" ;;
esac
PDI=${PDI:-$DEF_PDI}
EPLB=${EPLB:-$DEF_EPLB}
HICACHE=${HICACHE:-$DEF_HICACHE}

# ---- environment -------------------------------------------------------------------------------------------------
export HIP_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}
unset ROCR_VISIBLE_DEVICES SGLANG_OPT_DSV41_OPUS_PREFILL SGLANG_SIMULATE_ACC_LEN SGLANG_TORCH_PROFILER_DIR
export PYTHONPATH=$FLYDSL_DIR:$SRC:$MORI:$AITER
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
[ -d /shared_nfs/hf_cache ] && _hf=/shared_nfs/hf_cache || _hf=$HOME/.cache/huggingface
export HF_HOME=${HF_HOME:-$_hf} HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME:-$_hf}/hub}

# Platform
export TRITON_HIP_USE_ASYNC_COPY=0 ROCM_QUICK_REDUCE_QUANTIZATION=INT8 AITER_BF16_FP8_MOE_BOUND=0
export TORCH_BLAS_PREFER_HIPBLASLT=1 HSA_NO_SCRATCH_RECLAIM=0 GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-5}
# Blit-kernel copies: with the copy engines, HiCache write_back deadlocked DEP8 in 4 of 5 c1024 runs (12-04).
export HSA_ENABLE_SDMA=${HSA_ENABLE_SDMA:-0}
# ...and ROCr's own blit queue deadlocks too: 7 hangs on 12-09 (K3, EPLB gate x4, c1024 PDI16, c512) each left a
# rank in BlitKernel::SubmitLinearCopyCommand or its signal, with 2 packets parked in ROCr's 64-slot copy queue and
# nothing dispatched. Copies up to this size (KB) run as HIP shader kernels on the calling stream's own queue
# instead. It lowers the hang rate but does not remove it (EPLB gate c512: 4 of 4 hung without it, 1 of 2
# with it) and costs nothing: c512 PDI48 K1K2 361,350 / 144.8 with it vs 357,725 / 142.2 without.
export GPU_FORCE_BLIT_COPY_SIZE=${GPU_FORCE_BLIT_COPY_SIZE:-1048576}
# Container defaults of the rocm sglang image (listed so the run does not depend on the image)
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_DISABLE_CUDNN_CHECK=1 SGLANG_INT4_WEIGHT=0
export SGLANG_MOE_PADDING=1 SGLANG_ROCM_DISABLE_LINEARQUANT=0 SGLANG_ROCM_FUSED_DECODE_MLA=1 SGLANG_SET_CPU_AFFINITY=1
# Recipe (InferenceX dsv41flash mi355x sglang mtp)
export SGLANG_USE_AITER=1 SGLANG_USE_ROCM700A=0 SGLANG_TIMEOUT_KEEP_ALIVE=900
export SGLANG_DEFAULT_THINKING=1 SGLANG_DSV41_REASONING_EFFORT=high
# Throughput runs simulate the committed golden acceptance length for DSpark block 5 (thinking on); accuracy runs
# (GATE=gsm8k) verify for real.
if [ "${ACC_MODE:-golden}" = golden ] && [ -z "${GATE:-}" ]; then
  export SGLANG_SIMULATE_ACC_LEN=${GOLDEN_AL:-3.51} SGLANG_SIMULATE_ACC_METHOD=match-expected
  export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
fi
# DP attention + TP/EP MoE through gatherv / reduce-scatter
export SGLANG_RAGGED_VERIFY_MODE=static SGLANG_SHARED_EXPERT_TP1=1 SGLANG_DP_SHARED_EXPERT_LOCAL=1
export SGLANG_DP_USE_GATHERV=1 SGLANG_DP_USE_REDUCE_SCATTER=1 SGLANG_AITER_CAPTURE_COPY_IN=1
# DSV4.1 HIP kernels (each a separate measured gain; set one to 0 for an A/B)
export SGLANG_HIP_DP_FUSED_PAD_GATHER=1 SGLANG_HIP_DSV41_MEGA_MHC=1 SGLANG_HIP_DSV41_MEGA_MHC_MAX_ROWS=65536
export SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1 SGLANG_HIP_DP_MASK_PAD_TOPK=1
export SGLANG_HIP_DP_ROUTED_MXFP8_GATHER=1 SGLANG_HIP_DP_ROUTED_MXFP8_GATHER_PREFILL=1
export SGLANG_DSV4_KV_LAYOUT=${KV_LAYOUT:-v41_new} SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp8 SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=0
export SGLANG_ENABLE_DP_GATHER_FP8=1 SGLANG_HIP_FP4_INDEXER_OPUS_PREFILL=1 SGLANG_HIP_FP4_INDEXER_ROWGROUP=1
export SGLANG_HIP_SILU_MXFP8_FLYDSL=1 SGLANG_HIP_DSV41_Q_ROPE_QUANT=1 SGLANG_HIP_DSV41_RADIX_TOPK=1
export SGLANG_HIP_DSV41_INDEX_K_PAGE8=${INDEX_K_PAGE8:-1} SGLANG_OPT_HIP_FLYDSL_MXFP8=1
# K1 + K2 (patches/0001): c512 PDI48 357,725 / 142.2 vs 353,917 / 139.9 without, GSM8K 0.901.
export SGLANG_HIP_DSV41_MEGA_MHC_HIP=${K12:-1} SGLANG_HIP_DSV41_FUSED_ATTN_WO_A=${K12:-1}
# K3 (patches/0002) is off: no gain (20 min 318,817 vs 317,590) and its only c512 run hung after 23 min.
export SGLANG_HIP_DSV41_TOPK_CSR_CACHE=${TOPK_CSR_CACHE:-0}
# patches/0004 (12-10). wo_a GEMM writes MXFP8 directly; prefill uses the fused attention kernel like decode
# (prefill pass 277.6 ms vs ATOM 277.4 with the clang 22 .so); DSpark draft: fp8 wo_a, greedy draft, markov fold
# (no measurable gain, kept since not worse). 1 h c512 with all of them 369,762 / 153.0 vs 368,966 / 151.4.
export SGLANG_HIP_DSV41_WO_A_FUSED_QUANT=1 SGLANG_HIP_DSV41_FUSED_ATTN_WO_A_PREFILL=1
export SGLANG_HIP_DSV41_DRAFT_WO_A_FP8=1 SGLANG_DSPARK_USE_GREEDY_DRAFT=1 SGLANG_HIP_DSV41_MARKOV_FOLD=1
# patches/0005 (12-11): q norm and K store in one launch a layer. 20 min c512: P90 Int +1.2-1.8%, TTT flat; not
# yet in a 1 h best run, so off by default (QNORM_KSTORE=1 to use it).
export SGLANG_HIP_DSV41_FUSED_QNORM_KSTORE=${QNORM_KSTORE:-0}
# Without it HiCache's direct-backend DMA can stall a forward's metadata copies and hang DEP8.
export SGLANG_ENABLE_MLP_SYNC_METADATA_FILL=1
export SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=${DP_SPEC_COORD:-0}
# Host staging costs ~8% at c256 (scheduler-thread gather from a shmem table without huge pages).
export SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=0
# aiter MegaMoEv2: per-rank capacity holds one 16k prefill chunk; decode MTPR covers 128 requests x 5 tokens.
export SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=16384 SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR=1024
export SGLANG_AITER_MEGA_RANK_SYNC=1
# MegaMoEv2 buffers live in the MORI symmetric heap, reserved whole at start-up outside --mem-fraction-static.
export MORI_SHMEM_HEAP_SIZE=${MORI_SHMEM_HEAP_SIZE:-15032385536}

# Static EPLB (EPLB=1): a c512 expert placement with the logical -> physical map applied inside the fused ROCm
# router gate (patches/0003). Without that patch the map costs ~0.78 ms a verify step in extra kernels, as much as
# the MoE imbalance it removes (1h c512 PDI32: 353,116 / 117.7 vs 354,725 / 120.2). GSM8K with the patch 0.909;
# 1h c512 PDI48 368,966 / 151.4 (K1K2 alone 357,725 / 142.2), which needs GPU_FORCE_BLIT_COPY_SIZE above.
OPT_ARGS=()
if [ "$EPLB" = 1 ]; then
  export SGLANG_HIP_ROUTER_GATE_STATIC_EPLB=1
  OPT_ARGS=(--init-expert-location "${EPLB_MAP:-$HERE/eplb/c512_map_all.pt}" --ep-num-redundant-experts 0)
fi
# A pinned host pool a rank, ~1.1 x ratio x the device pool (DSV4 HiCache rejects --hicache-size).
if [ "$HICACHE" = 1 ]; then
  OPT_ARGS+=(--enable-hierarchical-cache --hicache-ratio 0.8 --hicache-io-backend direct
             --hicache-mem-layout page_first_direct --hicache-write-policy write_back)
fi
# /start_profile needs an admin key (helper: prof_trigger.sh in dsv41_1125).
[ -n "${ADMIN_KEY:-}" ] && OPT_ARGS+=(--admin-api-key "$ADMIN_KEY")

# ---- server + router ---------------------------------------------------------------------------------------------
SERVER_CMD=(
  python3 -m sglang.launch_server
  --model-path "$MODEL_PATH" --served-model-name "$MODEL" --host 0.0.0.0 --port "$BACKEND_PORT" --trust-remote-code
  --tp 8 --ep-size 8 --attn-dp-size 8 --enable-dp-lm-head --moe-a2a-backend megamoe
  --enable-prefill-delayer --enable-dp-attention-local-control-broadcast --tokenizer-worker-num 8
  --stream-interval 1 --prefill-delayer-token-usage-low-watermark 0.7 --load-balance-method total_requests
  --mem-fraction-static "${MEM_FRAC:-0.80}" --chunked-prefill-size 131072 --prefill-decode-interval "$PDI"
  --swa-prefix-tails 6144
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5
  --engram-config '{"placement": "cpu", "replication": "per_node", "lookup": "auto"}'
  --max-running-requests "$CONC" --cuda-graph-max-bs-decode 128
  --reasoning-parser auto --tool-call-parser auto --watchdog-timeout 3600 --enable-metrics
  --cuda-graph-backend-prefill disabled --enable-decoder-swa-bounded-replay
  --fp8-gemm-backend aiter --schedule-policy shortest-prefill-first
  --log-requests --log-requests-level 0 --log-requests-format json --log-requests-target "$RESULT_DIR/reqlog"
  "${OPT_ARGS[@]}"
)
if [ -n "${EXTRA_SERVER_ARGS:-}" ]; then
  read -r -a _extra <<< "$EXTRA_SERVER_ARGS"
  SERVER_CMD+=("${_extra[@]}")
fi
# cache_aware: a tree that never evicts; under load imbalance (> 64 requests and > 1.5x) it sends a turn to the
# least-loaded rank. Sticky routing (manual / min_load) measured -4.5% at c1024.
ROUTER_CMD=(
  env PYTHONPATH=$ROUTER_DIR:$PYTHONPATH python3 -m sglang_router.launch_router --worker-urls "http://localhost:$BACKEND_PORT"
  --policy cache_aware --max-tree-size 2147483648 --request-id-headers x-correlation-id --dp-aware
  --host 0.0.0.0 --port "$PORT" --prometheus-host 127.0.0.1 --prometheus-port "$ROUTER_METRICS_PORT"
  --connect-timeout-secs 900 --request-timeout-secs 14400 --disable-health-check --disable-retries
)

mkdir -p "$RESULT_DIR/reqlog"
printf '%q ' "${SERVER_CMD[@]}" > "$RESULT_DIR/sglang_command.txt"; echo >> "$RESULT_DIR/sglang_command.txt"
printf '%q ' "${ROUTER_CMD[@]}" > "$RESULT_DIR/router_command.txt"; echo >> "$RESULT_DIR/router_command.txt"
env | grep -E '^(SGLANG_|MORI_|AITER_|HSA_|GPU_|PYTHONPATH)' | sort > "$RESULT_DIR/env.txt"
if [ "${DRY_RUN:-0}" = 1 ]; then
  cat "$RESULT_DIR/env.txt" "$RESULT_DIR/sglang_command.txt" "$RESULT_DIR/router_command.txt"; exit 0
fi

# The router holds a client and a backend socket a request; the container's 1024 soft limit fails the warmup burst.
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
  for _ in $(seq 1 720); do
    curl -sf "http://localhost:$1/health" > /dev/null && return 0
    kill -0 "$2" 2>/dev/null || fail "process on port $1 died, see $3"
    sleep 5
  done
  fail "port $1 not ready after 1 h, see $3"
}

# aiter's JIT lock records the builder's pid; a server killed mid-build leaves it behind and the next boot blocks.
find "$AITER/aiter/jit/build" -maxdepth 1 -name 'lock_*' -delete 2>/dev/null || true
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
echo "$(date -Is) READY router :$PORT server :$BACKEND_PORT pdi=$PDI eplb=$EPLB hicache=$HICACHE k12=${K12:-1}" | tee "$RESULT_DIR/READY"
wait "$SERVER_PID"
