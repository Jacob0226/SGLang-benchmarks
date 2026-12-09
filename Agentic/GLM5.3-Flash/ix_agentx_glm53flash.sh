#!/usr/bin/env bash
# InferenceX AgentX sweep for GLM-5.3-Flash FP4 on B200 (NVFP4) or MI355X
# (Quark MXFP4, or the FP8 checkpoint with --precision fp8) / SGLang, TP4.
#
# Runs recipe_glm53flash_fp4_b200_sglang_mtp.sh (B200) or
# recipe_glm53flash_mi355x_sglang_mtp.sh (MI355X, FP4 or FP8) once per concurrency with
# the environment the run-sweep workflow would inject, so the client, the
# corpus, the result schema and the failure gates are InferenceX's rather than
# ours. Both platforms go through this one driver so that everything except the
# recipe's server flags is the same code; that is what makes a B200 vs MI355X
# curve a chip comparison. The recipes are local: upstream has no
# GLM-5.3-Flash entry, so each is modelled on its glm5.2_fp4_<platform>_sglang_mtp.
#
# Run this INSIDE the container (B200: lmsysorg/sglang:v0.5.20-cu130, MI355X:
# rocm/sgl-dev:v0.5.20-rocm10-mi35x-20260928). --platform defaults to mi355x
# when rocm-smi is on PATH, else b200. GPU selection comes from
# CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES or --gpus.
#
# MTP acceptance is simulated at the golden AL in golden_al/glm5.3flash_mtp.yaml
# by default, so a run-to-run difference is the system's, not the drafter's.
# MTP depth is per concurrency (see conc_defaults; on MI355X MTP3 at conc 1-8,
# MTP5 above); --mtp-steps pins one depth.
#
#   ./ix_agentx_glm53flash.sh                      # TP4, conc 1 4 8 16 32 64
#   ./ix_agentx_glm53flash.sh --smoke --conc 4     # plumbing check, ~20 min
#   ./ix_agentx_glm53flash.sh --quick --conc 16    # A/B iteration, ~30 min
#   ./ix_agentx_glm53flash.sh --mtp-steps 3 --conc 16    # MTP depth A/B
#   ./ix_agentx_glm53flash.sh --acc real           # real verification (measured AL)
#   ./ix_agentx_glm53flash.sh --acc real --platform b200 --target-only-verify  # B200 MTP verify A/B
#   ./ix_agentx_glm53flash.sh --keep-numa-balancing  # leave kernel NUMA auto-balancing as found
#   ./ix_agentx_glm53flash.sh --hicache-size 200         # add a host tier
#   ./ix_agentx_glm53flash.sh --hicache-io direct        # host tier copies via direct, not kernel
#   ./ix_agentx_glm53flash.sh --platform b200 --mem-fraction 0.75 --chunked-prefill 8192
#   ./ix_agentx_glm53flash.sh --dsa-backend triton # MI355X sparse attention A/B
#   ./ix_agentx_glm53flash.sh --dsa-backend triton --conc 128 --dcp 4 \
#       --env PYTHONPATH=<dcp branch>/python      # MI355X conc 128 (DCP4)
#   ./ix_agentx_glm53flash.sh --replayssm off      # ReplaySSM A/B (default is per conc)
#   ./ix_agentx_glm53flash.sh --dry-run            # print the env and exit
#   ./ix_agentx_glm53flash.sh --precision fp8      # MI355X, zai-org/GLM-5.3-Flash (block FP8)
#   ./ix_agentx_glm53flash.sh --recipe <file>      # another recipe on the same env contract
set -uo pipefail

usage() { sed -n '2,38p' "$0"; exit 1; }

# Tear down only the server this sweep started. A bare
# `pkill -f sglang.launch_server` also kills a second sweep running on the
# other four GPUs, which is how parallel A/B screening used to be impossible.
# The launcher carries --port on its command line; its workers get renamed to
# sglang::* and lose it, so go via the process group instead.
# Depth-first so children die before their parent can reap or re-fork.
kill_tree() {
    local pid="$1" child
    for child in $(pgrep -P "$pid" 2>/dev/null); do kill_tree "$child"; done
    kill -9 "$pid" 2>/dev/null
    return 0
}

kill_server_on_port() {
    local port="$1" pid pgid mypgid
    # The recipe runs as our child, so the server it launches lands in OUR
    # process group. Group-killing it therefore kills this driver too, which
    # ends the sweep after the first concurrency with no error of its own --
    # the log just stops. Only group-kill when the group is demonstrably not
    # ours; otherwise walk the process tree.
    mypgid=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')
    for pid in $(pgrep -f "launch_server.*--port[ =]$port" 2>/dev/null) \
               $(port_pids "$port"); do
        pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
        if [ -n "$pgid" ] && [ -n "$mypgid" ] && [ "$pgid" != "$mypgid" ]; then
            kill -9 -- "-$pgid" 2>/dev/null
        else
            kill_tree "$pid"
        fi
    done
    kill_port "$port"
    return 0
}

kill_port() {
    local pids
    pids=$(port_pids "$1")
    [ -n "$pids" ] && kill -9 $pids 2>/dev/null
    return 0
}

NUMA_BALANCING_FILE=/proc/sys/kernel/numa_balancing
numa_balancing_state() { cat "$NUMA_BALANCING_FILE" 2>/dev/null || echo n/a; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_HOME="${BENCH_HOME:-$(dirname "$(dirname "$HERE")")}"
IX="${IX:-/home/jacchang/InferenceX}"

PLATFORM=""
DOCKER="${DOCKER:-}"
CKPT="${CKPT:-}"
PRECISION_ARG=fp4
RECIPE_OVERRIDE=""

TAG=""
TP=4
EP=1
DCP=1
CONC_LIST="1 4 8 16 32 64"
DURATION="${DURATION:-3600}"
GPUS=""
PORT_BASE=28900
# Empty so the platform block below can default them per chip without
# clobbering a value the caller passed on the command line.
MEM_FRACTION_STATIC=""
CHUNKED_PREFILL_SIZE=""
# Empty takes the per-concurrency depth in the platform block.
MTP_STEPS=""
SPEC_DECODING=mtp
ACC_MODE=golden
GOLDEN_AL=""
GOLDEN_CURVE="$HERE/golden_al/glm5.3flash_mtp.yaml"
HICACHE_SIZE=""
HICACHE_IO=""
CONTEXT_LENGTH=""
MAMBA_FULL_MEMORY_RATIO=""
MAX_MAMBA_CACHE_SIZE=""
CUDA_GRAPH_MAX_BS_CAP=""
# on | off; empty takes the per-concurrency table in the platform block.
REPLAYSSM_MODE=""
DSA_BACKEND=""
EXTRA_SERVER_ARGS=""
TARGET_ONLY_VERIFY=0
KEEP_NUMA_BALANCING=0
ENABLE_POWER=0
QUICK=0
SMOKE=0
FAST=0
DRY_RUN=0
declare -a EXTRA_ENV=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --platform)   PLATFORM="$2"; shift 2 ;;
        --tag)        TAG="$2"; shift 2 ;;
        --docker)     DOCKER="$2"; shift 2 ;;
        --ckpt)       CKPT="$2"; shift 2 ;;
        --precision)  PRECISION_ARG="$2"; shift 2 ;;
        --recipe)     RECIPE_OVERRIDE="$2"; shift 2 ;;
        --tp)         TP="$2"; shift 2 ;;
        --ep)         EP="$2"; shift 2 ;;
        --dcp)        DCP="$2"; shift 2 ;;
        --conc)       CONC_LIST="$2"; shift 2 ;;
        --duration)   DURATION="$2"; shift 2 ;;
        --gpus)       GPUS="$2"; shift 2 ;;
        --port)       PORT_BASE="$2"; shift 2 ;;
        --mem-fraction)      MEM_FRACTION_STATIC="$2"; shift 2 ;;
        --chunked-prefill)   CHUNKED_PREFILL_SIZE="$2"; shift 2 ;;
        --mtp-steps)  MTP_STEPS="$2"; shift 2 ;;
        --no-mtp)     SPEC_DECODING=none; shift ;;
        --acc)        ACC_MODE="$2"; shift 2 ;;
        --golden-al)  GOLDEN_AL="$2"; ACC_MODE=golden; shift 2 ;;
        --hicache-size)      HICACHE_SIZE="$2"; shift 2 ;;
        --hicache-io)        HICACHE_IO="$2"; shift 2 ;;
        --context-length)    CONTEXT_LENGTH="$2"; shift 2 ;;
        --mamba-ratio)       MAMBA_FULL_MEMORY_RATIO="$2"; shift 2 ;;
        --max-mamba-cache-size) MAX_MAMBA_CACHE_SIZE="$2"; shift 2 ;;
        --cuda-graph-max-bs)    CUDA_GRAPH_MAX_BS_CAP="$2"; shift 2 ;;
        --replayssm)            REPLAYSSM_MODE="$2"; shift 2 ;;
        --dsa-backend)          DSA_BACKEND="$2"; shift 2 ;;
        --server-arg)           EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS} $2"; shift 2 ;;
        --target-only-verify)   TARGET_ONLY_VERIFY=1; shift ;;
        --keep-numa-balancing)  KEEP_NUMA_BALANCING=1; shift ;;
        --power)      ENABLE_POWER=1; shift ;;
        --quick)      QUICK=1; shift ;;
        --smoke)      SMOKE=1; shift ;;
        --fast)       FAST=1; shift ;;
        --dry-run)    DRY_RUN=1; shift ;;
        --env)        EXTRA_ENV+=("$2"); shift 2 ;;
        -h|--help)    usage ;;
        *) echo "unknown option: $1" >&2; usage ;;
    esac
done

# What the caller explicitly passed. Everything below may fill a default, and
# the b200 table below is per-concurrency, so this is the only record of intent.
USER_MEM_FRACTION="$MEM_FRACTION_STATIC"
USER_CHUNK="$CHUNKED_PREFILL_SIZE"
USER_MAMBA_RATIO="$MAMBA_FULL_MEMORY_RATIO"
USER_MAMBA_SLOTS="$MAX_MAMBA_CACHE_SIZE"
USER_HICACHE="$HICACHE_SIZE"
USER_MTP_STEPS="$MTP_STEPS"
USER_GOLDEN_AL="$GOLDEN_AL"
case "$REPLAYSSM_MODE" in
    "") USER_REPLAYSSM="" ;;
    on) USER_REPLAYSSM=1 ;;
    off) USER_REPLAYSSM=0 ;;
    *) echo "--replayssm must be on or off, got $REPLAYSSM_MODE" >&2; exit 1 ;;
esac
case "$HICACHE_IO" in
    ""|direct|kernel) ;;
    *) echo "--hicache-io must be direct or kernel, got $HICACHE_IO" >&2; exit 1 ;;
esac

# ---- platform ------------------------------------------------------------
# Everything that differs between the two chips lives in this block and in the
# recipe. The rest of the driver must stay platform-neutral.
if [ -z "$PLATFORM" ]; then
    if command -v rocm-smi >/dev/null 2>&1; then PLATFORM=mi355x; else PLATFORM=b200; fi
fi
case "$PLATFORM" in
    b200)
        SMI=nvidia-smi
        VISIBLE_VAR=CUDA_VISIBLE_DEVICES
        RUNNER_TYPE=b200
        DRAM_RUNNER=cluster:b200-nscale
        # SGLang starts each TP worker under numactl --membind=<GPU's node>, so
        # a rank's HiCache host pools can only live on that NUMA node (~1,082
        # GB on dgx-019/023/025), and running out of it is an OOM kill rather
        # than a spill. 4 x 240 GB/rank plus the DSA indexer pool (~8 GB/rank)
        # and ~85 GB of process and kernel memory left ~6 GB free on the node
        # at conc 64; with conc 32 running on the other node at the same time,
        # one rank was OOM-killed (dgx-023, v0.5.23). 216 GB/rank, which is
        # InferenceX's b200-nscale budget (865 GB / TP4), leaves ~100 GB, so
        # conc 32 and conc 64 can share one host.
        HOST_DRAM_BUDGET_GB=865
        PORT_TOOL=lsof
        # Prefer what the container actually is over what this file was last
        # edited to say. A stale default does not fail, it mislabels: results
        # land under results/<model>/<image>/ and the image field of every
        # result JSON comes from here, so a v0.5.21 sweep filed itself as
        # v0.5.20 and would have been compared against itself as a regression.
        # SGLANG_IMAGE_TAG omits the CUDA suffix the published tag carries, so
        # restore it rather than recording a tag that does not exist.
        if [ -n "${SGLANG_IMAGE_TAG:-}" ]; then
            : "${DOCKER:=${SGLANG_IMAGE_TAG}-cu130}"
        fi
        : "${DOCKER:=lmsysorg/sglang:v0.5.21-cu130}"
        if [ -n "$DSA_BACKEND" ]; then
            echo "ERROR: --dsa-backend is MI355X-only; the B200 recipe pins trtllm" >&2
            exit 1
        fi
        if [ "$DCP" -gt 1 ]; then
            echo "ERROR: --dcp is MI355X-only; the B200 recipe has no DCP lane" >&2
            exit 1
        fi
        if [ "$PRECISION_ARG" != fp4 ]; then
            echo "ERROR: --precision $PRECISION_ARG is MI355X-only; the B200 recipe serves NVFP4" >&2
            exit 1
        fi
        MODEL_ID="nvidia/GLM-5.3-Flash-NVFP4"
        : "${CKPT:=/data/huggingface/hub/nvidia/GLM-5.3-Flash-NVFP4}"
        # With real verification, verify MTP drafts by rejection sampling
        # against the request's sampling params instead of SGLang's CUDA
        # default, target-only. ROCm turns it on by itself, so this also makes
        # both chips verify the same way. On dgx-025 against the target-only
        # v0.5.22 line (dgx-019) it raised acceptance length by ~0.4 and P90
        # interactivity by 7-20% at every concurrency, with throughput -1.5% to
        # +6%. Under golden AL the verify outcome is overwritten, so rejection
        # sampling would only cost time (it disables the sparse top-k sampling
        # path); golden runs keep the default, as InferenceX's own B200 lanes do.
        if [ "$SPEC_DECODING" = mtp ] && [ "$ACC_MODE" = real ] && [ "$TARGET_ONLY_VERIFY" = 0 ]; then
            EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS} --speculative-use-rejection-sampling"
        fi
        # Measured defaults, not guesses. Each was A/B'd at conc 32 against the
        # value above it; see docs in AgentSkill sglang-benchmark/agentic-benchmark.md.
        #   mem-fraction 0.75   headroom for the DSA indexer's per-prefill buffer
        #   chunked-prefill 16k the real high-concurrency bottleneck is prefill
        #                       budget, not memory; 8k costs 25% throughput
        #   mamba-ratio 1.5     inverted-U peak: 0.9 starves KDA slots, 2.0
        #                       starts eating KV the model still needs
        #   hicache 216 GB/rank even at conc 32, where the device pool is only
        #                       21-24% used, eviction is still happening and the
        #                       host tier catches it (+29% interactivity with
        #                       169). 240 measured P90 interactivity -7% at conc
        #                       32 and -2% at conc 64 against 169, but left no
        #                       room to run two HiCache points at once (see
        #                       HOST_DRAM_BUDGET_GB); 216 is not A/B'd yet
        # Measured per concurrency, because the winner changes. Up to conc 16
        # the tuned settings are a net loss -- the KV pool runs at 2-9%, so
        # nothing they buy is reachable, while their costs are not conditional:
        #   conc   1      4      8     16     (P90 interactivity, tuned vs plain)
        #        -21%   -19%   -20%   -11%
        # From conc 32 the same settings win by a wide margin (+29% at conc 32)
        # because the pool is finally under pressure. Per-concurrency tables
        # are how upstream's glm5.2_fp4_b200_sglang_mtp.sh handles the same
        # situation with hicache-size.
        #
        # ReplaySSM (--enable-linear-replayssm-spec, see the recipe) at conc 16
        # to 64. 3600 s, golden AL, base and ReplaySSM side by side on one
        # host (dgx-021, v0.5.23), P90 interactivity:
        #   conc 16  229.6 -> 256.8 (+11.9%)    conc 32  142.3 -> 164.4 (+15.5%)
        #   conc 64   62.6 ->  58.1  (-7.3%), total/GPU -11.2%
        # At conc 64 the KV pool shrank from 7.21M to 5.47M tokens: under the
        # ratio split the memory the intermediate SSM cache no longer needs
        # went to KDA slots (657 -> 1,065), each 13.4 MB heavier for the
        # 16-token replay ring. The prefix hit rate fell from 95.2% to 94.2%,
        # prefill grew 8%, and conc 64 here is prefill-bound.
        # So conc 64 sets the slot count instead of a ratio: running requests
        # hold 4 slots each (peak 300 at a decode batch of 75) and the rest
        # keep the sessions' prefix states. 518 slots, same pairing (dgx-022):
        #   P90 59.7 -> 59.3 (-0.7%)  P50 102.2 -> 120.6 (+18%)
        #   total/GPU 88,669 -> 93,074 (+5.0%)  KV 7.21M -> 9.68M tokens
        #   prefix hit 95.2% -> 95.0%  queue non-empty 15% -> 2% of steps
        # Decode cycles at matched batch sizes were equal or faster throughout.
        # steps 5 / 6 draft tokens is what the local fixed-length TP4 MTP run used and
        # is the deepest EAGLE ladder GLM-5.3-Flash's single nextn head sustains here.
        conc_defaults() {
            local c="$1"
            MTP_STEPS="${USER_MTP_STEPS:-5}"
            MEM_FRACTION_STATIC="${USER_MEM_FRACTION:-0.75}"
            if [ "$c" -ge 32 ]; then
                CHUNKED_PREFILL_SIZE="${USER_CHUNK:-16384}"
                MAMBA_FULL_MEMORY_RATIO="${USER_MAMBA_RATIO:-1.5}"
                HICACHE_SIZE="${USER_HICACHE:-216}"
            else
                CHUNKED_PREFILL_SIZE="${USER_CHUNK:-8192}"
                MAMBA_FULL_MEMORY_RATIO="$USER_MAMBA_RATIO"
                HICACHE_SIZE="${USER_HICACHE:-0}"
            fi
            if [ "$c" -ge 16 ] && [ "$c" -le 64 ]; then
                REPLAYSSM="${USER_REPLAYSSM:-1}"
            else
                REPLAYSSM="${USER_REPLAYSSM:-0}"
            fi
            MAX_MAMBA_CACHE_SIZE="$USER_MAMBA_SLOTS"
            if [ "$c" -eq 64 ] && [ "$REPLAYSSM" = 1 ] && [ "$SPEC_DECODING" = mtp ] \
                && [ -z "$USER_MAMBA_SLOTS" ] && [ -z "$USER_MAMBA_RATIO" ]; then
                MAX_MAMBA_CACHE_SIZE=518
                MAMBA_FULL_MEMORY_RATIO=""
            fi
        }
        gpu_count() { nvidia-smi --query-gpu=index --format=csv,noheader | wc -l; }
        gpu_mem_used_max_mib() {
            nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits ${GPUS:+-i "$GPUS"} | sort -rn | head -1
        }
        # The sglang cu13 image ships lsof but not psmisc, so fuser is not available.
        port_pids() { lsof -t -i ":$1" -sTCP:LISTEN 2>/dev/null; }
        ;;
    mi355x)
        SMI=rocm-smi
        VISIBLE_VAR=HIP_VISIBLE_DEVICES
        RUNNER_TYPE=mi355x
        DRAM_RUNNER=cluster:mi355x-amds
        PORT_TOOL=fuser
        : "${DOCKER:=rocm/sgl-dev:v0.5.20-rocm10-mi35x-20260928}"
        # TileLang is the only DSA backend a stock image's K-pool accepts for
        # GLM-5.3-Flash. triton and aiter_sparse_mla need sgl-project/sglang
        # #41615, and that PR keeps an explicit tilelang on TileLang, so a PR
        # stack run measures #41615 only when it passes one of them here.
        : "${DSA_BACKEND:=tilelang}"
        case "$DSA_BACKEND" in
            tilelang|triton|aiter_sparse_mla) ;;
            *) echo "ERROR: --dsa-backend must be tilelang, triton or aiter_sparse_mla, got '$DSA_BACKEND'" >&2; exit 1 ;;
        esac
        # fp8 is zai-org's own block-128 FP8 checkpoint (MTP layer FP8, lm_head
        # BF16), which SGLang resolves from its quantization_config. The
        # monokernel serves it only with sgl-amd-mono #268 (block-FP8 experts).
        case "$PRECISION_ARG" in
            fp4)
                MODEL_ID="amd/GLM-5.3-Flash-Quark-MXFP4"
                : "${CKPT:=/data/huggingface/hub/amd/GLM-5.3-Flash-Quark-MXFP4}" ;;
            fp8)
                MODEL_ID="zai-org/GLM-5.3-Flash"
                : "${CKPT:=/data/huggingface/hub/GLM-5.3-Flash}" ;;
            *) echo "ERROR: --precision must be fp4 or fp8, got '$PRECISION_ARG'" >&2; exit 1 ;;
        esac
        # rocm-smi, like nvidia-smi, lists every device on the node regardless
        # of the visibility variable: the count sees the whole node, and the
        # reclaim check filters to --gpus itself.
        # Measured per concurrency, and not B200's table. Conc 32 without
        # HiCache: P90 interactivity 55.9, 45,964 tok/s/GPU; HiCache 169 on
        # that point fell to 51.4. Conc 64 without a host tier collapsed
        # (2.7, 12,349 tok/s/GPU, KV pool at 100%); HiCache 169 + mamba-ratio
        # 0.5 recovered 20.6 and 55,272. Conc 64 HiCache is 216 GB/rank, the
        # same as B200: each NUMA node holds 1378 GiB for its four GPUs, so
        # two 216 GB/rank servers fit on one node. max-running 80 at conc 64
        # lives in the recipe. An explicit --hicache-size / --mamba-ratio
        # still wins at every point.
        #
        # Conc 128 is past TP4's KV capacity (working set >= 15.6M tokens vs
        # 12.3M device + host), so it is a DCP point. 3600 s, HiCache 169,
        # max-running 192, triton DSA:
        #   TP4  mf 0.85 mamba 0.5   P90 intvty  5.7    770 out tok/s  hit 65%
        #   DCP4 mf 0.80 mamba 1.0   P90 intvty 12.0  2,434 out tok/s  hit 94%
        # DCP cuts the per-token KV to ~1/3.7, so the split moves toward the
        # KDA state pool (mamba 1.0 from conc 64), and mf 0.80 keeps ~24 GB
        # free after graph capture for the 192-wide MTP buffers. At conc 64
        # DCP4 only ties TP4 (+1.7% tok/s/GPU): the cache is not the wall yet.
        #
        # ReplaySSM (see the recipe) at conc 16-64 on TP4. 3600 s, golden AL,
        # triton DSA, 1106 image + PR stack, base and ReplaySSM side by side on
        # one node, P90 interactivity (conc 16/32 mean of two runs):
        #   conc 16 220.6 -> 225.7 (+2.3%)   conc 32 138.0 -> 145.2 (+5.2%)
        #   conc 64  58.6 ->  64.3 (+9.7%), total/GPU +4.7%
        # Unlike B200 the prefix hit rate held at conc 64 (95.0% vs 95.3%): the
        # KV pool fell from 23.8M to 20.8M tokens, still 3x B200's. Those runs
        # also carried the decode kernel changes in glm53-1108-agentic-opt;
        # without ReplaySSM those alone moved quick-mode P90 by -2% to +1%.
        #
        # MTP3 at conc 1-8 on both checkpoints, MTP5 from conc 16. The narrow
        # monokernel covers at most 16 rows at TP4: 4 requests at MTP3 (4 rows
        # each) but only 2 at MTP5, so a larger MTP5 batch falls back to
        # SGLang. 3600 s, golden AL, 1203 image, P90 interactivity / total
        # tok/s/GPU:
        #   conc 1 FP4 monokernel  MTP3 475.0 / 7,037   MTP5 436.6 / 6,680
        #   conc 1 FP8 no mono     MTP3 298.1 / 5,499   MTP5 321.3 / 5,540
        #   conc 8 FP8 no mono     MTP3 216.0           MTP5 222.3
        # Without the monokernel FP8 is a few percent better at MTP5; pass
        # --mtp-steps 5 for that comparison.
        conc_defaults() {
            local c="$1"
            if [ "$c" -le 8 ]; then
                MTP_STEPS="${USER_MTP_STEPS:-3}"
            else
                MTP_STEPS="${USER_MTP_STEPS:-5}"
            fi
            MEM_FRACTION_STATIC="${USER_MEM_FRACTION:-0.85}"
            CHUNKED_PREFILL_SIZE="${USER_CHUNK:-16384}"
            if [ "$c" -ge 64 ]; then
                MAMBA_FULL_MEMORY_RATIO="${USER_MAMBA_RATIO:-0.5}"
                HICACHE_SIZE="${USER_HICACHE:-216}"
            else
                MAMBA_FULL_MEMORY_RATIO="${USER_MAMBA_RATIO:-0.9}"
                HICACHE_SIZE="${USER_HICACHE:-0}"
            fi
            if [ "$DCP" -gt 1 ] && [ "$c" -ge 64 ]; then
                MAMBA_FULL_MEMORY_RATIO="${USER_MAMBA_RATIO:-1.0}"
                [ "$c" -ge 128 ] && MEM_FRACTION_STATIC="${USER_MEM_FRACTION:-0.80}"
            fi
            if [ "$c" -ge 16 ] && [ "$c" -le 64 ] && [ "$DCP" -eq 1 ]; then
                REPLAYSSM="${USER_REPLAYSSM:-1}"
            else
                REPLAYSSM="${USER_REPLAYSSM:-0}"
            fi
            return 0
        }
        gpu_count() { rocm-smi --showid --csv 2>/dev/null | grep -c '^card'; }
        gpu_mem_used_max_mib() {
            rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, -v want="$GPUS" '
                /^card/ {
                    idx = substr($1, 5) + 0
                    if (want != "") { keep = 0; n = split(want, w, ","); for (i = 1; i <= n; i++) if (w[i] + 0 == idx) keep = 1; if (!keep) next }
                    if ($3 > m) m = $3
                } END { printf "%d\n", m / 1048576 }'
        }
        port_pids() { fuser "$1/tcp" 2>/dev/null; }
        ;;
    *) echo "ERROR: --platform must be 'b200' or 'mi355x', got '$PLATFORM'" >&2; exit 1 ;;
esac
case "$PLATFORM" in
    b200)   RECIPE="${RECIPE_OVERRIDE:-$HERE/recipe_glm53flash_fp4_b200_sglang_mtp.sh}" ;;
    mi355x) RECIPE="${RECIPE_OVERRIDE:-$HERE/recipe_glm53flash_mi355x_sglang_mtp.sh}" ;;
esac

# ---- preflight -----------------------------------------------------------
for tool in "$SMI" "$PORT_TOOL"; do
    command -v "$tool" >/dev/null 2>&1 || {
        echo "ERROR: --platform $PLATFORM needs '$tool' on PATH." >&2
        [ "$tool" = fuser ] && echo "       It is in psmisc: apt-get install -y psmisc" >&2
        exit 1
    }
done
[ -f "$RECIPE" ] || { echo "ERROR: recipe not found at $RECIPE" >&2; exit 1; }
[ -d "$CKPT" ]   || { echo "ERROR: checkpoint not found at $CKPT" >&2; exit 1; }
# benchmark_lib.sh's agentic half and the infx result package both moved in the
# 2026-09 tree; an older checkout fails deep inside install_agentic_deps.
for required in "$IX/benchmarks/benchmark_lib.sh" "$IX/benchmarks/runtime_settings.sh" \
                "$IX/utils/agentic-benchmark/requirements.txt" "$IX/utils/aiperf/pyproject.toml" \
                "$IX/infx/results/agentic/process_agentic_result.py"; do
    [ -e "$required" ] || {
        echo "ERROR: $required is missing. Update the InferenceX checkout at $IX" >&2
        echo "       (git pull && git submodule update --init utils/aiperf)." >&2
        exit 1
    }
done

[ -n "$GPUS" ] && export "$VISIBLE_VAR=$GPUS"
NGPU=$(gpu_count)
if [ "$NGPU" -lt "$TP" ]; then
    echo "ERROR: TP=$TP needs $TP GPUs but only $NGPU are visible ($VISIBLE_VAR=${!VISIBLE_VAR:-all})." >&2
    exit 1
fi

# Without CAP_SYS_NICE the framework logs "User lacks permission to set NUMA
# affinity" and leaves the TP workers wherever the kernel put them. On a
# two-socket host that cost up to 18% of P90 interactivity in the 2026-10-07
# rerun while leaving prefill, batch sizes and accept length untouched, so
# nothing else in the results hints at it.
#
# Read the CapEff bitmask (CAP_SYS_NICE is bit 23) rather than grepping capsh:
# under --privileged capsh collapses the set to "Current: =ep" without naming
# it, and "Current IAB:" lists absent capabilities with a "!" prefix, so either
# spelling of a grep gets the answer backwards.
has_sys_nice() {
    local eff
    eff=$(awk '/^CapEff:/ {print $2}' /proc/self/status 2>/dev/null) || return 0
    [ -n "$eff" ] || return 0
    (( (0x$eff >> 23) & 1 ))
}
if ! has_sys_nice; then
    echo "WARNING: cap_sys_nice is not held, so NUMA affinity for the GPU workers" >&2
    echo "         will be skipped and decode numbers will not be comparable." >&2
    echo "         Recreate the container with --privileged (or --cap-add SYS_NICE)." >&2
    [ -n "${ALLOW_NO_SYS_NICE:-}" ] || { echo "         Set ALLOW_NO_SYS_NICE=1 to run anyway." >&2; exit 1; }
fi

[ "$SPEC_DECODING" = none ] && ACC_MODE=real
case "$ACC_MODE" in
    real|golden) ;;
    *) echo "ERROR: --acc must be 'real' or 'golden', got '$ACC_MODE'" >&2; exit 1 ;;
esac
if [ "$ACC_MODE" = golden ] && [ -n "$USER_GOLDEN_AL" ] && [ -z "$USER_MTP_STEPS" ]; then
    echo "ERROR: --golden-al holds for one MTP depth, and the depth is per concurrency;" >&2
    echo "       pass --mtp-steps with it." >&2
    exit 1
fi

# MTP depth and golden AL, resolved per concurrency after conc_defaults.
resolve_mtp() {
    export SPEC_NUM_STEPS="$MTP_STEPS" SPEC_NUM_DRAFT_TOKENS=$((MTP_STEPS + 1))
    GOLDEN_AL=""
    [ "$ACC_MODE" = golden ] || return 0
    # The default is InferenceX's committed GLM-5.3-Flash curve (MTP3 3.00,
    # MTP5 3.60), the values its harness injects. --golden-al still
    # overrides it, e.g. 3.56 / 2.99 to reproduce a pre-12/04 local point.
    GOLDEN_AL="$USER_GOLDEN_AL"
    if [ -z "$GOLDEN_AL" ]; then
        GOLDEN_AL=$(python3 - "$GOLDEN_CURVE" "$MTP_STEPS" <<'EOF'
import sys, yaml
[(model, modes)] = yaml.safe_load(open(sys.argv[1])).items()
print(modes["thinking_on"][int(sys.argv[2])])
EOF
        ) || GOLDEN_AL=""
    fi
    [ -n "$GOLDEN_AL" ] || {
        echo "ERROR: no golden AL for MTP steps $MTP_STEPS in $GOLDEN_CURVE." >&2
        echo "       Measure it with speedbench_glm53flash_b200_sglang.sh --mtp-list $MTP_STEPS," >&2
        echo "       or pass --golden-al <AL> / --acc real." >&2
        exit 1
    }
    export GOLDEN_AL
}

# ---- InferenceX CI environment ------------------------------------------
# runtime_settings.sh owns the AIPERF_*/AGENTIC_* defaults that build_replay_cmd
# hard-requires (it uses check_env_vars, so an unset one aborts rather than
# falling back). Load it first, then override only what this lane changes.
# shellcheck source=/dev/null
source "$IX/benchmarks/runtime_settings.sh"

export INFMAX_CONTAINER_WORKSPACE="$IX"
export MODEL="$MODEL_ID"
export MODEL_PATH="$CKPT"
# GLM-5.3-Flash is not GLM-5.3, and upstream gives Flash variants their own
# prefix (DeepSeek-V4-Pro is dsv4, DeepSeek-V4.1-Flash is dsv41flash). The dot
# has to stay: resolve_trace_source globs glm5.3*, so glm5.3flash still selects
# the unfiltered 1M-context corpus, where a dotless glm53flash would fall
# through to the 256k variant without saying so. It also makes golden_length()
# look for glm5.3flash_mtp.yaml and fail loudly instead of quietly borrowing
# GLM-5.3's provisional curve.
export MODEL_PREFIX=glm5.3flash
export PRECISION="$PRECISION_ARG"
export FRAMEWORK=sglang
export RUNNER_TYPE
export IMAGE="$DOCKER"
export SCENARIO_TYPE=agentic-coding
export THINKING_MODE=thinking_on
export SPEC_DECODING
export DISAGG=false
export IS_MULTINODE=false
export EVAL_ONLY=false
export TP EP_SIZE="$EP" PP_SIZE=1 DCP_SIZE="$DCP" PCP_SIZE=1
export DP_ATTENTION=false
export REQUIRE_POWER=0
export ENABLE_AGENTX_POWER="$ENABLE_POWER"
# The workflow supplies this one, not runtime_settings.sh, and build_replay_cmd
# check_env_vars-aborts on an unset (as opposed to '0') value.
export AIPERF_EXPERIMENTAL_FAST=0
export GPU_MONITOR_INTERVAL=1
export MEM_FRACTION_STATIC CHUNKED_PREFILL_SIZE
export ACC_MODE
[ -n "$MAMBA_FULL_MEMORY_RATIO" ] && export MAMBA_FULL_MEMORY_RATIO
[ -n "$MAX_MAMBA_CACHE_SIZE" ] && export MAX_MAMBA_CACHE_SIZE
[ -n "$CUDA_GRAPH_MAX_BS_CAP" ] && export CUDA_GRAPH_MAX_BS_CAP
[ -n "$DSA_BACKEND" ] && export DSA_BACKEND
[ -n "$EXTRA_SERVER_ARGS" ] && export EXTRA_SERVER_ARGS

# The client replays the corpus unfiltered when MAX_MODEL_LEN=0. Capping the
# server without capping the client turns the over-length traces into 4xxs that
# still occupy a lane, so the two move together.
if [ -n "$CONTEXT_LENGTH" ]; then
    export CONTEXT_LENGTH MAX_MODEL_LEN="$CONTEXT_LENGTH"
else
    export MAX_MODEL_LEN=0          # native 1,048,576
fi

# ReplaySSM rewrites how MTP verify keeps KDA state, so it has nothing to do
# without speculative decoding.
resolve_replayssm() {
    [ "$SPEC_DECODING" = none ] && REPLAYSSM=0
    export REPLAYSSM
}

# KV tier, resolved per concurrency because conc_defaults sets HICACHE_SIZE
# from a per-conc table. The threshold differs by chip: B200 turns the host
# tier on at conc 32, MI355X only at conc 64.
# A lower conc sets TOTAL_CPU_DRAM_GB=0, so the node budget is cached the
# first time a point actually asks for HiCache. Otherwise the next point
# would treat that 0 as an already-resolved budget.
DRAM_BUDGET_GB=""
resolve_kv_tier() {
    # KV tier. GLM-5.3-Flash only has 11 full-attention layers, so TP4 holds ~12.4M
    # tokens of fp8 KV in HBM and a host tier is opt-in rather than load-bearing.
    if [ "${HICACHE_SIZE:-0}" -gt 0 ]; then
        export KV_OFFLOADING=dram
        export KV_OFFLOAD_BACKEND=hicache
        export KV_OFFLOAD_BACKEND_METADATA='{"name":"hicache"}'
        export HICACHE_SIZE
        [ -n "$HICACHE_IO" ] && export HICACHE_IO
        # Without a host budget from the platform block, ask InferenceX's own
        # matrix logic for the node budget instead of transcribing a number. At
        # TP4 and dram-utilization 0.80 that is 865 GB on b200-nscale and
        # 1199 GB on mi355x-amds.
        if [ -z "$DRAM_BUDGET_GB" ]; then
            if [ "${TOTAL_CPU_DRAM_GB:-0}" -gt 0 ]; then
                DRAM_BUDGET_GB="$TOTAL_CPU_DRAM_GB"
            elif [ -n "${HOST_DRAM_BUDGET_GB:-}" ]; then
                DRAM_BUDGET_GB="$HOST_DRAM_BUDGET_GB"
            else
                DRAM_BUDGET_GB="$(cd "$IX" && python3 -c "
import yaml
from infx.matrix.generate import agentic_dram_offload_gb
print(agentic_dram_offload_gb(
    {'dram-utilization': 0.8},
    {'tp': $TP, 'ep': $EP, 'kv-offloading': 'dram'},
    '$DRAM_RUNNER',
    yaml.safe_load(open('configs/runners.yaml')),
))")"
            fi
        fi
        TOTAL_CPU_DRAM_GB="$DRAM_BUDGET_GB"
    else
        export KV_OFFLOADING=none
        # process_agentic_result rejects a result that names a backend it did not use.
        export KV_OFFLOAD_BACKEND=""
        export KV_OFFLOAD_BACKEND_METADATA=""
        TOTAL_CPU_DRAM_GB=0
    fi
    export TOTAL_CPU_DRAM_GB
}

# /raid is node-local NVMe; the venv rebuild and the WEKA corpus are both far
# happier there than on the NFS home.
#
# Keyed by port base so two sweeps sharing the node get separate venvs.
# install_agentic_deps starts with `rm -rf $AIPERF_VENV`, so a shared runtime
# dir means the second sweep to start deletes the interpreter the first one is
# running out of -- which surfaces as an unrelated-looking ModuleNotFoundError
# inside huggingface_hub, seconds into the run. Same port reuses its warm venv.
export AIPERF_RUNTIME_DIR="${AIPERF_RUNTIME_DIR:-/raid/home/jacchang/ix-agentic-runtime-${PORT_BASE}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-/raid/home/jacchang/hf_hub_cache}"
mkdir -p "$AIPERF_RUNTIME_DIR" "$HF_HUB_CACHE"

for kv in "${EXTRA_ENV[@]:-}"; do [ -n "$kv" ] && export "${kv?}"; done

# ---- run-length modes ----------------------------------------------------
TAG_SUFFIX=""
if [ "$FAST" = "1" ]; then
    # 1 warmup request per lane leaves the prefix caches nearly empty, which is
    # exactly what an agentic run is supposed to exercise. Useful only to prove
    # the pipe works end to end.
    export AIPERF_EXPERIMENTAL_FAST=1
    TAG_SUFFIX="${TAG_SUFFIX}-fast"
fi
if [ "$QUICK" = "1" ]; then
    # Half warmup, 10-minute window: conc 16 lands in ~30 min instead of ~100.
    # Under 900s the scenario marks submission_valid=false, so compare these
    # only against other --quick runs.
    export AIPERF_WARMUP_REQUESTS_PER_LANE=5
    export AIPERF_UNSAFE_OVERRIDE=true
    DURATION=600
    TAG_SUFFIX="${TAG_SUFFIX}-quick"
fi
if [ "$SMOKE" = "1" ]; then
    export AIPERF_WARMUP_REQUESTS_PER_LANE=1
    export AIPERF_UNSAFE_OVERRIDE=true
    DURATION=300
    TAG_SUFFIX="${TAG_SUFFIX}-smoke"
fi
export DURATION

# ---- result layout (GLM.sh's convention) ---------------------------------
MODEL_NAME="$(basename "$(dirname "$MODEL_PATH")")_$(basename "$MODEL_PATH")"
DOCKER_FILENAME="$(echo "$DOCKER" | sed 's/\//_/g; s/:/-/g')"
USER_TAG="$TAG"
LOGGED_ROOTS=""
# The tag names the MTP depth and golden AL, which are per concurrency, so each
# point resolves its own result root; the header goes to each root once.
resolve_root() {
    TAG="${USER_TAG:-TP${TP}_EP${EP}-mtp${MTP_STEPS}}"
    [ "$SPEC_DECODING" = "none" ] && TAG="TP${TP}_EP${EP}-nospec"
    # Golden and real points must not share a directory, or the skip-if-done
    # check below would hand back the other mode's result.
    [ "$ACC_MODE" = golden ] && TAG="${TAG}-golden${GOLDEN_AL}"
    # A point that already has a result is skipped, so a backend A/B under the
    # default tag would silently reuse the TileLang numbers.
    if [ -n "$DSA_BACKEND" ] && [ "$DSA_BACKEND" != "tilelang" ]; then
        TAG="${TAG}-dsa-${DSA_BACKEND}"
    fi
    [ "$DCP" -gt 1 ] && TAG="${TAG}-dcp${DCP}"
    TAG="${TAG}${TAG_SUFFIX}"
    ROOT="$BENCH_HOME/results/$MODEL_NAME/$DOCKER_FILENAME/bench-Agentic-$TAG"
    mkdir -p "$ROOT"
    SWEEP_LOG="$ROOT/sweep.log"
    case " $LOGGED_ROOTS " in *" $ROOT "*) return 0 ;; esac
    LOGGED_ROOTS="$LOGGED_ROOTS $ROOT"
    {
        echo "=== $(date -Is) GLM-5.3-Flash AgentX platform=$PLATFORM model=$MODEL_ID ==="
        echo "tag=$TAG tp=$TP ep=$EP dcp=$DCP spec=$SPEC_DECODING steps=$MTP_STEPS acc=$ACC_MODE${GOLDEN_AL:+($GOLDEN_AL)} dsa=${DSA_BACKEND:-recipe}"
        echo "mem_fraction=${USER_MEM_FRACTION:-per-conc} chunked_prefill=${USER_CHUNK:-per-conc} context=${CONTEXT_LENGTH:-native-1M}"
        echo "hicache_size=${USER_HICACHE:-per-conc} hicache_io=${HICACHE_IO:-kernel} mamba_ratio=${USER_MAMBA_RATIO:-per-conc} replayssm=${REPLAYSSM_MODE:-per-conc}"
        echo "duration=$DURATION conc=($CONC_LIST) gpus=${!VISIBLE_VAR:-all}"
        echo "ix=$IX@$(git -C "$IX" rev-parse --short HEAD 2>/dev/null) image=$DOCKER"
        echo "root=$ROOT"
        echo "numa_balancing=$(numa_balancing_state)"
    } | tee -a "$SWEEP_LOG"
}

# The NUMA step below logs into the first point's root.
set -- $CONC_LIST
conc_defaults "$1"
resolve_mtp
resolve_root

if [ "$DRY_RUN" = "1" ]; then
    # The per-concurrency resolvers live inside the sweep loop, so a dry run
    # has to walk the same list or it prints nothing useful.
    echo "--- resolved per concurrency ---"
    printf '%6s %5s %8s %14s %8s %12s %12s %10s %10s %10s\n' conc mtp golden mem_fraction chunk mamba_ratio mamba_slots kv hicache replayssm
    for CONC in $CONC_LIST; do
        conc_defaults "$CONC"
        resolve_mtp
        resolve_replayssm
        export CONC MEM_FRACTION_STATIC CHUNKED_PREFILL_SIZE MAX_MAMBA_CACHE_SIZE
        [ -n "$MAMBA_FULL_MEMORY_RATIO" ] && export MAMBA_FULL_MEMORY_RATIO
        resolve_kv_tier
        printf '%6s %5s %8s %14s %8s %12s %12s %10s %10s %10s\n' "$CONC" "$MTP_STEPS" "${GOLDEN_AL:-real}" \
            "$MEM_FRACTION_STATIC" "$CHUNKED_PREFILL_SIZE" "${MAMBA_FULL_MEMORY_RATIO:-default}" \
            "${MAX_MAMBA_CACHE_SIZE:-ratio}" "$KV_OFFLOADING" "$HICACHE_SIZE" "$REPLAYSSM"
    done
    echo
    echo "--- recipe env (dry run, last concurrency) ---"
    env | grep -E '^(MODEL|TP|EP_SIZE|PP_SIZE|DCP_SIZE|PCP_SIZE|DP_ATTENTION|SPEC_|ACC_MODE|GOLDEN_AL|KV_|HICACHE|TOTAL_CPU_DRAM_GB|MAX_MODEL_LEN|CONTEXT_LENGTH|MAMBA_|MAX_MAMBA|CUDA_GRAPH|DSA_BACKEND|REPLAYSSM|MEM_FRACTION|CHUNKED_|AIPERF_|AGENTIC_|INFMAX_|RUNNER_TYPE|PRECISION|FRAMEWORK|SCENARIO_|DURATION|ENABLE_AGENTX_POWER|REQUIRE_POWER|IS_MULTINODE|DISAGG|EVAL_ONLY|IMAGE|HF_HUB_CACHE|EXTRA_SERVER_ARGS)' | sort
    exit 0
fi

# ---- kernel NUMA auto-balancing ------------------------------------------
# AMD's ROCm system validation asks for numa_balancing=0, and the knob is the
# Linux kernel's, so it applies to the B200 hosts too. It is host-wide and
# lasts until reboot, so it changes the node for everyone on it. Hosts give
# no sudo; a --privileged container's root can write it. A run that cannot
# set it stops here rather than producing numbers under the wrong setting;
# --keep-numa-balancing is the explicit opt-out.
NUMA_BALANCING_WAS=$(numa_balancing_state)
if [ "$KEEP_NUMA_BALANCING" = 0 ] && [ "$NUMA_BALANCING_WAS" != 0 ] && [ "$NUMA_BALANCING_WAS" != n/a ]; then
    (echo 0 > "$NUMA_BALANCING_FILE") 2>/dev/null
    if [ "$(numa_balancing_state)" != 0 ]; then
        {
            echo "ERROR: $NUMA_BALANCING_FILE is $NUMA_BALANCING_WAS and this run could not set it to 0."
            echo "  Set it first, as root in a --privileged container on this host:"
            echo "    docker exec <container> sh -c 'echo 0 > $NUMA_BALANCING_FILE'"
            echo "  or on the host: sudo sh -c 'echo 0 > $NUMA_BALANCING_FILE'"
            echo "  To run with it on deliberately, pass --keep-numa-balancing."
        } | tee -a "$SWEEP_LOG" >&2
        exit 1
    fi
    echo "numa_balancing $NUMA_BALANCING_WAS -> 0 (host-wide; --keep-numa-balancing skips this)" | tee -a "$SWEEP_LOG"
fi

# ---- sweep ---------------------------------------------------------------
for CONC in $CONC_LIST; do
    export CONC
    conc_defaults "$CONC"
    resolve_mtp
    resolve_root
    resolve_replayssm
    export MEM_FRACTION_STATIC CHUNKED_PREFILL_SIZE MAX_MAMBA_CACHE_SIZE
    [ -n "$MAMBA_FULL_MEMORY_RATIO" ] && export MAMBA_FULL_MEMORY_RATIO
    resolve_kv_tier
    export EXP_NAME="glm5.3flash_tp${TP}_conc${CONC}_kv${KV_OFFLOADING}_spec-${SPEC_DECODING}"
    export RESULT_FILENAME="${EXP_NAME}_${PRECISION}_${FRAMEWORK}_tp${TP}-pp1-dcp${DCP}-pcp1-ep${EP}-dpa${DP_ATTENTION}_disagg-${DISAGG}_spec-${SPEC_DECODING}_conc${CONC}_local-${RUNNER_TYPE}"
    export RESULT_DIR="$ROOT/$EXP_NAME"
    export AGENTIC_OUTPUT_DIR="$RESULT_DIR"
    export PORT=$((PORT_BASE + CONC))
    export GPU_METRICS_CSV="$RESULT_DIR/gpu_metrics.csv"
    export SGLANG_TORCH_PROFILER_DIR="$RESULT_DIR"

    if [ -f "$RESULT_DIR/$RESULT_FILENAME.json" ]; then
        echo ">>> conc=$CONC already has a result, skipping." | tee -a "$SWEEP_LOG"
        continue
    fi
    mkdir -p "$RESULT_DIR"

    # A server that outlived the previous point keeps both the port and its
    # share of HBM, and booting on top of it silently halves the KV pool.
    kill_port "$PORT"
    # 4 GiB, not 1: while a HiCache server (hicache 169) runs on the other
    # half of the node, these GPUs show ~1.2 GiB used with no process on them.
    # A leftover server of our own holds ~270 GiB.
    for _ in $(seq 1 60); do
        busy=$(gpu_mem_used_max_mib)
        [ "${busy:-0}" -le 4096 ] && break
        echo "    waiting for GPU reclaim (max used=${busy} MiB)" | tee -a "$SWEEP_LOG"
        sleep 15
    done

    echo ">>> $(date -Is) starting conc=$CONC port=$PORT mem_fraction=$MEM_FRACTION_STATIC chunk=$CHUNKED_PREFILL_SIZE mamba_ratio=${MAMBA_FULL_MEMORY_RATIO:-default} mamba_slots=${MAX_MAMBA_CACHE_SIZE:-ratio} kv=$KV_OFFLOADING hicache=$HICACHE_SIZE replayssm=$REPLAYSSM numa_balancing=$(numa_balancing_state)" | tee -a "$SWEEP_LOG"
    echo "    -> $RESULT_DIR" | tee -a "$SWEEP_LOG"
    bash "$RECIPE" > "$RESULT_DIR/recipe.log" 2>&1
    rc=$?
    echo ">>> $(date -Is) conc=$CONC exit=$rc" | tee -a "$SWEEP_LOG"

    # The two numbers that decide whether the hybrid memory split is sane: the
    # full-attention token pool and the KDA state slot count. Both move with
    # --mamba-ratio, and neither appears in the result JSON. The DSA line is the
    # backend the server actually resolved, which the flag alone does not prove.
    grep -hoE 'KV Cache is allocated.*|max_mamba_cache_size=[0-9]+|Memory pool end.*|Set DSA backends.*' \
        "$RESULT_DIR/server.log" 2>/dev/null | sort -u | sed 's/^/    /' | tee -a "$SWEEP_LOG"

    # The recipe leaves the server up when it exits non-zero mid-flight.
    kill_server_on_port "$PORT"
    sleep 30
done

for root in $LOGGED_ROOTS; do
    echo "=== $(date -Is) sweep done: $root ===" | tee -a "$root/sweep.log"
done
