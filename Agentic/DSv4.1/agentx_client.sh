#!/usr/bin/env bash
# AgentX client (InferenceX benchmark_lib.sh, the aiperf invocation of the run-sweep workflow) against a server that
# is already up. Runs in the SGLang container, which holds the aiperf runtime, for all three frameworks.
# usage: CONC=512 PORT=6767 METRICS_URL=http://localhost:6768/metrics METRIC_PREFIX=sglang: RESULT_DIR=/dir \
#        RESULT_FILENAME=name [DURATION=3600] bash agentx_client.sh
# TP=8 / EP_SIZE=8 is result metadata; per_gpu throughput divides by those 8 GPUs whatever the server layout.
# AIPERF_WARMUP_REQUESTS_PER_LANE / AIPERF_UNSAFE_OVERRIDE (--quick, --smoke) pass through from the driver.
set -eo pipefail
CONC=${CONC:?CONC}
PORT=${PORT:?PORT}
METRICS_URL=${METRICS_URL:?METRICS_URL}
RESULT_DIR=${RESULT_DIR:?RESULT_DIR}
RESULT_FILENAME=${RESULT_FILENAME:?RESULT_FILENAME}
DURATION=${DURATION:-3600}
INFX=${INFX:-/home/jacchang/InferenceX}
RUNTIME_ROOT=${RUNTIME_ROOT:?RUNTIME_ROOT (set by ix_agentx_dsv41flash.sh)}
MODEL=deepseek-ai/DeepSeek-V4.1-Flash
MODEL_PATH=${MODEL_PATH:-/shared_nfs/models/deepseek-ai/DeepSeek-V4.1-Flash}
[ -d /shared_nfs/hf_cache ] && _hf=/shared_nfs/hf_cache || _hf=$HOME/.cache/huggingface
export HF_HOME=${HF_HOME:-$_hf} HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME:-$_hf}/hub}
source "$INFX/benchmarks/runtime_settings.sh"
unset SGLANG_TORCH_PROFILER_DIR VLLM_TORCH_PROFILER_DIR
export IS_MULTINODE=false REQUIRE_POWER=0 ENABLE_AGENTX_POWER=0 AIPERF_EXPERIMENTAL_FAST=0
mkdir -p "$RESULT_DIR"
ulimit -n 65535
export MODEL MODEL_PATH MODEL_PREFIX=dsv41flash TP=8 EP_SIZE=8 CONC DURATION PORT DP_ATTENTION=true
# Result metadata only: the server's offload is set by its recipe. dram would need KV_OFFLOAD_BACKEND(_METADATA) and
# TOTAL_CPU_DRAM_GB for InferenceX's checks; ATOM's 12-08 runs reported none and matched InferenceX.
export IS_AGENTIC=1 KV_OFFLOADING=none TOTAL_CPU_DRAM_GB=0 EVAL_ONLY=false SPEC_DECODING=mtp
export RESULT_DIR AGENTIC_OUTPUT_DIR=$RESULT_DIR RESULT_FILENAME
export WEKA_LOADER_OVERRIDE=semianalysis_cc_traces_weka_062126 AGENTIC_WARMUP_GRACE_PERIOD=3600
export AIPERF_HTTP_TCP_USER_TIMEOUT=900000 AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=true
export AIPERF_SERVER_URL=http://localhost:$PORT AIPERF_SERVER_METRICS_URLS=$METRICS_URL
export AIPERF_REQUIRED_SERVER_METRIC_PREFIX=${METRIC_PREFIX:?METRIC_PREFIX}
export INFMAX_CONTAINER_WORKSPACE=$INFX AIPERF_PYTHON_VERSION=3.11
# benchmark_lib.sh resets AIPERF_DEPS_READY=0 when sourced, so every run rm -rf's and rebuilds this venv: a runtime
# shared by two nodes deletes the other node's interpreter mid-run (its result json is then never written).
export AIPERF_RUNTIME_DIR=$RUNTIME_ROOT/p$PORT AIPERF_VENV=$RUNTIME_ROOT/p$PORT/venv
export AIPERF_UV_INSTALL_DIR=$AIPERF_RUNTIME_DIR/uv/bin AIPERF_UV_CACHE_DIR=$AIPERF_RUNTIME_DIR/uv-cache
if [ ! -d "$AIPERF_RUNTIME_DIR/uv" ] && [ -d "$RUNTIME_ROOT/uv" ]; then
  mkdir -p "$AIPERF_RUNTIME_DIR" && cp -al "$RUNTIME_ROOT/uv" "$RUNTIME_ROOT/uv-cache" "$AIPERF_RUNTIME_DIR/" 2>/dev/null || true
fi
source "$INFX/benchmarks/benchmark_lib.sh"
resolve_trace_source
install_agentic_deps
build_replay_cmd "$RESULT_DIR"
[[ "$REPLAY_CMD" == *" --server-metrics "* ]] || REPLAY_CMD+=" --server-metrics ${AIPERF_SERVER_METRICS_URLS}"
run_agentic_replay_and_write_outputs "$RESULT_DIR"
