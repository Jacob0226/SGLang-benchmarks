#!/usr/bin/env bash
# DeepSeek-V4.1-Flash AgentX server for MI355X / vLLM, DEP8 (TP1 x DP8, EP8) + vllm-router, inside
# vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616. It is the image's /opt/dsv41f/bin/dsv41f-stack, i.e. the flags of
# InferenceX dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml override_dep8_c256/c512/c1024 (mori all2all, aiter_mega_moe,
# fp8_e4m3 KV, expert_plan_S49, max-num-batched-tokens 32768, prefill-schedule-interval 96 delayer 5000 ms,
# max-num-seqs 128, 160 at c1024; DSpark 5 with synthetic acceptance 3.51), with the weights read from MODEL_PATH
# instead of the HF cache. Started by ix_agentx_dsv41flash.sh --framework vllm; writes $RESULT_DIR/READY.
# Measured here (1h): c1024 516,318 tok/s/GPU at P90 32.1 (InferenceX 515,633 / 32.7).
set -u
: "${CONC:?CONC}" "${RESULT_DIR:?RESULT_DIR}"
MODEL_PATH=${MODEL_PATH:-/shared_nfs/models/deepseek-ai/DeepSeek-V4.1-Flash}
SERVER_PORT=${SERVER_PORT:-6100}
PORT=${PORT:-8000}
mkdir -p "$RESULT_DIR"
fail() { echo "$(date -Is) $*" | tee "$RESULT_DIR/FAILED" >&2; exit 1; }
[ "${ACC_MODE:-golden}" = golden ] || fail "the image's dsv41f-serve always uses synthetic acceptance 3.51"
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
export PATH=/opt/venvs/router/bin:$PATH HF_HUB_OFFLINE=1
echo "$(date -Is) warming page cache for $MODEL_PATH"
find "$MODEL_PATH" -maxdepth 1 -name '*.safetensors' -print0 | xargs -0 -P 24 -I{} dd if={} of=/dev/null bs=16M status=none
SERVE=/tmp/dsv41f-serve-local
sed -e "s#exec vllm serve deepseek-ai/DeepSeek-V4.1-Flash --host 0.0.0.0 --port 6100#exec vllm serve $MODEL_PATH --host 0.0.0.0 --port $SERVER_PORT#" \
  /opt/dsv41f/bin/dsv41f-serve > "$SERVE"
grep -q "vllm serve $MODEL_PATH" "$SERVE" || fail "could not patch dsv41f-serve"
chmod +x "$SERVE"
cp "$SERVE" "$RESULT_DIR/dsv41f-serve.txt"
EXTRA=()
[ -n "${EXTRA_SERVER_ARGS:-}" ] && read -r -a EXTRA <<< "$EXTRA_SERVER_ARGS"
CONC=$CONC "$SERVE" "${EXTRA[@]}" > "$RESULT_DIR/server.log" 2>&1 &
SERVER=$!
# vllm-router 0.1.14 listens with a backlog of 128, which resets connections in the AgentX warm-up burst.
env LD_PRELOAD=/opt/dsv41f/lib/listen_backlog_shim.so LISTEN_BACKLOG_MIN=4096 \
  vllm-router --worker-urls "http://127.0.0.1:$SERVER_PORT" --host 0.0.0.0 --port "$PORT" \
  --intra-node-data-parallel-size 8 --worker-startup-timeout-secs 3600 --policy consistent_hash \
  --prometheus-host 127.0.0.1 --prometheus-port 18000 --request-timeout-secs 14400 --disable-retries \
  > "$RESULT_DIR/router.log" 2>&1 &
ROUTER=$!
trap 'kill $SERVER $ROUTER 2>/dev/null; wait' INT TERM EXIT
for _ in $(seq 1 720); do
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && break
  kill -0 $SERVER 2>/dev/null || fail "server exited, see $RESULT_DIR/server.log"
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 || fail "router not ready after 1 h"
echo "$(date -Is) READY router :$PORT server :$SERVER_PORT" | tee "$RESULT_DIR/READY"
wait $SERVER
