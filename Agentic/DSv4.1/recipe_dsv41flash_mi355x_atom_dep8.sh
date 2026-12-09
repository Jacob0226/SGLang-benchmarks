#!/usr/bin/env bash
# DeepSeek-V4.1-Flash AgentX server for MI355X / ATOM, DEP8, inside rocm/atom-dev:nightly_202612050750 (ATOM
# 55f811b4c). Flags and env are InferenceX dsv41flash/atom/mi355x-fp4-mtp/agentic.yaml override_dep8_c128..c512 (the
# four are identical apart from CONC) plus the golden DSpark acceptance 3.51 srt-slurm adds. The AToMesh frontend
# is skipped: the client talks to the engine's OpenAI server, which routes over the DP ranks itself (share_cache).
# Started by ix_agentx_dsv41flash.sh --framework atom; writes $RESULT_DIR/READY once healthy.
# Measured here (1h, golden AL): c512 383,628 tok/s/GPU at P90 170.0 (InferenceX 385,392 / 172.1).
#
# OFFLOAD=1 (default, as the recipe) starts a Mooncake master and two NUMA-bound 256 GiB Store owners first.
set -u
: "${RESULT_DIR:?RESULT_DIR}"
MODEL_PATH=${MODEL_PATH:-/shared_nfs/models/deepseek-ai/DeepSeek-V4.1-Flash}
PORT=${PORT:-8000}
OFFLOAD=${OFFLOAD:-1}
MC_PROTO=${MC_PROTO:-rdma}
# This VM puts each NUMA domain's 4 GPUs and 4 ionic NICs (plus a mlx5_0 front-end NIC) at equal PCI depth, so
# ATOM cannot pair them itself; ionic_N sits beside GPU N, so list them in GPU-ordinal order.
RDMA_DEVS=${RDMA_DEVS:-ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7}
GID_INDEX=${GID_INDEX:-1}
NODE_IP=${NODE_IP:-$(python3 -c "import socket; s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('10.255.255.255', 1)); print(s.getsockname()[0])")}
[ -n "$NODE_IP" ] || { echo "no node IP" >&2; exit 1; }
NUMA=/app/ATOM/.github/scripts/atomesh/numa_exec.py
mkdir -p "$RESULT_DIR"
fail() { echo "$(date -Is) $*" | tee "$RESULT_DIR/FAILED" >&2; exit 1; }
ulimit -l unlimited 2>/dev/null || ulimit -S -l "$(ulimit -H -l)"
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null; wait' INT TERM EXIT

if [ "$OFFLOAD" = 1 ]; then
  MC_ENV=(HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 MC_NUM_QP_PER_EP=1 MC_GID_INDEX=$GID_INDEX)
  env "${MC_ENV[@]}" python3 $NUMA 1 mooncake_master --rpc_port=26051 --rpc_thread_num=32 \
    --enable_http_metadata_server=true --http_metadata_server_host=0.0.0.0 --http_metadata_server_port=26080 \
    --metrics_port=26090 --default_kv_lease_ttl=10000 --eviction_high_watermark_ratio=0.90 --eviction_ratio=0.05 \
    --allocation_strategy=random --memory_allocator=offset --client_ttl=10 > "$RESULT_DIR/mc_master.log" 2>&1 &
  PIDS+=($!)
  master_up() { (exec 3<>/dev/tcp/127.0.0.1/26051) 2>/dev/null; }
  for _ in $(seq 1 60); do master_up && break; sleep 5; done
  master_up || fail "mooncake master not up"
  # The weights' page cache leaves a NUMA node too little free memory to compact 256 GiB in time.
  python3 /app/ATOM/.github/scripts/atomesh/drop_page_cache.py "$MODEL_PATH" >> "$RESULT_DIR/thp_compact.log" 2>&1
  for n in 0 1; do
    # ionic refuses the owner's MR on 4 KiB pages; compact the node into huge-page blocks first (ATOM's own helper).
    python3 $NUMA $n /app/ATOM/.github/scripts/atomesh/compact_huge_pages.py 256 >> "$RESULT_DIR/thp_compact.log" 2>&1
    env "${MC_ENV[@]}" GLIBC_TUNABLES=glibc.malloc.hugetlb=1 MC_MAX_MR_SIZE=68719476736 MC_TCP_BIND_ADDRESS=$NODE_IP \
      python3 $NUMA $n mooncake_client --host=$NODE_IP --port=$((26052 + n)) --master_server_address=127.0.0.1:26051 \
      --metadata_server=http://127.0.0.1:26080/metadata --protocol=$MC_PROTO --device_names=$RDMA_DEVS \
      --global_segment_size=274877906944 --local_buffer_size=0 --threads=4 > "$RESULT_DIR/mc_owner$n.log" 2>&1 &
    PIDS+=($!)
  done
  for n in 0 1; do
    for _ in $(seq 1 360); do grep -q "Starting real client service" "$RESULT_DIR/mc_owner$n.log" && break; sleep 5; done
    grep -q "Starting real client service" "$RESULT_DIR/mc_owner$n.log" || fail "mooncake owner $n not up"
  done
  export ATOM_KV_OFFLOAD=mooncake_store
  export ATOM_KV_OFFLOAD_EXTRA_CONFIG="{\"mooncake_store.master\":\"127.0.0.1:26051\",\"mooncake_store.metadata\":\"http://127.0.0.1:26080/metadata\",\"mooncake_store.protocol\":\"$MC_PROTO\",\"mooncake_store.rdma_devices\":\"$RDMA_DEVS\",\"mooncake_store.load_pool_mib\":1024,\"mooncake_store.save_pool_mib\":256}"
  export MOONCAKE_DISABLE_HIP_DMABUF=0 MC_NUM_QP_PER_EP=1 MC_MAX_MR_SIZE=1073741824 MC_GID_INDEX=$GID_INDEX
  export MC_ENABLE_DEST_DEVICE_AFFINITY=1 OFFLOAD_MIN_LOAD_TOKENS=512 OFFLOAD_MIN_SAVE_TOKENS=512 OFFLOAD_MAX_PENDING_SAVES=8
else
  echo "$(date -Is) warming page cache for $MODEL_PATH"
  find "$MODEL_PATH" -maxdepth 1 -name '*.safetensors' -print0 | xargs -0 -P 24 -I{} dd if={} of=/dev/null bs=16M status=none
fi

export OMP_NUM_THREADS=4 ATOM_NUMA_BIND=0 ATOM_DISABLE_MMAP=true AITER_LOG_LEVEL=WARNING
export GPU_MAX_HW_QUEUES=5 MORI_SHMEM_HEAP_SIZE=16G ATOM_DP_SESSION_AFFINITY=0 ATOM_DP_LB_REQ_EQUIV=512
export ATOM_ENABLE_PREFILL_DELAYER=1 ATOM_PREFILL_DECODE_INTERVAL=0 ATOM_FRONTEND_PREFIX_HASH=1 ATOM_DP_LM_HEAD_MODE=off
export ATOM_PRELOAD=0 AITER_MEGA_SHARED_IN=1 ATOM_GRAPH_SIDE_STREAMS=0 HF_HUB_OFFLINE=1
# RCCL's IB transport segfaults in ncclCommInitRank against the host ionic libraries mounted for Mooncake;
# a single node only needs XGMI.
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
SPEC_AL=()
[ "${ACC_MODE:-golden}" = golden ] && SPEC_AL=(--spec-decode-acceptance-length "${GOLDEN_AL:-3.51}")
PROF=()
[ -n "${PROFILE_DIR:-}" ] && PROF=(--torch-profiler-dir "$PROFILE_DIR")
EXTRA=()
[ -n "${EXTRA_SERVER_ARGS:-}" ] && read -r -a EXTRA <<< "$EXTRA_SERVER_ARGS"
CAPTURE='[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,56,64,72,80,96,128]'
SERVER_CMD=(
  python3 -m atom.entrypoints.openai_server --model "$MODEL_PATH" --host 0.0.0.0 --server-port "$PORT" -tp 8
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --trust-remote-code --kv_cache_dtype fp8 --index-cache-dtype fp4
  --gpu-memory-utilization 0.9 --max-num-batched-tokens 16384 --attn-prefill-chunk-size 16384 --enable_prefix_caching
  --block-size 16 --state-checkpoint-interval-tokens 8192 --level 3 --cudagraph-mode FULL --cudagraph-capture-sizes "$CAPTURE"
  --method dspark --num-speculative-tokens 5 "${SPEC_AL[@]}" --tool-call-parser dsml_v41
  --timeout-keep-alive 900 --enable-dp-attention --enable-expert-parallel --moe-backend mega --prefill-admit-policy adaptive
  --api-server-count 4 --dp-load-balance share_cache --dp-share-cache-lockstep --enable-eplb
  --eplb-config '{"num_redundant_experts":0,"load_window_size":200,"rebalance_interval":800,"rebalance_layers_per_chunk":4}'
  "${PROF[@]}" "${EXTRA[@]}"
)
printf '%q ' "${SERVER_CMD[@]}" > "$RESULT_DIR/atom_command.txt"; echo >> "$RESULT_DIR/atom_command.txt"
env | grep -E '^(ATOM_|AITER_|MORI_|MC_|OFFLOAD_|MOONCAKE_|NCCL_|GPU_MAX)' | sort > "$RESULT_DIR/env.txt"
"${SERVER_CMD[@]}" > "$RESULT_DIR/server.log" 2>&1 &
SERVER=$!
PIDS+=($SERVER)
for _ in $(seq 1 720); do
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && break
  kill -0 $SERVER 2>/dev/null || fail "server exited, see $RESULT_DIR/server.log"
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 || fail "server not ready after 1 h"
echo "$(date -Is) READY server :$PORT offload=$OFFLOAD proto=$MC_PROTO" | tee "$RESULT_DIR/READY"
wait $SERVER
