#!/usr/bin/env bash
# InferenceX AgentX sweep for DeepSeek-V4.1-Flash FP4 on 8 x MI355X, DEP8, with SGLang, ATOM or vLLM.
#
# Run this ON THE HOST (not in a container): each framework has its own image, so the driver creates or reuses its
# container, starts the framework's recipe in it (docker exec -d), waits for READY, then runs the InferenceX client
# (agentx_client.sh) in the SGLang container, which holds the aiperf runtime for all three. Results go to
# $BENCH_HOME/results/deepseek-ai_DeepSeek-V4.1-Flash/<image>/bench-Agentic-<tag>/c<conc>/ as for GLM-5.3-Flash.
#
#   framework  image                                           recipe                              default conc
#   sglang     rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261202 + stack recipe_dsv41flash_mi355x_sglang_dep8  256 384 512 1024
#   atom       rocm/atom-dev:nightly_202612050750              recipe_dsv41flash_mi355x_atom_dep8    128 256 384 512
#   vllm       vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616 recipe_dsv41flash_mi355x_vllm_dep8   256 512 1024
# ATOM and vLLM use the InferenceX recipe flags (override_dep8_c*); SGLang uses our best settings (see its recipe).
# Throughput runs simulate the golden DSpark acceptance length 3.51 on all three.
#
#   ./ix_agentx_dsv41flash.sh --conc 512                         # SGLang c512, 1 h
#   ./ix_agentx_dsv41flash.sh --framework atom --conc 512        # ATOM c512 (Mooncake Store 2 x 256 GiB)
#   ./ix_agentx_dsv41flash.sh --framework vllm --conc 1024       # vLLM c1024
#   ./ix_agentx_dsv41flash.sh --gate gsm8k                       # SGLang GSM8K 1319 questions, real verification
#   ./ix_agentx_dsv41flash.sh --conc 512 --no-eplb               # static EPLB off (default: on at c256-c512, see recipe)
#   ./ix_agentx_dsv41flash.sh --conc 384 --hicache               # HiCache on (default: off at c256-c512)
#   ./ix_agentx_dsv41flash.sh --conc 512 --env QNORM_KSTORE=1     # q norm + K store fused (patches/0005, off by default)
#   ./ix_agentx_dsv41flash.sh --conc 512 --pdi 56                # override the per-conc prefill-decode interval
#   ./ix_agentx_dsv41flash.sh --conc 512 --no-k12                # K1 + K2 kernels off (A/B)
#   ./ix_agentx_dsv41flash.sh --conc 512 --env SGLANG_HIP_DSV41_MEGA_MHC=0 --server-arg "--foo 1" --tag my_ab
#   ./ix_agentx_dsv41flash.sh --quick --conc 512                 # 10 min window, half warmup (compare to --quick only)
#   ./ix_agentx_dsv41flash.sh --smoke --conc 256                 # 5 min plumbing check
#   ./ix_agentx_dsv41flash.sh --no-bench --conc 512              # bring the server up and leave it (profiling)
#   ./ix_agentx_dsv41flash.sh --stop [--framework atom]          # stop a server left up
#   ./ix_agentx_dsv41flash.sh --dry-run --conc 512               # print the resolved env and commands, start nothing
# A 1 h point takes ~1 h 45 min (load + warmup + window). Detach it from the login shell, e.g.
#   setsid nohup ./ix_agentx_dsv41flash.sh --conc 512 > ~/dsv41_c512.log 2>&1 &
# Containers: SGLANG_CONTAINER (${USER}_dsv41_1203), ATOM_CONTAINER (${USER}_atom_1208), VLLM_CONTAINER
# (${USER}_vllm_1204); images override with SGLANG_IMAGE / ATOM_IMAGE / VLLM_IMAGE. SGLANG_RECIPE picks another SGLang
# recipe; SGLANG_NO_STACK=1 runs the image as is (no setup_sglang_stack.sh). IX is an InferenceX checkout
# at bee3405ca (default ~/InferenceX).
set -uo pipefail

usage() { sed -n '2,38p' "$0"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH_HOME=${BENCH_HOME:-$(dirname "$(dirname "$HERE")")}
MODEL_PATH=${MODEL_PATH:-/shared_nfs/models/deepseek-ai/DeepSeek-V4.1-Flash}
IX=${IX:-$HOME/InferenceX}
# One aiperf runtime a node: the client rebuilds its venv every run (see agentx_client.sh).
# Without Jacob's /shared_nfs, everything (runtime, dry-run scratch) lives under BENCH_HOME; set MODEL_PATH too.
if [ -w "/shared_nfs/$USER" ]; then SCRATCH=/shared_nfs/$USER; else SCRATCH=$BENCH_HOME/scratch; mkdir -p "$SCRATCH"; fi
RUNTIME_ROOT=${RUNTIME_ROOT:-$SCRATCH/agentx-runtime-dsv41-$(hostname -s)}
SGLANG_IMAGE=${SGLANG_IMAGE:-rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261202}
SGLANG_CONTAINER=${SGLANG_CONTAINER:-${USER}_dsv41_1203}
ATOM_IMAGE=${ATOM_IMAGE:-rocm/atom-dev:nightly_202612050750}
ATOM_CONTAINER=${ATOM_CONTAINER:-${USER}_atom_1208}
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616}
VLLM_CONTAINER=${VLLM_CONTAINER:-${USER}_vllm_1204}

FRAMEWORK=sglang
CONC_LIST=""
DURATION=3600
TAG=""
QUICK=0; SMOKE=0; DRY_RUN=0; NO_BENCH=0; STOP=0
GATE=""
EPLB=""  # empty: the recipe decides per conc (on at c256-c512)
HICACHE=""  # empty: the recipe decides per conc (off at c256-c512)
EPLB_MAP=${EPLB_MAP:-$HERE/eplb/c512_map_all.pt}
PDI=""
K12=1
ACC_MODE=golden
GOLDEN_AL=3.51
OFFLOAD=1
EXTRA_SERVER_ARGS=""
EXTRA_ENV=()
while [ $# -gt 0 ]; do
  case "$1" in
    --framework)  FRAMEWORK="$2"; shift 2 ;;
    --conc)       CONC_LIST="$CONC_LIST $2"; shift 2 ;;
    --duration)   DURATION="$2"; shift 2 ;;
    --tag)        TAG="$2"; shift 2 ;;
    --quick)      QUICK=1; shift ;;
    --smoke)      SMOKE=1; shift ;;
    --gate)       GATE="$2"; shift 2 ;;
    --eplb)       EPLB=1; shift ;;
    --no-eplb)    EPLB=0; shift ;;
    --hicache)    HICACHE=1; shift ;;
    --no-hicache) HICACHE=0; shift ;;
    --eplb-map)   EPLB=1; EPLB_MAP="$2"; shift 2 ;;
    --pdi)        PDI="$2"; shift 2 ;;
    --no-k12)     K12=0; shift ;;
    --no-offload) OFFLOAD=0; shift ;;
    --golden-al)  GOLDEN_AL="$2"; shift 2 ;;
    --server-arg) EXTRA_SERVER_ARGS="$EXTRA_SERVER_ARGS $2"; shift 2 ;;
    --env)        EXTRA_ENV+=("$2"); shift 2 ;;
    --no-bench)   NO_BENCH=1; shift ;;
    --stop)       STOP=1; shift ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)    usage ;;
    *) echo "unknown argument: $1"; usage ;;
  esac
done
log() { echo "$(date -Is) $*"; }
die() { log "$*"; exit 1; }

case "$FRAMEWORK" in
  sglang)
    IMAGE=$SGLANG_IMAGE; CONTAINER=$SGLANG_CONTAINER; RECIPE=${SGLANG_RECIPE:-recipe_dsv41flash_mi355x_sglang_dep8.sh}
    PORT=6767; METRICS_URL=http://localhost:6768/metrics; METRIC_PREFIX=sglang:; PORTS="6767|6768|16767"
    LAYOUT=tp8-ep8-dpa; DEF_CONC="256 384 512 1024"; KV_OFFLOADING=none ;;
  atom)
    IMAGE=$ATOM_IMAGE; CONTAINER=$ATOM_CONTAINER; RECIPE=recipe_dsv41flash_mi355x_atom_dep8.sh
    PORT=8000; METRICS_URL=http://localhost:8000/metrics; METRIC_PREFIX=atom:; PORTS="8000|26051|26080"
    LAYOUT=tp8-ep8-dpa; DEF_CONC="128 256 384 512"; KV_OFFLOADING=dram
    [ "$OFFLOAD" = 1 ] || KV_OFFLOADING=none ;;
  vllm)
    IMAGE=$VLLM_IMAGE; CONTAINER=$VLLM_CONTAINER; RECIPE=recipe_dsv41flash_mi355x_vllm_dep8.sh
    PORT=8000; METRICS_URL=http://localhost:6100/metrics; METRIC_PREFIX=vllm:; PORTS="6100|8000|18000"
    LAYOUT=tp1-dp8-ep8; DEF_CONC="256 512 1024"; KV_OFFLOADING=none ;;
  *) die "--framework must be sglang, atom or vllm" ;;
esac
if [ "$FRAMEWORK" != sglang ] && { [ -n "$GATE" ] || [ "$EPLB" = 1 ] || [ -n "$PDI" ] || [ "$K12" = 0 ]; }; then
  die "--gate / --eplb / --pdi / --no-k12 are SGLang options"
fi
[ -z "$GATE" ] || [ "$GATE" = gsm8k ] || die "--gate supports gsm8k"
[ -n "$GATE" ] && ACC_MODE=real
CONC_LIST=${CONC_LIST:-$DEF_CONC}
[ -n "$GATE" ] && read -r CONC_LIST _ <<< "$CONC_LIST"

gpus_busy() { rocm-smi --showmemuse 2>/dev/null | grep "VRAM%" | awk '{print $NF}' | grep -qv '^0$'; }
container_running() { [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = true ]; }

stop_stack() {
  case "$FRAMEWORK" in
    sglang) docker exec -e PORT=$PORT "$CONTAINER" bash "$HERE/kill_sglang.sh" ;;
    atom)
      # Bracketed patterns keep pkill -f from matching the bash -c that carries them.
      docker exec "$CONTAINER" bash -c 'pkill -f "[r]ecipe_dsv41flash_mi355x_atom"; pkill -f "[a]tom.entrypoints";
        pkill -f "[m]ooncake_"; sleep 10; pkill -9 -f "[a]tom.entrypoints"; pkill -9 -f "[m]ooncake_";
        pkill -9 -f "[m]ultiprocessing"' 2>/dev/null ;;
    vllm)
      local p='[r]ecipe_dsv41flash_mi355x_vllm|[d]sv41f-serve-local|[v]llm serve|[v]llm-router|[v]llm::router|[V]LLM::|[E]ngineCore'
      docker exec "$CONTAINER" bash -c "pkill -9 -f '$p'" 2>/dev/null ;;
  esac
  # The ports close before the GPU memory is released; a server started in between fails to allocate.
  for _ in $(seq 1 90); do
    ! ss -ltn | grep -qE ":($PORTS) " && ! gpus_busy && return 0
    [ "$FRAMEWORK" = vllm ] && docker exec "$CONTAINER" bash -c "pkill -9 -f '$p'" 2>/dev/null
    sleep 2
  done
  log "ports or GPU memory still in use after stopping $FRAMEWORK"
  return 1
}

ensure_container() {  # name image [extra docker run args]
  local name=$1 image=$2; shift 2
  container_running "$name" && return 0
  log "creating container $name from $image"
  docker rm -f "$name" > /dev/null 2>&1
  # The scripts, results and InferenceX must be visible at the same paths inside.
  local mounts=() d
  [ -d /shared_nfs ] && mounts+=(-v /shared_nfs:/shared_nfs)
  for d in "$HOME" "$BENCH_HOME" "$IX"; do
    case "$d/" in /shared_nfs/*|"$HOME"/?*) continue ;; esac
    mounts+=(-v "$d:$d")
  done
  docker run -d --name "$name" --network=host --ipc=host \
    --device=/dev/kfd --device=/dev/dri --group-add video \
    --cap-add=IPC_LOCK --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --security-opt label=disable \
    --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
    "${mounts[@]}" "$@" \
    --entrypoint sleep "$image" infinity > /dev/null || die "docker run $name failed"
}

ensure_containers() {
  # The client always runs in the SGLang container.
  ensure_container "$SGLANG_CONTAINER" "$SGLANG_IMAGE" --shm-size=64g
  if [ "$FRAMEWORK" = sglang ] && [ "${SGLANG_NO_STACK:-0}" = 1 ]; then
    :
  elif [ "$FRAMEWORK" = sglang ]; then
    docker exec ${STACK_TAR:+-e STACK_TAR="$STACK_TAR"} "$SGLANG_CONTAINER" bash "$HERE/setup_sglang_stack.sh" || die "setup_sglang_stack.sh failed"
  elif [ "$FRAMEWORK" = atom ]; then
    # The image's ionic verbs provider does not speak the host driver's ABI; mount the host's, as ATOM's
    # atom/mesh/scripts/docker_start.sh nic_mount_flags does for ionic.
    local nic=() ibv lib real
    ibv=$(readlink -f /usr/lib/x86_64-linux-gnu/libibverbs.so.1)
    [ -f "$ibv" ] && nic+=(-v "$ibv:/lib/x86_64-linux-gnu/libibverbs.so.1:ro")
    for lib in /usr/local/lib/libionic*.so /usr/lib/x86_64-linux-gnu/libionic*.so; do
      [ -f "$lib" ] || continue
      real=$(readlink -f "$lib")
      nic+=(-v "$real:$real:ro" -v "$lib:/usr/lib/x86_64-linux-gnu/$(basename "$lib"):ro")
    done
    for lib in /usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav*.so; do [ -f "$lib" ] && nic+=(-v "$lib:$lib:ro"); done
    [ -d /etc/libibverbs.d ] && nic+=(-v /etc/libibverbs.d:/etc/libibverbs.d:ro)
    ensure_container "$ATOM_CONTAINER" "$ATOM_IMAGE" --shm-size=128g "${nic[@]}" --device=/dev/infiniband \
      --cap-add=NET_ADMIN --ulimit stack=67108864
  else
    ensure_container "$VLLM_CONTAINER" "$VLLM_IMAGE" --shm-size=64g
  fi
}

if [ "$STOP" = 1 ]; then
  stop_stack && log "$FRAMEWORK stopped"
  exit $?
fi

# ---- result layout (GLM5.3-Flash/ix_agentx_glm53flash.sh's convention) -------------------------------------------
MODEL_NAME="$(basename "$(dirname "$MODEL_PATH")")_$(basename "$MODEL_PATH")"
DOCKER_FILENAME="$(echo "$IMAGE" | sed 's/\//_/g; s/:/-/g')"
[ "$FRAMEWORK" = sglang ] && [ "${SGLANG_NO_STACK:-0}" != 1 ] && DOCKER_FILENAME="${DOCKER_FILENAME}_dsv41stack"
if [ -z "$TAG" ]; then
  TAG="DEP8-${FRAMEWORK}-dspark5"
  [ "$ACC_MODE" = golden ] && TAG="$TAG-golden$GOLDEN_AL"
  [ -n "$GATE" ] && TAG="$TAG-$GATE"
  [ "$EPLB" = 1 ] && TAG="$TAG-eplb"; [ "$EPLB" = 0 ] && TAG="$TAG-noeplb"
  [ "$K12" = 0 ] && TAG="$TAG-nok12"
  [ -n "$PDI" ] && TAG="$TAG-pdi$PDI"
  [ "$FRAMEWORK" = atom ] && [ "$OFFLOAD" = 0 ] && TAG="$TAG-nooffload"
  # A point that already has a result is skipped, so an A/B under the default tag would hand back the baseline.
  if [ -n "$EXTRA_SERVER_ARGS" ] || [ ${#EXTRA_ENV[@]} -gt 0 ]; then
    TAG="$TAG-x$(echo "$EXTRA_SERVER_ARGS ${EXTRA_ENV[*]}" | md5sum | cut -c1-6)"
  fi
fi
[ "$QUICK" = 1 ] && { export AIPERF_WARMUP_REQUESTS_PER_LANE=5 AIPERF_UNSAFE_OVERRIDE=true; DURATION=600; TAG="$TAG-quick"; }
[ "$SMOKE" = 1 ] && { export AIPERF_WARMUP_REQUESTS_PER_LANE=1 AIPERF_UNSAFE_OVERRIDE=true; DURATION=300; TAG="$TAG-smoke"; }
ROOT="$BENCH_HOME/results/$MODEL_NAME/$DOCKER_FILENAME/bench-Agentic-$TAG"
SWEEP_LOG="$ROOT/sweep.log"

# Env the recipe sees (docker exec -e); anything from --env goes last so it wins.
recipe_env() {  # conc result_dir
  local e=(-e CONC="$1" -e RESULT_DIR="$2" -e MODEL_PATH="$MODEL_PATH" -e PORT="$PORT" -e ACC_MODE="$ACC_MODE"
           -e GOLDEN_AL="$GOLDEN_AL" -e EXTRA_SERVER_ARGS="$EXTRA_SERVER_ARGS")
  case "$FRAMEWORK" in
    sglang) e+=(-e K12="$K12" -e EPLB="$EPLB" -e EPLB_MAP="$EPLB_MAP" -e GATE="$GATE")
            [ -n "$HICACHE" ] && e+=(-e HICACHE="$HICACHE")
            [ -n "$PDI" ] && e+=(-e PDI="$PDI") ;;
    atom)   e+=(-e OFFLOAD="$OFFLOAD") ;;
  esac
  local kv
  for kv in "${EXTRA_ENV[@]}"; do e+=(-e "$kv"); done
  printf '%s\n' "${e[@]}"
}

summarize() {  # result json
  python3 - "$1" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); r = d["request_metrics"]; L = r["latency"]
print(f"    TTT/GPU {r['throughput']['per_gpu']['total_tput_tps']:,.0f}  P90 intvty {L['intvty']['p90']:.1f}  "
      f"QPS {r['qps']['mean']:.2f}  TTFT p50/p90 {L['ttft']['p50']:.2f}/{L['ttft']['p90']:.2f} s  "
      f"TPOT {L['tpot']['mean']*1e3:.1f} ms  ok/err {d['num_requests_successful']}/{d['request_accounting']['records_error_dropped']}")
EOF
}

if [ "$DRY_RUN" = 1 ]; then
  echo "framework=$FRAMEWORK image=$IMAGE container=$CONTAINER recipe=$RECIPE"
  echo "conc=($CONC_LIST) duration=$DURATION acc=$ACC_MODE golden_al=$GOLDEN_AL"
  echo "root=$ROOT"
  for CONC in $CONC_LIST; do
    RESULT_DIR=$ROOT/c$CONC
    echo "--- conc $CONC: docker exec -d <env> $CONTAINER bash $HERE/$RECIPE"
    mapfile -t ENV_ARGS < <(recipe_env "$CONC" "$RESULT_DIR")
    printf '    %s %s\n' "${ENV_ARGS[@]}"
    if [ "$FRAMEWORK" = sglang ] && container_running "$SGLANG_CONTAINER" && \
       docker exec "$SGLANG_CONTAINER" test -d /sgl-workspace/sglang_dsv41; then
      tmp=$(mktemp -d "$SCRATCH/tmp_dryrun.XXXX"); chmod 777 "$tmp"
      docker exec "${ENV_ARGS[@]}" -e RESULT_DIR="$tmp" -e DRY_RUN=1 "$SGLANG_CONTAINER" bash "$HERE/$RECIPE"
      rm -rf "$tmp"
    fi
  done
  exit 0
fi

# ---- sweep ---------------------------------------------------------------------------------------------------------
mkdir -p "$ROOT" && chmod 777 "$ROOT"
{
  echo "=== $(date -Is) DeepSeek-V4.1-Flash AgentX framework=$FRAMEWORK host=$(hostname -s) ==="
  echo "tag=$TAG conc=($CONC_LIST) duration=$DURATION acc=$ACC_MODE golden_al=$GOLDEN_AL"
  [ "$FRAMEWORK" = sglang ] && echo "eplb=${EPLB:-per-conc} k12=$K12 pdi=${PDI:-per-conc} gate=${GATE:-none}"
  echo "extra_server_args=${EXTRA_SERVER_ARGS:-none} extra_env=${EXTRA_ENV[*]:-none}"
  echo "ix=$IX@$(git -C "$IX" rev-parse --short HEAD 2>/dev/null) image=$IMAGE container=$CONTAINER"
  echo "scripts=$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null)$(git -C "$HERE" diff --quiet -- . 2>/dev/null || echo +dirty)"
  echo "root=$ROOT"
} | tee -a "$SWEEP_LOG"

ensure_containers
for CONC in $CONC_LIST; do
  RESULT_DIR=$ROOT/c$CONC
  RESULT_FILENAME=dsv41flash_fp4_${FRAMEWORK}_${LAYOUT}_spec-dspark_agentic_c$CONC
  if [ -f "$RESULT_DIR/$RESULT_FILENAME.json" ] || [ -f "$RESULT_DIR/DONE" ]; then
    echo ">>> conc=$CONC already has a result, skipping." | tee -a "$SWEEP_LOG"
    continue
  fi
  # A rerun of a failed point starts clean: the recipes write READY / FAILED / HANG markers here.
  [ -d "$RESULT_DIR" ] && mv "$RESULT_DIR" "$RESULT_DIR.failed.$(date +%m%d_%H%M)"
  mkdir -p "$RESULT_DIR" && chmod 777 "$RESULT_DIR"

  for _ in $(seq 1 30); do ! ss -ltn | grep -qE ":($PORTS) " && ! gpus_busy && break; sleep 10; done
  ss -ltn | grep -qE ":($PORTS) " && die "a $FRAMEWORK port ($PORTS) is busy; --stop or wait for the other run"
  gpus_busy && die "GPU memory in use by another run"

  mapfile -t ENV_ARGS < <(recipe_env "$CONC" "$RESULT_DIR")
  echo ">>> $(date -Is) starting $FRAMEWORK conc=$CONC -> $RESULT_DIR" | tee -a "$SWEEP_LOG"
  docker exec -d "${ENV_ARGS[@]}" "$CONTAINER" bash -c "bash $HERE/$RECIPE > $RESULT_DIR/stack.log 2>&1"
  ok=0
  for _ in $(seq 1 540); do
    [ -f "$RESULT_DIR/READY" ] && { ok=1; break; }
    [ -f "$RESULT_DIR/DONE" ] && { ok=2; break; }
    [ -f "$RESULT_DIR/FAILED" ] && break
    sleep 10
  done
  if [ "$ok" = 0 ]; then
    echo ">>> $(date -Is) conc=$CONC server failed: $(cat "$RESULT_DIR/FAILED" 2>/dev/null || echo 'not ready after 90 min')" | tee -a "$SWEEP_LOG"
    tail -20 "$RESULT_DIR/server.log" 2>/dev/null | sed 's/^/    /'
    stop_stack; continue
  fi
  if [ "$ok" = 2 ]; then
    echo ">>> $(date -Is) $GATE: $(tr '\n' ' ' < "$RESULT_DIR/DONE")" | tee -a "$SWEEP_LOG"
    stop_stack; continue
  fi
  echo ">>> $(date -Is) $(cat "$RESULT_DIR/READY")" | tee -a "$SWEEP_LOG"
  [ "$NO_BENCH" = 1 ] && { log "server left up (--no-bench); stop it with --stop --framework $FRAMEWORK"; exit 0; }

  if [ "$FRAMEWORK" = sglang ]; then
    docker exec -d -e RESULT_DIR="$RESULT_DIR" -e BACKEND_PORT=$((PORT + 1)) "$CONTAINER" \
      bash -c "bash $HERE/hang_watch.sh > $RESULT_DIR/hang_watch.log 2>&1"
  fi
  CLIENT_ENV=(-e CONC="$CONC" -e PORT="$PORT" -e METRICS_URL="$METRICS_URL" -e METRIC_PREFIX="$METRIC_PREFIX"
    -e RESULT_DIR="$RESULT_DIR" -e RESULT_FILENAME="$RESULT_FILENAME" -e DURATION="$DURATION"
    -e KV_OFFLOADING="$KV_OFFLOADING" -e RUNTIME_ROOT="$RUNTIME_ROOT" -e INFX="$IX" -e MODEL_PATH="$MODEL_PATH")
  for v in AIPERF_WARMUP_REQUESTS_PER_LANE AIPERF_UNSAFE_OVERRIDE; do
    [ -n "${!v:-}" ] && CLIENT_ENV+=(-e "$v=${!v}")
  done
  docker exec "${CLIENT_ENV[@]}" "$SGLANG_CONTAINER" bash "$HERE/agentx_client.sh" > "$RESULT_DIR/client.log" 2>&1
  rc=$?
  echo ">>> $(date -Is) conc=$CONC client exit=$rc$([ -f "$RESULT_DIR/HANG" ] && echo " HANG ($(cat "$RESULT_DIR/HANG"))")" | tee -a "$SWEEP_LOG"
  [ -f "$RESULT_DIR/$RESULT_FILENAME.json" ] && summarize "$RESULT_DIR/$RESULT_FILENAME.json" | tee -a "$SWEEP_LOG"
  stop_stack
done
echo "=== $(date -Is) sweep done: $ROOT ===" | tee -a "$SWEEP_LOG"
