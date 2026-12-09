#!/usr/bin/env bash
# Kill the SGLang DEP8 lane (recipe, server, router, client, hang watch) in the SGLang container, including a server
# that outlived its recipe, and wait until the ports are free and the GPUs are empty. Run inside the container.
PORT=${PORT:-6767}
BACKEND_PORT=${BACKEND_PORT:-$((PORT + 1))}
for p in $(ps -eo pid,cmd | awk '/recipe_dsv41flash_mi355x_sglang|sglang.launch_server|sglang_router.launch_router|agentx_client.sh|aiperf|sglang::|hang_watch.sh/ && !/awk/ {print $1}'); do
  [ "$p" = $$ ] || [ "$p" = "$PPID" ] || kill -9 "$p" 2>/dev/null
done
for _ in $(seq 1 60); do
  ss -ltn | grep -qE ":($PORT|$BACKEND_PORT) " || break
  sleep 2
done
# The ports close before the GPU memory is released; a server started in between fails "memory capacity is unbalanced".
for _ in $(seq 1 150); do
  rocm-smi --showmemuse 2>/dev/null | grep "VRAM%" | awk '{print $NF}' | grep -qv '^0$' || { echo "GPUs empty"; exit 0; }
  sleep 2
done
echo "GPU memory still in use" >&2
exit 1
