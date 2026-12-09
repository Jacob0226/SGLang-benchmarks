#!/usr/bin/env bash
# Build the DSV4.1 SGLang stack inside a rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261202 container (run as root):
#   /sgl-workspace/{aiter_86f6e,pydeps_fly055,sglang_56082}  unpacked from STACK_TAR (built on node 150, 12-09)
#   /sgl-workspace/sglang_dsv41                              sglang_56082 + patches/*.patch
#   /sgl-workspace/pydeps_router_rdr                         sglang_router 0.3.2 (kk's build, request-id routing)
# Re-running is a no-op unless patches/ changed. ix_agentx_dsv41flash.sh calls it before every SGLang run.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
STACK_TAR=${STACK_TAR:-/shared_nfs/jacchang/dsv41_1125/stack_pkg/stack.tar}
ROUTER_WHEEL=${ROUTER_WHEEL:-/shared_nfs/jacchang/dsv41_1125/kk_router_wheel_rdr/sglang_router-0.3.2-cp38-abi3-manylinux_2_39_x86_64.whl}
W=/sgl-workspace
DST=$W/sglang_dsv41

if [ ! -d $W/aiter_86f6e ] || [ ! -d $W/pydeps_fly055 ] || [ ! -d $W/sglang_56082 ]; then
  echo "unpacking $STACK_TAR into $W"
  tar xf "$STACK_TAR" -C $W
fi

SUM=$(cat "$HERE"/patches/*.patch | sha256sum | cut -d' ' -f1)
if [ "$(cat $DST/.dsv41_patches 2>/dev/null)" != "$SUM" ]; then
  echo "building $DST from sglang_56082 + $(ls "$HERE"/patches | tr '\n' ' ')"
  rm -rf "$DST.tmp"
  cp -a $W/sglang_56082 "$DST.tmp"
  for p in "$HERE"/patches/*.patch; do patch -d "$DST.tmp" -p1 -s --no-backup-if-mismatch < "$p"; done
  echo "$SUM" > "$DST.tmp/.dsv41_patches"
  rm -rf "$DST"
  mv "$DST.tmp" "$DST"
fi

if [ ! -d $W/pydeps_router_rdr/sglang_router ]; then
  pip install -q --no-deps --target $W/pydeps_router_rdr "$ROUTER_WHEEL"
fi
# Same pip set as nodes 150-153 (pip freeze compared on 12-09).
pip show smg > /dev/null 2>&1 || pip install -q --no-deps smg==1.15.0 maturin==1.16.0
echo "stack ready: $DST ($(cat $DST/.dsv41_patches | cut -c1-12)), aiter $W/aiter_86f6e, flydsl $W/pydeps_fly055"
