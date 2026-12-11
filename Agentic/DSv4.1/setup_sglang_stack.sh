#!/usr/bin/env bash
# Build the DSV4.1 SGLang stack inside a rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261202 container (run as root). Result:
#   /sgl-workspace/sglang_dsv41      sglang_56082 + patches/*.patch (0001-0005)
#   /sgl-workspace/aiter_dsv41       aiter 86f6e5161 + patches/aiter/0001-0003, with the clang 22 build of
#                                    module_fused_norm_rope_attn_rope_cast.so if one is found (CLANG22_ATTN_SO,
#                                    default local/module_fused_norm_rope_attn_rope_cast.so next to this script)
#   /sgl-workspace/pydeps_fly055     FlyDSL 0.5.5
#   /sgl-workspace/pydeps_router_rdr sglang_router 0.3.2 (kk's build, request-id routing; ROUTER_WHEEL, else
#                                    built by build_router.sh)
# Two sources, same trees (checked file by file on 12-11):
#   tar  STACK_TAR (Jacob's NFS: aiter_86f6e with its JIT modules prebuilt, pydeps_fly055, sglang_56082), patched here
#   git  without STACK_TAR: SGLANG_REPO@SGLANG_BRANCH and AITER_REPO@AITER_BRANCH already contain the patches;
#        FlyDSL from PyPI. aiter then JIT-builds its modules on the first server start (about 10 min).
# patches/experimental/ is never applied here (A/B candidates, see HANDOVER-1211.md).
# Re-running is a no-op unless the inputs changed. ix_agentx_dsv41flash.sh calls it before every SGLang run.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NFS=/shared_nfs/jacchang/dsv41_1125
STACK_TAR=${STACK_TAR:-$NFS/stack_pkg/stack.tar}
SGLANG_REPO=${SGLANG_REPO:-https://github.com/Jacob0226/sglang.git}
SGLANG_BRANCH=${SGLANG_BRANCH:-dsv41-agentx-mi355x-1211}
AITER_REPO=${AITER_REPO:-https://github.com/Jacob0226/aiter.git}
AITER_BRANCH=${AITER_BRANCH:-dsv41-agentx-mi355x-1211}
first() { local f; for f in "$@"; do [ -f "$f" ] && { echo "$f"; return; }; done; echo ""; }
# Without a wheel here, build_router.sh builds it from kk's public branch.
ROUTER_WHEEL=${ROUTER_WHEEL:-$(first /sgl-workspace/router_wheel/sglang_router-0.3.2-*.whl \
  $NFS/kk_router_wheel_rdr/sglang_router-0.3.2-cp38-abi3-manylinux_2_39_x86_64.whl)}
# clang 23 (ROCm 10) builds this module's prefill attention 1.45x slower (occupancy 2 -> 1); the image has no
# clang 22, so a clang 22 build of the same source (HANDOVER-1211.md section 2) is copied in when one is found.
# Without it the module is JIT-built by the image's clang 23 (patches/aiter/0002 recovers most, not all, of the loss).
CLANG22_ATTN_SO=${CLANG22_ATTN_SO-$(first "$HERE"/local/module_fused_norm_rope_attn_rope_cast.so \
  $NFS/stack_pkg/clang22_module_fused_norm_rope_attn_rope_cast.so)}
W=/sgl-workspace
ATTN_SO=aiter/jit/module_fused_norm_rope_attn_rope_cast.so

# build_tree <base> <dst> <marker> <patch>...
build_tree() {
  local base=$1 dst=$2 sum=$3; shift 3
  if [ "$(cat "$dst/.dsv41_patches" 2>/dev/null)" = "$sum" ]; then return 0; fi
  echo "building $dst from $(basename "$base") + $(for p in "$@"; do basename "$p"; done | tr '\n' ' ')"
  rm -rf "$dst.tmp"
  cp -a "$base" "$dst.tmp"
  for p in "$@"; do patch -d "$dst.tmp" -p1 -s --no-backup-if-mismatch < "$p"; done
  echo "$sum" > "$dst.tmp/.dsv41_patches"
  rm -rf "$dst"
  mv "$dst.tmp" "$dst"
}

# clone_tree <repo> <branch> <dst> [--recursive]
clone_tree() {
  local repo=$1 branch=$2 dst=$3; shift 3
  local head; head=$(git ls-remote "$repo" "refs/heads/$branch" | cut -f1)
  [ -n "$head" ] || { echo "no branch $branch in $repo"; exit 1; }
  if [ "$(cat "$dst/.dsv41_patches" 2>/dev/null)" = "git:$head" ]; then return 0; fi
  echo "cloning $repo@$branch ($head) into $dst"
  rm -rf "$dst.tmp"
  git clone -q --depth 1 --branch "$branch" "$@" "$repo" "$dst.tmp"
  echo "git:$head" > "$dst.tmp/.dsv41_patches"
  rm -rf "$dst"
  mv "$dst.tmp" "$dst"
}

if [ -f "$STACK_TAR" ]; then
  if [ ! -d $W/aiter_86f6e ] || [ ! -d $W/pydeps_fly055 ] || [ ! -d $W/sglang_56082 ]; then
    echo "unpacking $STACK_TAR into $W"
    tar xf "$STACK_TAR" -C $W
  fi
  SGL_PATCHES=("$HERE"/patches/*.patch)
  build_tree $W/sglang_56082 $W/sglang_dsv41 "$(cat "${SGL_PATCHES[@]}" | sha256sum | cut -d' ' -f1)" "${SGL_PATCHES[@]}"
  AITER_PATCHES=("$HERE"/patches/aiter/000[2-9]*.patch)
  SUM=$( (cat "${AITER_PATCHES[@]}"; [ -n "$CLANG22_ATTN_SO" ] && md5sum < "$CLANG22_ATTN_SO") | sha256sum | cut -d' ' -f1)
  if [ "$(cat $W/aiter_dsv41/.dsv41_patches 2>/dev/null)" != "$SUM" ]; then
    build_tree $W/aiter_86f6e $W/aiter_dsv41 "$SUM" "${AITER_PATCHES[@]}"
    SWAP_ATTN=1
  fi
else
  echo "no $STACK_TAR: using $SGLANG_REPO@$SGLANG_BRANCH, $AITER_REPO@$AITER_BRANCH and FlyDSL 0.5.5 from PyPI"
  clone_tree "$SGLANG_REPO" "$SGLANG_BRANCH" $W/sglang_dsv41
  old=$(cat $W/aiter_dsv41/.dsv41_patches 2>/dev/null || true)
  clone_tree "$AITER_REPO" "$AITER_BRANCH" $W/aiter_dsv41 --recursive --shallow-submodules
  [ "$old" != "$(cat $W/aiter_dsv41/.dsv41_patches)" ] && SWAP_ATTN=1
  if [ ! -d $W/pydeps_fly055/flydsl ]; then
    pip install -q --no-deps --target $W/pydeps_fly055 flydsl==0.5.5
  fi
fi

WANT_ATTN=jit
[ -n "$CLANG22_ATTN_SO" ] && WANT_ATTN=$(md5sum < "$CLANG22_ATTN_SO" | cut -d' ' -f1)
[ "$(cat $W/aiter_dsv41/.dsv41_attn_so 2>/dev/null)" != "$WANT_ATTN" ] && SWAP_ATTN=1
if [ "${SWAP_ATTN:-0}" = 1 ]; then
  rm -rf $W/aiter_dsv41/aiter/jit/build/module_fused_norm_rope_attn_rope_cast
  if [ -n "$CLANG22_ATTN_SO" ]; then
    cp "$CLANG22_ATTN_SO" "$W/aiter_dsv41/$ATTN_SO"
  else
    rm -f "$W/aiter_dsv41/$ATTN_SO"
  fi
  echo "$WANT_ATTN" > $W/aiter_dsv41/.dsv41_attn_so
fi

if [ ! -d $W/pydeps_router_rdr/sglang_router ]; then
  [ -n "$ROUTER_WHEEL" ] || ROUTER_WHEEL=$(bash "$HERE/build_router.sh" /sgl-workspace/router_wheel | tail -1)
  pip install -q --no-deps --target $W/pydeps_router_rdr "$ROUTER_WHEEL"
fi
# Same pip set as nodes 150-153 (pip freeze compared on 12-09).
pip show smg > /dev/null 2>&1 || pip install -q --no-deps smg==1.15.0 maturin==1.16.0
echo "stack ready: $W/sglang_dsv41 ($(cut -c1-16 $W/sglang_dsv41/.dsv41_patches)), $W/aiter_dsv41" \
  "($(cut -c1-16 $W/aiter_dsv41/.dsv41_patches), attention .so: ${CLANG22_ATTN_SO:-clang 23 JIT}), flydsl $W/pydeps_fly055"
