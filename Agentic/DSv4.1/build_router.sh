#!/usr/bin/env bash
# Build the sglang_router wheel the DSV4.1 recipe needs, inside the rocm/sgl-dev image (it has cargo and protoc).
# Source: sgl-model-gateway of kkHuang-amd/sglang kk/dsv41-1123 @ 88894091e9 (version string 0.3.2, but not the PyPI
# 0.3.2: radix-tree cache_aware + request-id routing), with the DP rank body field renamed to routed_dp_rank, the
# name the SGLang branch reads. Takes about 5 to 10 min. Prints the wheel path on the last line.
#   build_router.sh [out_dir]    (default /sgl-workspace/router_wheel)
set -euo pipefail
REPO=${KK_SGLANG_REPO:-https://github.com/kkHuang-amd/sglang.git}
SHA=${KK_SGLANG_SHA:-88894091e9032d35f8e4bda93e25c0f60cb1ce64}
OUT=${1:-/sgl-workspace/router_wheel}
SRC=/tmp/kk_router_src
export PATH=$HOME/.cargo/bin:$PATH CARGO_TARGET_DIR=/tmp/kk_router_target CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-32}

rm -rf "$SRC" && mkdir -p "$SRC" "$OUT"
git -C "$SRC" init -q
git -C "$SRC" remote add origin "$REPO"
git -C "$SRC" sparse-checkout set sgl-model-gateway
git -C "$SRC" fetch -q --depth 1 --filter=blob:none origin "$SHA"
git -C "$SRC" checkout -q FETCH_HEAD
cd "$SRC/sgl-model-gateway"
sed -i 's/const DP_RANK_KEY: &str = "data_parallel_rank";/const DP_RANK_KEY: \&str = "routed_dp_rank";/' src/routers/http/router.rs
sed -i '/fn prepare_request/,/Ok(req)/ s/"data_parallel_rank".to_string()/"routed_dp_rank".to_string()/' src/core/worker.rs
grep -q 'DP_RANK_KEY: &str = "routed_dp_rank"' src/routers/http/router.rs
grep -q '"routed_dp_rank".to_string()' src/core/worker.rs
pip install -q "maturin>=1.0,<2.0"
cd bindings/python
nice -n 19 maturin build --release -o "$OUT" 2>&1 | tail -3
ls "$OUT"/sglang_router-*.whl | tail -1
