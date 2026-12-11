# DeepSeek-V4.1-Flash AgentX on MI355X (SGLang DEP8)：交接（2026-12-11）

所有時間都是台北時間。這份 md 提到的檔案都在這個 repo 的 `Agentic/DSv4.1/` 底下（下面的路徑都相對於這個目錄），不需要登入 Jacob 的 node 或 NFS。逐小時的完整工作紀錄在 `handover_1211/log/c512_opt_summary.md`。
- 那份紀錄裡的 `/shared_nfs/jacchang/dsv41_1125`（紀錄裡叫 `W`）是 Jacob 在 Crusoe cluster（`amd-aifw-sglang-v2` partition，node `crsuse2-m2m-v3-150` 到 `-153`）上的 NFS 工作目錄，只有那幾台 node 看得到，只是歷史紀錄。
- 需要的檔案都已經複製到 `handover_1211/`，或是可以用 section 2 的步驟重建。

## 1. 現況

| conc | 12-04 start | best now | vLLM (InferenceX 12-03) | ATOM (InferenceX 12-07) | gap to ATOM |
|---|---|---|---|---|---|
| c256 | 192,752 / 139.7 | 212,982 / 221.3 | 206,961 / 200.0 | 222,237 / 238.7 | -4.2% / -7.3% |
| c384 | n/a | 291,083 / 194.0 | n/a | 303,239 / 201.6 | -4.0% / -3.8% |
| c512 | 322,450 / 95.5 | 374,619 / 162.4 | 353,736 / 101.7 | 385,392 / 172.1 | -2.8% / -5.7% |

- 數字是 TTT/GPU / P90 Int，1 h AgentX、golden AL 3.51、DEP8、8 x MI355X。
- 12-04 start 是 10 個 DSV4.1 PR + #54844（沒有 #56082），aiter #8806。
- best 是 12-10 的 run。每個 run 的 result json、server / router / benchmark 指令和 env 都在 `handover_1211/results/<run>/`：
  - c256：`exp_c256_pdi96_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_hicache`
  - c384：`exp_c384_pdi80_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_hicache_r2`
  - c512：`exp_c512_pdi48_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_nohicache`。同一組設定另外 4 次 1 h 是 373,527 到 374,674，結果穩定。
- 曲線（SGLang、ATOM、vLLM，每個 conc 一個點）：`handover_1211/curves/dsv41flash-agentx-fp4-dep8-4lines-1210.csv`。

## 2. 怎麼跑出目前的 best

在 MI355X node 的 host 上執行（不要在 container 裡），需要 docker 和 8 張 GPU。

| file | role |
|---|---|
| `ix_agentx_dsv41flash.sh` | driver: creates the container, runs setup and the recipe, then the InferenceX client; writes the result json |
| `recipe_dsv41flash_mi355x_sglang_dep8.sh` | server + router launch, all env flags, per-conc defaults |
| `setup_sglang_stack.sh` | builds `/sgl-workspace/{sglang_dsv41,aiter_dsv41,pydeps_fly055,pydeps_router_rdr}` in the container |
| `build_router.sh` | builds kk's sglang_router wheel from source (called by setup when no wheel is given) |
| `patches/0001-0005` | SGLang patches (already committed in the SGLang branch below) |
| `patches/aiter/0001-0003` | aiter patches (already committed in the aiter branch below) |
| `patches/experimental/0006-0008` | A/B candidates, never applied automatically |
| `eplb/c512_map_all.pt` | static EPLB expert placement |
| `agentx_client.sh`, `hang_watch.sh`, `kill_sglang.sh` | helpers |

**需要先準備的**

| item | where |
|---|---|
| image | `rocm/sgl-dev:v1.0.0-rocm10-mi35x-20261202` (sha256:9e8f3e796f74...) |
| model | Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash` (FP4), local path in `MODEL_PATH` |
| InferenceX | `https://github.com/SemiAnalysisAI/InferenceX` at bee3405ca, path in `IX` (default `~/InferenceX`) |
| SGLang | `https://github.com/Jacob0226/sglang` branch `dsv41-agentx-mi355x-1211` |
| aiter | `https://github.com/Jacob0226/aiter` branch `dsv41-agentx-mi355x-1211` |
| FlyDSL | PyPI `flydsl==0.5.5` (same wheel, sha256 fc476eea...) |
| sglang_router | built from `https://github.com/kkHuang-amd/sglang` branch `kk/dsv41-1123` @ 88894091e9, `sgl-model-gateway/` |
| clang 22 attention `.so` | not in git (5.6 MB); build it in the ATOM image, see below |

- setup 會自己 clone 兩個 branch、用 pip 裝 FlyDSL、build 並安裝 router。如果 `local/module_fused_norm_rope_attn_rope_cast.so` 存在，也會換上這個 clang 22 `.so`。
  - `local/` 不在 git 裡，自己建立。setup 每次都會檢查這個檔案的 md5，換了就重新換上，拿掉就改回 clang 23 JIT。
- **router**：DSV4.1 recipe 需要 kk 自己 build 的 `sglang_router`，它的版本號是 0.3.2，但和 PyPI 的 0.3.2 不同。
  - 差別在 cache_aware 用舊式 radix tree，還有 request-id 路由。PyPI 版會讓 DP rank 嚴重不平衡，TTT 只剩 kk 結果的 62 到 65%。
  - `build_router.sh` 從 kk 的公開 branch 只抓 `sgl-model-gateway/`，把 DP rank 欄位名稱改成 SGLang branch 讀的 `routed_dp_rank`（兩行 `sed`），再用 image 內建的 cargo 和 maturin build，約 5 到 10 分鐘，需要能連 crates.io。
  - 已經有 wheel 的話，放到 container 的 `/sgl-workspace/router_wheel/` 就會直接用，不會重 build。
  - aiter 的 JIT module 會在第一次啟動 server 時編，約 10 分鐘。
  - FlyDSL 的 kernel 第一次啟動要冷編約 25 分鐘，之後重用 `~/.flydsl`。
- **branch 的內容**：
  - SGLang 的 `dsv41-agentx-mi355x-1211` = sgl-project/sglang main 1cc128b59b + 10 個 DSV4.1 PR + #54844 + #56082（一個 snapshot commit，PR 順序見 recipe header）+ patches 0001-0005。
  - aiter 的 `dsv41-agentx-mi355x-1211` = ROCm/aiter 86f6e5161 + aiter patches 0001-0003。
  - `dsv41-agentx-mi355x-1211-exp` 是 SGLang branch 再加上 experimental 0006-0008。
  - 這幾個 branch 和實際跑出 best 的 tree 逐檔比對過，完全相同。
- **為什麼要換 clang 22 的 `.so`**：image 是 ROCm 10，它的 clang 23 會把 prefill attention 編慢 1.45 倍。best 用的是同一份 aiter source 改用 clang 22（ROCm 7.2.4，`rocm/atom-dev:nightly_202612050750` 裡的 hipcc）編的 `.so`。
  - 這個 `.so` 有 5.6 MB，沒有放進 git。沒有它時，setup 會讓 aiter 用 clang 23 JIT；aiter branch 裡的 0002 會救回大部分，但還有 5 到 21% 的慢（見第 7 節）。c512 1 h 約差 -0.2% TTT / -2% P90 Int。
  - 自己編（只用 CPU，約 5 分鐘），在 node 的 host 上：

```bash
cd SGLang-benchmarks/Agentic/DSv4.1 && mkdir -p local
git clone -q --depth 1 --recursive --shallow-submodules -b dsv41-agentx-mi355x-1211 \
  https://github.com/Jacob0226/aiter.git local/aiter_src
docker run --rm -v "$PWD:$PWD" -w "$PWD" --entrypoint bash rocm/atom-dev:nightly_202612050750 -c '
  /opt/rocm/llvm/bin/clang --version | head -1      # expect AMD clang version 22.0.0git (roc-7.2.4 ...)
  GPU_ARCHS=gfx950 HIP_VISIBLE_DEVICES= MAX_JOBS=64 AITER_JIT_DIR=$PWD/local/jit PYTHONPATH=$PWD/local/aiter_src \
    python3 handover_1211/tools/aiter_prebuild.py module_fused_norm_rope_attn_rope_cast'
cp local/jit/module_fused_norm_rope_attn_rope_cast.so local/
```

  - 確認有換上：setup 最後一行的 `attention .so:` 會是 `local/...` 的路徑，而不是 `clang 23 JIT`。
  - 要強制用 clang 23 JIT，把 `local/module_fused_norm_rope_attn_rope_cast.so` 刪掉就好。

```bash
cd SGLang-benchmarks/Agentic/DSv4.1
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash IX=/path/to/InferenceX
# 1 h point (about 1 h 45 min including load and warmup); detach from the login shell
setsid nohup ./ix_agentx_dsv41flash.sh --conc 512 > ~/dsv41_c512.log 2>&1 &
./ix_agentx_dsv41flash.sh --conc 256        # PDI 96, EPLB on, HiCache on
./ix_agentx_dsv41flash.sh --conc 384        # PDI 80, EPLB on, HiCache on
./ix_agentx_dsv41flash.sh --gate gsm8k      # accuracy gate, real verification (pass if >= 0.895)
./ix_agentx_dsv41flash.sh --dry-run --conc 512   # print the resolved env and commands only
./ix_agentx_dsv41flash.sh --conc 512 --env QNORM_KSTORE=1 --duration 1200 --tag qnorm   # 20 min A/B arm
./ix_agentx_dsv41flash.sh --smoke --conc 256     # 5 min plumbing check
```

- 結果在 `SGLang-benchmarks/results/deepseek-ai_DeepSeek-V4.1-Flash/<image>_dsv41stack/bench-Agentic-<tag>/c<conc>/`。
- 其他可以設的環境變數：
  - `SGLANG_CONTAINER`：container 名稱，預設 `${USER}_dsv41_1203`。
  - `RUNTIME_ROOT`：aiperf runtime，預設在 `SGLang-benchmarks/scratch/`。
  - `HF_HOME`：預設 `~/.cache/huggingface`。
- **驗證**（12-11）：
  - dry run 的 env 和 c512 best 完全一致，只多了 `FUSED_QNORM_KSTORE=0`、`TOPK_CSR_CACHE=0` 兩個，本來就是預設 0。
  - 不用 NFS、只靠 git branch 和 PyPI 的 setup，能建出完整的 stack（12-11 在一台 node 上確認）。
  - `build_router.sh` 在乾淨的 image 裡約 6 分鐘 build 完。產生的 wheel 和 best 用的那份，`routed_dp_rank` / `data_parallel_rank` 字串一致，`.so` 大小差 12 KB（36.84 vs 36.83 MB，crate 版本解析不同）。
  - 上面 ATOM image 的 clang 22 build 步驟實際跑過，約 2.5 分鐘，成功。產出 5.29 MB；best 用的那份是 5.61 MB，是從 aiter 改 branch 前的 tree 編的，還沒逐 kernel 比對 register。
  - 用這套 script 跑的 `--smoke` 和 c512 1 h 驗證，在 12-11 下班時停掉了，沒有跑完。接手後第一件事建議先跑一次 c512 1 h，確認接近 374,619 / 162.4。
- **20 分鐘 A/B 怎麼比**：
  - 單項優化跑 `--duration 1200`，用 `handover_1211/tools/window_metrics.py <result dir>` 比 10、15、20 分鐘的 TTT / P90 Int。
  - off 和 on 兩輪要在同一台 node、同一個 stack 上跑，node 之間差約 1%。
  - TTT 差 1% 以內不算數，P90 的排序 20 分鐘和 60 分鐘一致。
  - 有 kick（result 目錄裡有 `KICKS`，`hang_watch.sh` 救回一次 stall）的那輪要註明。
  - 12-11 的 A/B 數字在 `handover_1211/results/ab_c512_20min_1211.txt`。

## 3. 現在有用的優化（都已經在 recipe 預設裡）

| item | switch | where | measured gain (1 h c512 unless noted) |
|---|---|---|---|
| new stack + c1024-style scheduling | `sglang_56082`, aiter 86f6e, `MEGA_MOE_DECODE_MTPR=1024`, mem 0.80, graph bs 128 | branches, recipe | 322,450 / 95.5 -> 354,725 / 120.2 |
| PDI per conc | `--prefill-decode-interval` 96 / 80 / 48 | recipe | c512 -> 355,554 / 139.9 |
| K1 HIP mega mHC, K2 decode fused attention + wo_a | `SGLANG_HIP_DSV41_MEGA_MHC_HIP=1`, `SGLANG_HIP_DSV41_FUSED_ATTN_WO_A=1` | patches/0001 | -> 357,725 / 142.2 |
| shader copies up to 1 MB | `GPU_FORCE_BLIT_COPY_SIZE=1048576` | recipe | -> 361,350 / 144.8, fewer hangs |
| static EPLB in the router gate | `SGLANG_HIP_ROUTER_GATE_STATIC_EPLB=1`, `--init-expert-location eplb/c512_map_all.pt` | patches/0003 | -> 368,966 / 151.4 |
| p2moe, draft fp8 wo_a, greedy draft, markov fold | aiter 0003, `DRAFT_WO_A_FP8`, `DSPARK_USE_GREEDY_DRAFT`, `MARKOV_FOLD` | patches/0004, aiter/0003 | within noise, kept |
| wo_a fused quant, prefill fused attention | `WO_A_FUSED_QUANT=1`, `FUSED_ATTN_WO_A_PREFILL=1` | patches/0004 | -> 369,762 / 153.0 |
| clang 22 attention .so | `local/module_fused_norm_rope_attn_rope_cast.so` | setup, section 2 | -> 370,507 / 156.2 |
| radix child key as bytes | (always on) | patches/0004 | match_prefix 3.23 -> 0.61 us a node |
| HiCache off at c512 | `HICACHE=0` (default at c512) | recipe | -> 374,619 / 162.4 |

- 累積的順序和數字取自 `handover_1211/log/c512_opt_summary.md` 12-10 16:35 那一節。每一行之間的差距若小於 1%，都在雜訊內。
- 真正大的跳躍有四個：new stack、PDI 48、EPLB gate、c512 關 HiCache。
- 為什麼 c512 不需要 HiCache：DSV4.1 每個 token 的 KV 只有 1.5 KB，1 h 裡每個 rank 的 working set 約 48M tokens，device pool 有 84.5M。CPU tier 的命中率只有 0.0001。
- c256 / c384 沒測過關掉 HiCache 的版本，這是一個便宜的待辦。

## 4. 還沒進預設的候選

| item | switch | where | status |
|---|---|---|---|
| q norm + K store in one launch (p9) | `QNORM_KSTORE=1` | patches/0005 (in the branch, flag off) | 20 min: P90 Int +1.2 to +1.8%, TTT flat; GSM8K 0.904; needs a 1 h run |
| DSpark draft Mega-mHC (p10) + draft attention MXFP8 input (p11) | `SGLANG_HIP_DSV41_DSPARK_MEGA_MHC=1`, `SGLANG_HIP_DSV41_DSPARK_ATTN_MXFP8_INPUT=1` | experimental/0006 | p10 alone noise; p9 + p10 + p11 vs all off 15 min +1.9% / +1.2%; GSM8K 0.904 / 0.897 |
| verify metadata in one kernel (p13) | none yet | experimental/0008 | `verify_rows` Triton kernel written, not wired; expected about 120 us a cycle (+0.7%) |

- 用 experimental：設 `SGLANG_BRANCH=dsv41-agentx-mi355x-1211-exp`，或是 `patch -d /sgl-workspace/sglang_dsv41 -p1 < patches/experimental/0006-...`（0007、0008 要依序套在後面）。
- p13 要接的地方：`make_forward_metadata_from_raw_verify` 和 `make_core_attn_metadata`（`layers/attention/deepseek_v4_backend_hip_radix.py`）。
  - 加一個新 flag，只在 `request_window` 不是 None、不是 `encoder_replay`、`encoder_row_floor` 是 None、而且開了 `SGLANG_HIP_REQUEST_WINDOW_DIRECT` 時啟用。
  - 再用 torch 版（`direct_window_layout` + `expand_extend_with_same_length`）做 unit test 比對。

## 5. 試過但沒用的

| item | result | why it was dropped |
|---|---|---|
| K3 top-k CSR built once a step (patches/0002, flag off) | 20 min TTT -1.3%, P90 flat | no gain; one c512 run hung |
| graph pad copy + draft metadata in one kernel (p12, experimental/0007) | 20 min 334,350 / 163.8 vs 335,882 / 164.6 | -0.5% / -0.5%, expected +0.4 to +0.6% |
| draft Mega-mHC alone (p10) | 15 min +0.3% / +0.1% | expected +0.6%, not visible |
| dynamic EPLB (`--enable-eplb`, rebalance every 200) | -2 to -4% | each rebalance stops 1 to 2 s |
| static EPLB without the fused gate | 353,116 / 117.7 vs 354,725 / 120.2 | the remap kernels cost what MoE saved (fixed by patches/0003) |
| fp8 DSpark draft lm_head | c256 flat; c512 hung 2 of 2 | no gain, hangs |
| HiCache io backend kernel + page_first | hung once | hang |
| engram host staging | -8% at c256 | scheduler-thread gather from shmem |
| sticky routing (manual / min_load) | -4.5% at c1024 | cache_aware is better |
| c512 old defaults (PDI 32 + adaptive chunk + coalesce delayer) | hung 3 of 3 | replaced by c1024-style scheduling |
| MegaMoE GEMM1 deeper prefetch, bucket 256 knobs | 0 to 3% in microbench, nothing end to end | GEMM1 is HBM bound (about 7 TB/s) |
| split KV planes like ATOM | +6% on one kernel only | small, not done |
| ATOM's torch-free aiter builds of 12 modules | not run 1 h | ATOM's `mega_mhc` is slower in decode |
| vocab GEMM split like ATOM | same total time | not done |

## 6. 剩下的差距和可能的方向

**差距在哪**
- **TTT** 幾乎全由 decode cycle 決定：client 量到的 cycle 中位數 SGLang 16.13 ms，ATOM 14.64 ms。
- 在 GPU trace 裡，同樣的 batch size（16 到 23）只差 0.4 ms：verify 差 0.10 ms，draft 差 0.40 ms。
  - 開 profiler 時 ATOM 的 cycle 從 14.64 變成 16.1 ms，SGLang 只從 16.13 變成 16.5 ms。所以還有約 1.1 ms 要用不開 profiler 的方法找。這是最大的未知。
- **P90 Int** 的差距 2/3 在 decode step，1/3 在 prefill 卡住 decode（stall）。
- 每個 decode cycle 的 copy / memset，SGLang 是 731 us，ATOM 是 168 us，大約是 160 個 4 us 左右的小 torch op。
  - 按區段拆：verify 338 us、verify 到 draft 之間 119 us、draft 218 us、draft 到 verify 之間 57 us（`handover_1211/tools/copy_by_region.py`）。

**方向**

| direction | type | expected c512 gain (TTT and P90 Int) | notes |
|---|---|---|---|
| find the 1.1 ms the profiler hides (host gaps, launch, sync) | perf | up to +6% | compare SGLang vs ATOM cycles without the profiler, for example `rocprofv3 --kernel-trace` only |
| verify metadata in one kernel (p13) | perf | about +0.7% | see section 4 |
| `_init_compressed_attn_metadata_kernel` (38.7 us) and the verify-to-draft glue (about 120 us of sampling / accept / KV commit) | perf | about +1% | ATOM does the draft setup in one `_draft_prologue_kernel` (5.3 us) |
| engram gather (51 us), markov fold (0.119 vs ATOM 0.086 ms) | perf | about +0.5% | ATOM fuses the gather; two-stage markov fold like ATOM |
| prefill admission like ATOM (`--prefill-admit-policy adaptive`) | perf | P90 Int, size unknown | the 1/3 stall part of the P90 gap |
| HiCache off at c256 / c384 | perf | c512 got +2% / +6% | two 1 h runs |
| 1 h runs of p9 (+ p10, p11) | perf | about +1 to +2% | the 20 min results are in section 4 |

## 7. 未結的 issue

**GPU hang（stability bug，還沒報）**
- 目前的情況：
  - 有 MegaMoE 時，10 次 1 h 有 8 次停住，其中 6 次沒有恢復。
  - 換成 RCCL（`--moe-a2a-backend none`）是 4 次 1 次。
  - 純 torch 的 stress v1 / v2（RCCL graph、host 表格 gather、SDMA、側 stream）各 1 h，都沒停過。
- 停住時每張 GPU 都卡在跨 GPU 的通訊 kernel 裡等別張，所以根源在 ROCm 10 user space、driver 或 firmware，不是 MegaMoE 的協議。
- 正式 run 有 kick 可以救回來：`hang_watch.sh` 偵測到 stall 時 attach rocgdb 一次，所以效能 run 都跑得完。
- ATOM（ROCm 7.2.4）在同樣的 node 上跑 1 h c512 對照組，12-11 這一輪沒有 hang。
- dmesg（12-11，四台 node）：serving 期間的 hang 沒有任何 amdgpu 訊息（沒有 page fault、RAS、reset、timeout）。
  - 其中一台在 server 啟動時，`sglang::scheduler` 卡在 `amdgpu_amdkfd_gpuvm_alloc_memory_of_gpu` 的 mutex 超過 122 s。這是 8 個 rank 同時配置記憶體的啟動期問題，和 serving hang 不同。
  - 摘錄在 `handover_1211/hang/dmesg_15{0,1,2,3}_1211_gpu.txt`。
- 報告草稿：`handover_1211/hang/ROCM_HANG_DRAFT.md`（還沒發）。

**clang 23 regression（perf，compiler 問題；還沒報）**
- 受影響的 kernel：aiter `attention_32rows.cu` 裡的 `fused_norm_rope_attn_rope_cast_fp8_qk_decode_64`，`SplitTail=false` 的 10 個 instance，用在 prefill / extend。
- 原因：同一份 IR，clang 23 多用約 33 個 register，而且用了 AGPR，occupancy 從每個 SIMD 2 個 wave 掉到 1 個。T 在 192 以下沒差，T=16384 時慢 1.45 到 1.56 倍。
  - 數字在 `handover_1211/clang23/sweep/`，用 `handover_1211/tools/bench_attn_sweep.py` 量。
  - 1.45 倍的那組是 `bench_attn_layout.py` 量的；兩支 script 的輸入不同，絕對時間只能在同一支 script 裡比。
- aiter 的修正 `patches/aiter/0002`（`__launch_bounds__(..., 2)`，只在 clang 23 以上生效）把 T=16384 的差距縮到 +5%（topk 512）/ +21%（SWA 128），剩下的是 spill。
- 靜態掃描：aiter 17 個 module，用 clang 22 和 clang 23 各編同一份 source，5,946 顆 kernel 裡有 348 顆按 register 算的 occupancy 下降或多了 spill。
  - 清單在 `handover_1211/clang23/c22_vs_c23.flagged.tsv`（完整表 `c22_vs_c23.tsv.gz`），工具是 `handover_1211/tools/co_meta_all.py`。
  - register 算出的 occupancy 下降不一定會變慢。還沒做的是和 DSV4.1 trace 交叉比對，找出實際會跑到的（`handover_1211/tools/flagged_in_trace.py`），再逐顆實測。
- 已經實測過的其他 hipcc kernel（decode attention、`mega_mhc`、`mhc_post`、`add_rmsnorm_quant`）都在 ±5% 內。
- 草稿：`handover_1211/clang23/ISSUE_DRAFT.md`（數字要更新），reproducer 是同目錄的 `kernel.bc` / `kernel.ll`。目標是 ROCm/llvm-project（clang 23 `8f497e09` 對 roc-7.2.4 `f58b06dc`）。
