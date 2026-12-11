# DSV4.1-Flash AgentX c512 DEP8（MI355X）：優化前後

全部是 AgentX 跑滿 1 小時 measured 階段的結果。

| c512 DEP8 | tok/s/GPU | P90 intvty | TPOT p90 | TTFT p90 |
|---|---|---|---|---|
| **Before** (old stack, 12-04, node 152, `results_dep8/dep8_c512`) | 322,450 | 95.5 | 10.5 ms | 3.34 s |
| **After** (new stack + sched1024, 12-08, node 150, `results_dep8/exp_c512_newstack_sched1024`) | **354,725** (+10%) | **120.2** (+26%) | 8.3 ms | 1.56 s |
| After + static EPLB (no gain, node 151, `results_dep8/exp_c512_map_all_1h`) | 354,686 | 117.7 | | |
| **After + PDI 48** (12-09, node 150, `results_dep8/exp_c512_sched1024_pdi48`) | **353,917** | **139.9** (+46% vs before) | 7.2 ms | 2.07 s |
| Reference: ATOM (our repro on node 151, `results_atom/atom_dep8_c512`) | 383,628 | 170.0 | 5.9 ms | 4.50 s |

**午餐期間（12-09 台北 11:50 到 14:00）摘要，細節在最後的「進度紀錄」**
- **你問的 kernel 問題：是的，SGLang 的 kernel 本來就比較慢。** 12-08 有 profile 兩邊的 trace：decode cycle 18.9 對 15.9 ms（慢 16%），prefill pass 慢約 60 ms。最大的一項 MoE 用的是同一個 kernel，慢在 expert 不平衡；其他是 fusion 和 kernel 選擇的差異，ATOM 用的 kernel 我們的 aiter 裡都有。詳見「Kernel 層級比較」。
- **PDI 48 採用：** 吞吐不變，P90 120 → 140。PDI 64 的 P90 到 158，但吞吐掉 7.5%。
- **Kernel 改動（`sglang_fattn` tree，用 env 開關控制）：** K1 HIP mega mHC、K2 fused attention 加 wo_a 前段，GSM8K 都通過（0.901，基準 0.907）。另外寫好了 K3（top-k CSR 每個 index source 只建一次）。
- **新發現：** `--enable-dp-lm-head` 讓每個 rank 每個 step 都讀完整的 1.32 GB lm_head（draft 和 verify 各一次），ATOM 走 vocab 分片。已排實驗。
- **出過一次事：** 第一次的 K1 + K2 1 小時 run 被我改 code 弄壞，已經重跑（`exp_c512_pdi48_fattn_mhc_r2`），所以 K1 + K2 的 end-to-end 結果要約 14:45 台北（台北 14:45）才會出來。

## 各列的設定差異（cmd / env）

**原本（Before）→ 優化後（After）**
- kernel stack：`PYTHONPATH=pydeps_8806:sglang_54844:mori:aiter_8806` → `PYTHONPATH=pydeps_fly055:sglang_56082/python:mori:aiter_86f6e`
- decode MegaMoE 容量：`SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR=512` → `=1024`
- prefill adaptive chunk：`SGLANG_PREFILL_ADAPTIVE_CHUNK_BASE=8192 SGLANG_PREFILL_ADAPTIVE_CHUNK_HI_TOKENS=1073741824 SGLANG_PREFILL_ADAPTIVE_CHUNK_WAIT_MS=40000` → 不設
- decode CUDA graph：`--cuda-graph-max-bs-decode 64` → `--cuda-graph-max-bs-decode 128`
- prefill delayer：`--prefill-delayer-mode coalesce` → 拿掉，`--enable-prefill-delayer` 保留
- GPU 記憶體：`--mem-fraction-static 0.74` → `--mem-fraction-static 0.80`
- SWA prefix tail：`--swa-prefix-tails 4096` → `--swa-prefix-tails 6144`
- MORI heap：優化後是 `MORI_SHMEM_HEAP_SIZE=15032385536`（14 GiB）
- 不變：`--prefill-decode-interval 32`
- 優化後的 lane 指令：`CONC=512 SCHED_AS=1024 PDI=32 MEM_FRAC=0.80 HICACHE_WRITE=write_back HSA_ENABLE_SDMA=0 MORI_SHMEM_HEAP_SIZE=15032385536 SRC=/sgl-workspace/sglang_56082/python AITER=/sgl-workspace/aiter_86f6e FLYDSL_DIR=/sgl-workspace/pydeps_fly055 EXTRA_SERVER_ARGS="--swa-prefix-tails 6144"`

**優化後（After）→ 優化後 + 靜態 EPLB**
- 加上 `--init-expert-location /shared_nfs/jacchang/dsv41_1125/eplb/c512_map_all.pt --ep-num-redundant-experts 0`

**ATOM（參考，不是我們的 stack）**
- `atom_stack_1208.sh`
- MegaMoE + `AITER_MEGA_SHARED_IN=1`
- online EPLB（layers 0–19）
- `--prefill-admit-policy adaptive`
- Mooncake Store DRAM KV offload
- `NCCL_IB_DISABLE=1`

## 說明

**c512 只有一項優化真正有收益：新 kernel stack 加上 c1024 的排程設定（sched1024）。** 吞吐 +10%，P90 interactivity +26%。這兩個改動是同時做的，沒辦法拆開看各自的貢獻：新 stack 在 c512 原本的排程下跑了兩次（`r2`、`sdma1`）都 hang 掉。

- **新 kernel stack**
  - aiter `86f6e5161`、flydsl 0.5.5、sglang `56082`。
  - 包含 sglang #54844 那組 PR，以及 #56082：把 DSV4.1 的 shared expert 傳進 aiter MegaMoEv2 fused route（`shared_in`）。
  - 舊 stack 是 aiter_8806 + flydsl 0.5.3。
- **sched1024：c512 改用 c1024 那套排程設定**
  - decode CUDA graph 的最大 batch 從 64 提高到 128。
  - decode 的 MegaMoE 容量（decode MTPR）從 512 提高到 1024，詳見下一節。
  - 關掉 prefill adaptive chunk：原本每個 rank 平常只給 8k token，request 等超過 40 秒才放到 16k；現在每次都直接用完整的 16k chunk。
  - 關掉 coalesce delayer：原本會把多個 prefill 延後湊成一批再做。
  - PDI 保留 c512 的 32，c1024 預設是 16。
- **其他跟著改的設定**
  - `mem-fraction-static` 從 0.74 改成 0.80。
  - `swa-prefix-tails` 從 4096 改成 6144。
  - MORI heap 設成 14 GiB。
- **hang 的原因還沒查到。** 換成 sched1024 之後只完整跑過一次一小時，沒有 hang。至於是 adaptive chunk、coalesce、graph bs 還是 MTPR 造成的，還沒有逐項拆開驗證。

**跟 ATOM 比**
- 吞吐約 92%，P90 約 71%。
- P90 tail（P85–P95 的 request）的 TPOT，我們 8.33 ms，ATOM 5.89 ms：
  - prefill 卡住 decode（stall）：2.84 vs 1.26 ms，佔差距的 65%。
  - decode step 本身：5.49 vs 4.63 ms，佔差距的 35%。

**靜態 EPLB 在 kernel 層級有效，但 end-to-end 沒有收益。**
- prefill MoE 每個 pass 從 145 ms 降到 105 ms（ATOM 是 100），verify MoE 每個 call 從 228 us 降到 205 us。
- 一小時的吞吐和 P90 都沒變：被 prefill 卡住的時間變少，但 decode step 變長，兩者抵銷。原因還在查。

**其他試過、沒收益的方向（20 分鐘 proxy run，所以沒放進表格）**
- `--enable-mixed-chunk`：結果不變。開了 DSpark 之後，每個 request 在一次 prefill pass 裡只多 1 個 token。
- 動態 EPLB（`--enable-eplb --eplb-rebalance-num-iterations 200`）：比 baseline 差 2–4%。每約 200 個 prefill pass 會 rebalance 一次，每次停 1–2 秒。

## decode MTPR 是什麼

MTPR 是 **max tokens per rank**，也就是 aiter MegaMoE 建立時固定的容量：每個 EP rank 一次 MoE 最多能送多少個 token row。

**有兩個 instance**
- SGLang 啟動時建兩個 MegaMoE instance，server log 會印出 `built capacity max_tok_per_rank=1024` 和 `=16384`：
  - decode 用的：`SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR`
  - prefill 用的：`SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR=16384`
- 每次 forward 依 row 數選用其中一個 instance。

**為什麼 decode MTPR 要跟 graph bs 一起調**
- DSpark verify 時，每個 request 一次送 5–6 個 row（draft block 5）。
- graph bs 128 最多有 128 × 6 = 768 個 row，超過 512 的容量，所以 graph bs 拉到 128 時，decode MTPR 也要提高到 1024 才放得下。

**代價**
- MegaMoE 的 dispatch / combine buffer 放在 MORI symmetric heap，大小和 MTPR 成正比：每 1024 個 MTPR token 約 0.51 GiB，再加上每層 large-input route 的 state。
- 所以 MTPR 越大，占的 heap 越多。

## Kernel 層級比較：SGLang vs ATOM（12-08 profile，c512，每個 rank）

資料來源：`prof_logs/decode_step_kernels_c512.txt`、`prof_logs/prefill_pass_c512.txt`，trace 在 `results_dep8/prof_c512_newstack` 和 `results_atom/atom_prof_c512`。兩邊用的 aiter 幾乎一樣（我們是 `86f6e5161`，ATOM 是 `e161aeea8`，只差兩個 config commit）。

**Decode cycle（verify + draft，batch 約每 rank 20 個 request）**

| category | SGLang ms | ATOM ms | gap ms | SGLang kernel | ATOM kernel |
|---|---|---|---|---|---|
| verify MoE | 8.82 | 8.00 | 0.82 | megamoe_small_stage1 (220 us/call) | same kernel (200 us/call) |
| non-kernel wall time (copy/memset overlaps kernels) | ~0.3 | ~0.05 | ~0.25 | Memcpy HtoD / DtoH, rare 20 ms calls | none |
| draft | 1.89 | 1.10 | 0.79 | draft MoE 0.43 + hipBLASLt GEMM + quant | propose_dspark |
| other (quant, indexer, topk) | 2.41 | 1.88 | 0.53 | _fp8_grid_quant (0.29), pa_mqa_logits_fp4_rowgroup, topk_main_kernel | bmm `_fq` (fused quant), opus_logits rows_kernel, radix_topk |
| attention | 1.98 | 1.51 | 0.47 | opus_mla_v41_prefill_a8w8 + fused_k_norm_rope_flashmla | aiter fused_norm_rope_attn_rope_cast (one kernel) |
| norm/act (mHC) | 1.36 | 0.94 | 0.42 | FlyDSL mega_mhc (14.5 us/call) | aiter HIP mega_mhc (11.5 us/call) |
| gemm | 2.12 | 1.99 | 0.13 | bmm_a8w8_mxscale | bmm_a8w8_mxscale |
| **decode cycle** | **18.9** | **15.9** | **3.0** | | |

- 12-09 16:05 台北更正 copy/memset 那一列：原本寫 0.84 / 0.04 ms，那是 memcpy 的 kernel 時間，但大部分跟其他 kernel 同時跑（verify kernel busy 17.41 ms，step wall 17.04 ms），不會真的拉長 step。改成「step wall 扣掉其他 kernel 之後剩下的時間」，SGLang 約 0.3 ms、ATOM 約 0.05 ms。

**Prefill pass（rank 0，每個 pass 約 15k token，kernel 時間）**

| category | SGLang ms | ATOM ms | gap ms | note |
|---|---|---|---|---|
| MoE | 150 | 99.5 | 50 | same megamoe_large kernel; expert imbalance (static EPLB: 105) |
| attention | 47.7 | 35.4 | 12 | SGLang: opus_mla prefill + _q_rope_quant + inverse_rope_group_quant; ATOM: one fused kernel |
| norm/act | 18.4 | 19.3 | -1 | |
| other | 56.8 | 64.9 | -8 | |
| **pass wall** | **284-329** | **229 (p50)** | | |

**結論**
- **SGLang 的 kernel 確實比較慢，而且不只是排程的問題。** decode cycle 慢 3.0 ms（16%），prefill pass 慢約 60 ms（約 25%）。
- **最大的一項 MoE 用的是同一個 kernel binary。** 慢的原因是 expert load 不平衡，不是 kernel 本身。靜態 EPLB 在 kernel 層級已經追平（prefill MoE 145 → 105 ms），但 end-to-end 沒有變快，原因還沒查清楚（見上面的 EPLB 段落）。
- **其餘約 2.2 ms/cycle 和約 12 ms/pass 是 kernel 選擇和 fusion 的差異。** ATOM 用的這些 kernel 我們的 aiter `86f6e` 裡**都已經有**：`aiter/ops/fused_norm_rope_attn_rope_cast.py`、`aiter/ops/mega_mhc.py`（HIP 版）、帶 `_fq` 的 fused quant bmm、radix topk、opus_logits。所以可以直接照抄 ATOM 的接法。
- **TTFT：我們其實比 ATOM 好**（1.56 vs 4.50 s）。差的是 TPOT（P90 interactivity）和吞吐（TTT）。

## 接下來的計劃（12-09 12:00 台北時間寫）

**1. PDI sweep 的結果與判斷**（node 150：PDI 48、node 151：PDI 64，各跑 1 小時，大約台北 13:00 跑完）
- 基準是 PDI 32：354,725 / 120.2。
- PDI 64 如果 P90 ≥ 140、吞吐掉不到 3%：c512 改用 PDI 64，再試 PDI 96，並用同樣的 PDI 重跑 c256 / c384，更新曲線。
- 如果 P90 上升但吞吐掉很多：改試 PDI 48，再把 prefill chunk 加大，讓每秒能 prefill 的量維持不變。
- 如果兩個都沒有變好：PDI 維持 32，資源全部轉到 kernel。
- 結果會補在下面的「進度紀錄」。

**2. Kernel：照抄 ATOM 的接法，依「省多少 ÷ 難度」排序**
- K1 mHC 換成 aiter HIP `mega_mhc`：預期 decode 省約 0.4 ms/cycle。API 參考 ATOM 的 `atom/model_ops/deepseek_v41/mhc_pre_delayed.py`。
- K2 verify attention 換成 aiter `fused_norm_rope_attn_rope_cast`：一個 kernel 取代 opus_mla + k_norm_rope。預期 decode 省約 0.5 ms，prefill 省約 12 ms/pass。參考 ATOM 的 `atom/model_ops/attentions/deepseek_v41/fp8_attention.py`。
- K3 把 quant fuse 進 bmm（`_fq`），拿掉 `_fp8_grid_quant_kernel`：預期省約 0.3 ms。
- K4 draft 從 1.9 ms 降到 1.1 ms：先把 SGLang draft 和 ATOM `propose_dspark` 的 kernel 列表逐一對照。
- K5 查 rare HtoD memcpy：平均 0.46 ms/step，偶爾一次 22–44 ms，128 KB 的 `aten::to` 在 `scheduler.run_batch` 裡。懷疑跟 `HSA_ENABLE_SDMA=0` 有關（copy 改在 compute queue 上排隊）。

**3. 每一項 kernel 改動的驗證流程**
- 單一 kernel 先和原本的版本比對數值，再看 microbench。
- GSM8K gate：`GATE=gsm8k SIM_ACC=0`，要 ≥ 0.90（基準 0.907）。
- 100 step 的 profile，確認 decode cycle 確實變短。
- 最後跑 1 小時 AgentX c512。

## 進度紀錄
- 12-09 11:25 台北：PDI 48（node 150）、PDI 64（node 151）開跑。

### 12-09 12:45 台北 PDI sweep 結果（c512，跑滿 1 小時）

| c512 run | tok/s/GPU | P90 intvty | ITL p50 / p90 | TTFT p50 / p90 | E2E p90 |
|---|---|---|---|---|---|
| PDI 32 (`exp_c512_newstack_sched1024`) | 354,725 | 120.2 | 7.7 / 8.3 ms | 0.97 / 1.56 s | 21.3 s |
| **PDI 48** (`exp_c512_sched1024_pdi48`) | **353,917** (-0.2%) | **139.9** (+16%) | 6.7 / 7.2 ms | 1.15 / 2.07 s | 21.0 s |
| PDI 64 (`exp_c512_sched1024_pdi64`) | 328,200 (-7.5%) | 158.3 (+32%) | 5.8 / 6.3 ms | 1.30 / 2.54 s | 20.0 s |
| Reference: ATOM | 385,392 | 172.1 | 5.1 / 5.8 ms | 1.23 / 4.50 s | 16.0 s |

- **PDI 48 等於白賺：** 吞吐不變，P90 +16%。c512 從現在起改用 PDI 48。
- **PDI 64 的 P90 更高（158），但吞吐掉 7.5%：** prefill 次數太少，每秒能 prefill 的量不夠。依照計劃的規則，先不採用。
- **結果和模型預估一致：** 預估 PDI 48 約 137、PDI 64 約 147，實測 139.9 和 158.3。
- **你同事的方向是對的：** 拿 TTFT 換 TPOT。但只靠 PDI 追不上 ATOM：吞吐差距（約 8%）沒有變，要靠 kernel。
- node 151 接著跑 `exp_c384_sched1024_pdi48`（c384 + PDI 48，12:51 台北 開始），補曲線上的點。

### 12-09 13:00 台北 kernel 改動（K1、K2）

程式碼在 `/shared_nfs/jacchang/dsv41_1125/sglang_fattn`（sglang_56082 的副本，裡面用 git 追蹤改動），兩個 env 預設都關閉：
- **K2 `SGLANG_HIP_DSV41_FUSED_ATTN_WO_A=1`：** decode / verify 的 attention 改用 aiter `fused_norm_rope_attn_rope_cast`，直接輸出 wo_a 需要的 block32 MXFP8，拿掉 q quant 和 `inverse_rope_group_quant` 兩個 kernel。
  - 改到的檔案：`opus_v41_attention_hip.py`、`deepseek_v4_backend_hip_radix.py`、`deepseek_v4.py`。
  - 如果條件不符（例如 q 已經是 FP8，或 cache 是 FP4），會自動走回原本的路徑。
- **K1 `SGLANG_HIP_DSV41_MEGA_MHC_HIP=1`：** mHC 的 bf16 / mxfp8 輸出改用 aiter HIP `mega_mhc`（就是 ATOM 用的 kernel），`fn` 只 shuffle 一次。改到的檔案是 `deepseek_v4_fused_mhc.py`。

Unit test（`tools/test_fused_attn_wo_a.py`、`tools/test_hip_mega_mhc.py`，用 CUDA graph replay 量 GPU 時間）：

| test | numerics vs current path | current us/call | new us/call |
|---|---|---|---|
| K2, T=126 (verify bs 21), H 64, swa 128, topk 512 | rel err 4.1e-3, scales 99.98% equal | 38.2 | 34.0 |
| K2, T=150 | rel err 3.8e-3 | 40.4 | 34.4 |
| K2, T=24 | rel err 7.7e-3 | 27.8 | 20.5 |
| K1, T=126, mxfp8 out | bitwise equal except norm 1e-5 | 8.8 | 8.8 |
| K1, T=150, mxfp8 out | same | 12.0 | 10.4 |
| K1, T=16384, mxfp8 out | same | 370.8 | 360.8 |

- **K2 每個 decode step 大約省 0.17–0.24 ms（40 層），約 1%。**
- **K1 在單獨測試裡幾乎沒差別。** trace 裡的 14.3 對 11.5 us 差距，在單獨測試裡看不到，所以 K1 的收益很小。
- 13:00 台北：node 150 在跑 GSM8K gate（K1 + K2，`SIM_ACC=0`，PDI 48）：`results_dep8/gate_gsm8k_fattn_mhc`。

### 重新整理：decode cycle 3.0 ms 的差距，哪些是 kernel 能拿回的

完整的 kernel 列表在 `prof_logs/sgl_verify_top60.txt`、`prof_logs/atom_decode_top60.txt`、`prof_logs/sgl_draft_top40.txt`。

| item | gap ms / cycle | fix | status |
|---|---|---|---|
| verify MoE (same kernel, 222.6 vs 198.6 us/call) | 0.96 | expert balance (static EPLB: 205 us) | kernel-level done, e2e flat; retest with PDI 48 |
| draft (1.87 vs 1.10 ms) | 0.77 | compare kernel by kernel with ATOM propose_dspark | next |
| GEMM tiles + hipBLASLt (incl. 260 us lm_head) | 0.36 | lm_head: drop --enable-dp-lm-head (vocab-parallel like ATOM) | queued on 150 |
| q quant + inverse rope quant | ~0.2 | K2 fused attention | gate passed, 1 h run on 150 |
| `_dense_to_csr` + `_mxfp8_quant_rows` | ~0.35 | K3: CSR once per index source; quant into bmm (`_fq`) todo | K3 queued on 151 |
| mHC | ~0.2 in trace, ~0 in isolation | K1 HIP mega_mhc | gate passed, 1 h run on 150 |

### draft 1.87 vs 1.10 ms 的 kernel 拆解（`prof_logs/sgl_draft_top40.txt`、`prof_logs/atom_draft_top30.txt`）

| draft item | SGLang ms | ATOM ms | note |
|---|---|---|---|
| mHC (stats + sinkhorn + post + combine) | 0.167 | 0.069 | ATOM uses mega_mhc_small_m |
| markov sampling (GEMM + partial + finish) | 0.206 | 0.086 | ATOM: _markov_stage1 + argmax |
| big hipBLASLt GEMM (lm_head?) | 0.235 | 0.115 | 232 vs 115 us per call |
| bf16 x fp8-grid GEMM vs bmm_a8w8 `_fq` | 0.128 | 0.038 | |
| MoE (same kernel) | 0.411 | 0.328 | |
| standalone quant + rmsnorm | 0.112 | 0.013 | |

- 上面幾項加起來約 0.6 ms，是 draft 差距 0.77 ms 的主要部分。
- **下一步（K4）：** draft 的 mHC 改走 mega mHC，markov sampling 改用 ATOM 的兩段式 kernel，並查 lm_head GEMM 的 shape。（13:20 台北更新：已經查到原因不在 tile，是 `--enable-dp-lm-head` 讓每個 rank 都讀完整的 lm_head，見最後一段。）

### 12-09 13:05 台北 K1 + K2 GSM8K gate 通過

| gate (SIM_ACC=0, PDI 48) | GSM8K accuracy | mean accept len |
|---|---|---|
| baseline new stack (`gate_gsm8k_newstack`) | 0.907 | 3.388 |
| K1 + K2 (`gate_gsm8k_fattn_mhc`) | 0.901 | 3.382 |

- 差 0.006，在 1319 題的統計誤差內（約 ±0.008），accept length 也一樣。
- server log 確認 fused 路徑有被用到：`V4.1 attention returns the wo_a mxfp8 operands`。
- 改動已 commit 在 `sglang_fattn`：`8d495fd`。
- 13:10 台北：node 150 開跑 `exp_c512_pdi48_fattn_mhc`（c512 + PDI 48 + K1 + K2，1 小時），對照組是 PDI 48 的 353,917 / 139.9。預期 decode step 約快 1–2%，可能落在雜訊範圍內。

### 12-09 13:10 台北 目前排程（兩個 node 都排滿，job 到 22:14 台北）

| node | now | queued next |
|---|---|---|
| 150 | `exp_c512_pdi48_fattn_mhc_r2` (c512, PDI 48, K1+K2), ends ~14:40 Taipei | `gate_gsm8k_k12_nodplm` -> `exp_c512_pdi48_k12_nodplm` (1 h) -> `exp_c512_pdi56_fattn_mhc_r2` (1 h) |
| 151 | `exp_c384_sched1024_pdi48` (c384, PDI 48), ends ~14:10 Taipei | `gate_gsm8k_k123` (K1+K2+K3 GSM8K) -> `exp_c512_pdi48_k123` (1 h) -> `exp_c256_sched1024_pdi48` |

**接下來的 kernel 工作（依收益排序）**
- K4 draft（0.6 ms 可拿回）：draft 的 mHC 目前走 `make_amd_hc_boundary` 的分段 kernel（stats + sinkhorn + post + combine），要改成 mega mHC；markov sampling 在 bs > 16 時會走 hipBLASLt addmm 加 partial / finish（約 0.2 ms），ATOM 的兩段式只要 0.086 ms。
- K3：`_dense_to_csr`（每層 4.4 us）在 Reindex / Reuse 層共用 top-k 時，可以每個 forward 只建一次；`_mxfp8_quant_rows` 改用帶 `_fq` 的 bmm。
- GEMM tile：verify 的 `flydsl_mxpsh_64x64x512`（19.7 us，每 step 33 次）對上 ATOM 的 `48x64x512`（17.9 us）。兩邊用同一份 aiter tuned csv（`dsv41_a8w8_blockscale_mxscale_bpreshuffle`），tile 是依 M 查表選的，所以差別來自 M 不同（CUDA graph 補 batch 的大小），不是 config 的問題。可以考慮把 SGLang 的 `cuda-graph-bs` 切細一點，減少補到的空 row。
- MoE 不平衡（0.96 ms / cycle、50 ms / prefill pass）仍然是最大的一項；靜態 EPLB 在 kernel 層級有效，但 end-to-end 測不出來，原因待查。

### 12-09 13:15 台北 K3：decode / verify 的 top-k CSR 每個 index source 只建一次

- 每個 verify step 有 39 次 `_dense_to_csr_kernel`（4.4 us，共 0.17 ms）。SWA 的 CSR 早就有快取，剩下 38 次是每層各自把 compressed top-k 轉成 CSR。
- V4.1 的 40 層裡只有 8 層（`index_source_layer_ids` 2, 8, 14, 20, 24, 28, 32, 36）會改寫 top-k，其他層讀的是同一個 buffer。prefill 路徑早就按 ratio 快取（`_OpusPrefillState.topk_csr`），decode 沒有。
- 做法：把 CSR 存進每個 step 的 `_aiter_sparse_masked_indices` dict，key 以 ratio 開頭。indexer 改寫前會呼叫 `drop_folded_sparse_indices(ratio)`，這個 key 會跟著一起被清掉。decode 路徑裡所有改寫 top-k 的地方都會經過 `_low_ratio_index_topk`，所以失效時機是正確的。
- 預期每 step 從 38 次降到 8 次，省約 0.13 ms（約 0.7%）。
- flag 是 `SGLANG_HIP_DSV41_TOPK_CSR_CACHE=1`（預設關閉），commit 為 `sglang_fattn` 的 `3aee7d6`。在 node 151 上先跑 GSM8K gate，再跑 1 小時 c512。
- ATOM 的 decode profile top 60 裡沒有類似的 dense-to-CSR kernel（它怎麼餵 index list 還沒查）。之後如果要把剩下的 8 次也省掉，可以讓 radix top-k 直接輸出 CSR。

### 12-09 13:20 台北 事故：第一次 K1 + K2 run 被我的 K3 修改弄壞，已重排

- `exp_c512_pdi48_fattn_mhc` 在 13:14 台北、還沒開始量測前就掛了：`AttributeError: 'Envs' object has no attribute 'SGLANG_HIP_DSV41_TOPK_CSR_CACHE'`。
- 原因：我在這個 run 正在使用的 `sglang_fattn` 上直接改 code。server 已經載入舊的 `environ.py`，之後才 lazy import 新版 backend。
- 接在後面自動起來的 `exp_c512_pdi56_fattn_mhc` 也被我停掉了，因為沒有 K1 + K2 PDI 48 這個對照組，PDI 56 的結果很難解讀。
- 這兩個目錄（`exp_c512_pdi48_fattn_mhc`、`exp_c512_pdi56_fattn_mhc`）作廢，不要拿來比較。
- 之後改 code 一律改在另一份 copy，不碰有 lane 在跑的 tree。
- node 150 的新排程見上表，第一個是重跑 `exp_c512_pdi48_fattn_mhc_r2`。

### 12-09 13:20 台北 新發現：`--enable-dp-lm-head` 讓每個 rank 每個 step 都讀完整的 lm_head

| item | SGLang | ATOM |
|---|---|---|
| draft head GEMM (us / call) | 232-239 | 115 |
| draft head GEMM (ms / draft step) | 0.235 | 0.107 |
| verify head GEMM (ms / verify step) | ~0.21 | not in top 60 |
| lm_head layout | replicated per DP rank (`--enable-dp-lm-head`) | vocab-parallel over 8 GPUs |
| vocab sampling | full vocab on each rank | `_markov_stage1` per shard + `allgather_vec<float>` + argmax |

- 1.32 GB 的 bf16 lm_head（129,280 × 5,120）讀一遍約 250 us，SGLang 的 232 us 已經跑到頻寬上限，問題在架構，不在 kernel。
- SGLang 其實已經有分片 vocab 的路徑：`SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD`（預設開）、`VocabShard` gather，以及 `sharded_accept_hip.py`（draft logits 留在分片上做 rejection sampling），只是被 `--enable-dp-lm-head` 擋住沒用到。
- 實驗：`agentx_dsv41_dep8_exp6.sh` / `run_dep8_exp6.sh`，也就是 exp5 加上 `DP_LM_HEAD=0` 開關（拿掉 `--enable-dp-lm-head`）。先跑 GSM8K gate，再跑 1 小時 c512。每個 decode cycle 最多可以拿回約 0.3 ms，但 target 的 logits 改成分片後，會多出 DP gather 和 logits all-gather 的成本，實際效果要看 run 的結果。

### 12-09 14:13 台北 c384 + PDI 48 結果（node 151，跑滿 1 小時）

| c384 run (tools/window_metrics.py, 60 min window) | tok/s/GPU | P90 intvty |
|---|---|---|
| PDI 32 (`exp_c384_newstack_sched1024`) | 279,961 | 136.5 |
| **PDI 48** (`exp_c384_sched1024_pdi48`) | **285,732** (+2.1%) | **155.2** (+13.7%) |

- c384 也是吞吐和 P90 都變好，PDI 48 在 c384 和 c512 都適用。
- 上表和 CSV 裡的 c384 舊值（278,608）差一點，是因為計算工具不同；上表兩列都用同一個工具算。
- node 151 接著跑 `gate_gsm8k_k123`（K1 + K2 + K3 的 GSM8K），然後是 1 小時的 `exp_c512_pdi48_k123`。

### 12-09 14:15 台北 K1 + K2 重跑的中途數字（node 150，還沒跑完）

| c512 PDI 48 (window_metrics) | 10 min | 20 min | 30 min |
|---|---|---|---|
| baseline `exp_c512_sched1024_pdi48` | 260,790 / 133.4 | 312,939 / 138.9 | 328,322 / 140.7 |
| K1 + K2 `exp_c512_pdi48_fattn_mhc_r2` | 262,175 / 136.8 | 317,590 / 141.6 | 333,077 / 142.4 |

- 30 分鐘時：吞吐 +1.4%，P90 +1.2%，跟 kernel 預估的約 1% 一致。60 分鐘的結果約 14:45 台北 出來。

### 12-09 14:30 台北 P90 tail 拆解（`tools/agentic_tail_dp.py`，P85–P95 的 request）

完整輸出：`prof_logs/tail_c512_pdi_sweep.txt`、`prof_logs/tail_c256_c384.txt`。

| run | TPOT ms | step part ms | stall part ms | stall share | chunk gap ms (one decode cycle) | decode bs p10/p50/p90 |
|---|---|---|---|---|---|---|
| c512 PDI 32 | 8.33 | 5.49 | 2.84 | 34.1% | 18.59 | 22/24/27 |
| c512 PDI 48 | 7.16 | 5.12 | 2.04 | 28.4% | 17.70 | 18/20/23 |
| c512 PDI 64 | 6.33 | 4.80 | 1.53 | 24.2% | 16.71 | 15/17/18 |
| ATOM c512 | 5.89 | 4.63 | 1.26 | 21.4% | 15.58 | 15/19/23 |
| c384 PDI 32 | 7.34 | 4.91 | 2.42 | 33.0% | 16.62 | 14/16/21 |
| c384 PDI 48 | 6.45 | 4.65 | 1.79 | 27.8% | 16.10 | 13/15/18 |
| c256 PDI 32 | 6.46 | 4.28 | 2.18 | 33.7% | 14.62 | 8/10/15 |

- TPOT 本身約 2/3 是 decode step、1/3 是 prefill stall；但跟 ATOM 的差距，主要來自 stall。
- 以 c512 PDI 48 為例，差距 1.27 ms 中 stall 占 0.78、step 占 0.49。
- decode batch 差不多的時候（PDI 48 是 20，ATOM 是 19），每個 decode step 仍然慢 14%：17.70 vs 15.58 ms。

### 12-09 14:33 台北 修正 lm_head 實驗

- 原本排的 `DP_LM_HEAD=0`（只拿掉 `--enable-dp-lm-head`）會走 DP hidden gather 加上整個 vocab 的 logits all-gather，比現在更慢。
- SGLang 的分片 verify 在 DP attention 下不會啟用：`_sharded_verify_layout_ok` 要求 `not do_tensor_parallel_all_gather_dp_attn`。
- 改成 `DP_LM_HEAD=0` 加上 `--enable-tp-lm-head-all-to-all`：lm_head 分到 8 張卡，logits 用 all-to-all 只送回各自 DP rank 的 row。
- 新的 tag：`gate_gsm8k_k12_tplmh` → `exp_c512_pdi48_k12_tplmh`。舊的 `gate_gsm8k_k12_nodplm` 沒有跑就取消了。

### 12-09 15:05 台北 K1 + K2 跑滿 1 小時

| c512 PDI 48 (window_metrics 60 min) | tok/s/GPU | P90 intvty |
|---|---|---|
| baseline `exp_c512_sched1024_pdi48` | 355,554 | 139.9 |
| K1 + K2 `exp_c512_pdi48_fattn_mhc_r2` | 359,453 (+1.1%) | 142.2 (+1.6%) |
| Reference: ATOM | 385,392 | 172.1 |

- K1 + K2 + K3 的 GSM8K 是 0.905（`gate_gsm8k_k123`），1 小時的 c512 正在 node 151 上跑。

### 12-09 15:05 台北 更正：EPLB 在 end-to-end 沒收益，原因不是 batch 變大

完整輸出：`prof_logs/tail_eplb_1h.txt`（兩個都是 c512 PDI 32 跑滿 1 小時）。

| c512 PDI 32, 1 h | no EPLB | static EPLB |
|---|---|---|
| tok/s/GPU (60 min) | 356,300 | 354,686 |
| P90 intvty | 120.2 | 117.7 |
| run decode batch p10/p50/p90 | 13/21/27 | 13/21/27 |
| P40-P60 TPOT ms | 7.69 | 7.83 |
| P40-P60 decode batch p50 | 22 | 22 |
| P40-P60 chunk gap ms | 17.90 | 19.01 |
| P85-P95 TPOT ms (step / stall) | 8.33 (5.49 / 2.84) | 8.51 (5.94 / 2.57) |
| P85-P95 decode batch p50 | 24 | 24 |
| per-user ms/token at bs 17-24 (p50) | 7.61 | 7.77 |

- 我之前說「decode batch 從 20.6 變成 25.4」，那是 100 個 step 的 profile 快照，不代表整個小時。1 小時下兩邊的 batch 分布完全一樣。
- 真正的現象：同樣的 batch，開 EPLB 之後每個 decode cycle 變慢約 6%（17.90 → 19.01 ms）。stall 只少了 0.2–0.3 ms，所以 P50 和 P90 都略差。
- 但 profile 裡 verify 的 GPU kernel 反而變快：MoE 每個 step 在 bs 22 時是 8.74 ms（沒開），bs 24 時是 7.96 ms（開）。所以多出來的時間不在 verify kernel 裡。可能在 draft、host 端，或偶發的大 HtoD memcpy（map_all 的 profile 裡有一次 665 ms）。要在同一個 batch 下、兩邊都抓 draft 一起比，才能確定。

### 12-09 15:05 台北 lm_head 實驗：exp6 script 有 bug，已修好並重排

- `DP_LM_HEAD=0` 時，`$([ ... ] && echo ...)` 回傳 1，script 有 `set -e`，所以不留任何訊息就退出了。兩個 tplmh lane 都在幾秒內結束，接在後面的 PDI 56 直接起跑（這個 run 本身是正常的）。
- 修法：改成在 array 之前先用 `if` 設好 `DP_LM_HEAD_ARG`。兩種模式都用 DRY_RUN 確認過。

| node | now | next |
|---|---|---|
| 150 | `exp_c512_pdi56_fattn_mhc_r2` (ends ~16:05 Taipei) | `gate_gsm8k_k12_tplmh` -> `exp_c512_pdi48_k12_tplmh` (~17:45) -> `exp_c256_sched1024_pdi64` (~19:05) |
| 151 | `exp_c512_pdi48_k123` (ends ~15:40 Taipei) | `exp_c256_sched1024_pdi48` (~17:00) -> `exp_c384_sched1024_pdi64` (~18:20) |

### 名詞說明

- **K1**：mHC 改用 aiter 的 HIP `mega_mhc`（ATOM 用的就是這個），取代 FlyDSL 版。flag 是 `SGLANG_HIP_DSV41_MEGA_MHC_HIP=1`。
- **K2**：decode / verify 的 attention 改用 aiter `fused_norm_rope_attn_rope_cast`，一個 kernel 做完 attention、inverse RoPE 和 wo_a 需要的 MXFP8 quant，拿掉兩個獨立的 quant kernel。flag 是 `SGLANG_HIP_DSV41_FUSED_ATTN_WO_A=1`。
- **K3**：decode / verify 時，每個 ratio 的 top-k CSR 只在 index source 層建一次（每 step 38 次降到 8 次）。flag 是 `SGLANG_HIP_DSV41_TOPK_CSR_CACHE=1`。
- **sched1024**：c512 改用 c1024 recipe 的排程設定（decode graph bs 128、decode MTPR 1024、固定的 16k prefill chunk、不開 coalesce delayer）。
- **chunk gap（decode cycle）**：一個 request 兩次輸出之間的時間，也就是一次 verify + draft。每次平均吐出約 3.59 個 token，所以「每 token 的 step 時間 ≈ chunk gap ÷ 3.59」，再加上 stall 就是 TPOT。

### 12-09 15:30 台北 verify 差距逐項歸類（`prof_logs/sgl_verify_top60.txt` vs `prof_logs/atom_decode_top60.txt`）

| verify item | SGLang ms/step | ATOM ms/step | type |
|---|---|---|---|
| step wall | 17.04 | 14.35 | |
| MoE megamoe_small_stage1 (same kernel) | 8.91 (222.6 us/call) | 7.94 (198.6 us/call) | expert imbalance; cross-rank start spread only 0.03 vs 0.02 ms |
| attention + q quant + inverse rope | 1.03 + 0.29 + 0.23 + 0.24 | 1.25 + 0.18 | not fused (K2 fuses it) |
| indexer logits | 0.33 (pa_mqa_logits_fp4_rowgroup) | 0.32 (opus_logits rows + kv) | equal |
| top-k | 0.34 (topk_main) | 0.33 (radix_topk) | equal |
| router gate | 0.18 | 0.18 | equal |
| standalone quant + CSR | 0.19 + 0.17 | none | not fused (K3 cuts CSR) |
| flydsl GEMM 64x64 vs 48x64 | 0.66 (33.3 calls) | 0.51 (28.6 calls) | tile follows M; fewer calls in ATOM |
| mHC | 1.35 (norm/act) | 0.95 | K1 |
| copy/memset | 6.65 but kernel busy only 2% above step | 0.04 | mostly overlapped; real non-kernel time ~0.3 ms |

- 更正：前面 decode cycle 表裡的「copy/memset 差 0.80 ms」高估了。那些 DtoH / HtoD memcpy 大多跟 kernel 同時進行（kernel busy 17.41 ms，step 只有 17.04 ms）。
- indexer、top-k、router 兩邊一樣快，不需要換。
- 最大的一項還是 MoE 不平衡（約 1 ms / cycle）。靜態 EPLB 在 kernel 層級已經修好，但 end-to-end 沒反應，因為同樣的 batch 下 decode cycle 慢了 6%。查出這 6% 是什麼，收益會比 K1–K3 大得多。

## 12-09 16:30 台北：EPLB 謎團、K3 hang、152/153 計畫

**EPLB 沒變快的原因找到了。** 在 MI355X 上一開 EPLB，SGLang 就停用 fused ROCm router gate（EPLB 的 `mega_gate` 只支援 NVIDIA Blackwell），改走 aiter `topk_gating`，再加上 id gather 和 3 次 `_fill_padded_rows`。多出來的時間剛好吃掉 MoE 省下的部分：

| per verify step | ms |
|---|---|
| MoE saved by EPLB | ~0.78 |
| `_fill_padded_rows_kernel` (120 calls) | +0.509 |
| logical-to-physical id gather (43 calls) | +0.261 |
| aiter `topk_gating` vs fused `_router_gate_kernel` | +0.012 |

- 修正在新的 tree `sglang_eplb`（不動 `sglang_fattn`），開關是 `SGLANG_HIP_ROUTER_GATE_STATIC_EPLB=1`。fused gate 在同一個 launch 裡完成 logical→physical 轉換和 padded row mask；post-process 不再 remap。
- Kernel 單元測試（`sglang_eplb/test_router_gate_map.py`）：weights 和原版 bit-exact，ids 等於原版 ids 套 map 的結果。

| run (60 min unless noted) | tok/s/GPU | P90 intvty |
|---|---|---|
| K1K2 PDI48 | 359,453 | 142.2 |
| K1K2 PDI56 | 348,829 | 151.0 |
| K1K2K3 PDI48 (20 min, then HANG at 15:03 Taipei) | 318,817 | 141.9 |
| K1K2 PDI48 (same 20 min) | 317,590 | 141.6 |

- K3 幾乎沒有收益，還遇到一次 hang（8 個 rank 全在 extend metadata 等 GPU，GPU 100%），所以先拿掉。
- `hang_watch2.sh`（`launch_lane.sh` 之後的 lane 都會用）會在 hang 時用 rocgdb 記下每張 GPU 正在跑哪個 kernel（`hang_gpu_dispatch.txt`），用來找出是哪個 rank 沒到。

| node | plan (Taipei) |
|---|---|
| 150 | tp-lm-head all-to-all: GSM8K gate, 1h c512 PDI48 (~16:35-17:55), c256 PDI64 (~18:00-19:20) |
| 151 | c256 PDI48 (ends ~16:25), c384 PDI64 (~16:30-17:50) |
| 152 | K1K2 + EPLB + fused gate: GSM8K gate (started 16:24), 1h c512 PDI48 (~17:00-18:20) |
| 153 | image load, then profile A/B at c512 (K1K2 vs K1K2 + EPLB + fused gate), then 1h c512 PDI56 of EPLB build |

## 12-09 16:50 台北 更新

| run | tok/s/GPU | P90 intvty | note |
|---|---|---|---|
| c256 PDI32 (60 min) | 204,983 | 154.9 | |
| c256 PDI48 (60 min) | 208,693 | 175.0 | node 151 |
| GSM8K K1K2 + EPLB + fused gate | 0.909 | | baseline 0.907 |

- c256 用 PDI48 比 PDI32 好：吞吐 +1.8%，P90 +20。
- tp-lm-head all-to-all 不能跑：server 啟動就報 `DSpark with dp attention requires --enable-dp-lm-head`。要讓 lm_head 分片，得先改 DSpark 的 draft 路徑。
- 目前：150 跑 c256 PDI64（台北 16:16 開始），151 跑 c384 PDI64，152 跑 1h c512 PDI48 K1K2 + EPLB + fused gate（16:48 開始），153 跑 profile A 的第一組（server 冷編譯 flydsl 中）。

## 12-09 17:40 台北：152 EPLB gate c512 1h hang、重跑

| run | node | start (Taipei) | result |
|---|---|---|---|
| gate_gsm8k_k12_eplbgate | 152 | 16:30 | GSM8K 0.909 |
| exp_c512_pdi48_k12_eplbgate | 152 | 17:05 window | HANG 17:24 (18.5 min into window) |
| exp_c512_pdi48_k12_eplbgate_r2 | 152 | 17:36 launch | running, same settings |

- hang 當下 8 張 GPU 都 100%（GPU 上有 kernel 在 spin）。
- py-spy：DP0-5、DP7 卡在 `exchange_sync_rows`（`dp_attn.py:87/92`，DP attention 每步的 CPU gather/broadcast），全部在等 DP6；DP6 卡在 HiCache direct `transfer_kv_per_layer_direct_pf_lf`（`kvcacheio.py:241`，`sched_yield`），在等自己的 GPU 把 copy 做完。
- 推測（未證實）：`HSA_ENABLE_SDMA=0` 時 HiCache copy 是 blit kernel，需要 CU；如果 DP6 的 GPU 被一直 spin 的 kernel（MegaMoE）佔住，copy 排不進去，DP6 就進不了下一步。沒有證據顯示是 EPLB gate 造成的，和 K3、之前 c512 的 hang 是同一類（Type B）。
- rocgdb 的 `info dispatches` 這次沒拿到：`head -80` 只留下 `[New LWP]` 那些行。已改成先濾掉 thread 行、再 `head -200`（`hang_watch2.sh` 和 repo 的 `Agentic/DSv4.1/hang_watch.sh`）。r2 若再 hang，就能看到每張 GPU 在跑哪個 kernel。

## 12-09 18:10 台北：PDI64、EPLB gate profile、venv 互刪、今晚排程

**PDI64 at c256 / c384（1h，sglang_56082，沒有 K1K2）**

| run | tok/s/GPU | P90 Int |
|---|---|---|
| exp_c256_sched1024_pdi48 | 207,720 | 175.0 |
| exp_c256_sched1024_pdi64 | 208,456 | 188.5 |
| exp_c384_sched1024_pdi48 | 284,349 | 155.2 |
| exp_c384_sched1024_pdi64 | 286,272 | 169.5 |
| ATOM c256 (InferenceX) | 222,237 | 238.7 |
| ATOM c384 (InferenceX) | 303,239 | 201.6 |

- c256 / c384 的 PDI64 吞吐量不變、P90 多約 14。c512 的 PDI64 吞吐掉了 7%（328,200 / 158.3），所以只有 c256 / c384 改用 64。

**EPLB gate profile（153，c512 PDI48 K1K2，verify bs 22-26，8 個 rank 合計）**

| profile | verify steps | step ms | MoE ms | MegaMoE us/call | copy/memset ms |
|---|---|---|---|---|---|
| prof_c512_pdi48_k12 | 192 | 17.39 | 9.04 | 225.8 | 1.48 |
| prof_c512_pdi48_k12_eplbgate | 239 | 15.37 | 7.81 | 195.3 | 0.41 |

- EPLB gate 讓 verify 快 2.0 ms（-11.6%）。MegaMoE 每次 call 快 13.5%（rank 之間不用等最慢的），原本 EPLB 多出的 `index_elementwise` / `_fill_padded_rows` 也都沒了。verify MoE 7.81 ms 已經比 ATOM 的 8.00 快。
- Draft step 1.82 ms（ATOM 1.10）。verify 和 draft 各有一個 hipBLASLt bf16 GEMM 約 230 us，是 lm_head：`--enable-dp-lm-head` 讓每個 rank 都讀整個 bf16 lm_head。DSpark 在 DP attention 下強制要 dp-lm-head，但有 `--speculative-dspark-lm-head-dtype fp8`（gfx95 用 `torch._scaled_mm`，只影響 draft，verify logits 不變），今晚在 152 測。
- 資料：`prof_logs/eplbgate_ab_verify_bs22_26.txt`、`prof_logs/eplbgate_draft_bs22_26.txt`、`prof_logs/eplbgate_ab_bs22_26.txt`。

**venv 互刪（150 c256 PDI64 的 result json 沒寫出來）**
- InferenceX `benchmark_lib.sh` 第 3087 行在 source 時把 `AIPERF_DEPS_READY` 重設成 0，所以我們 source 之前 export 的 `AIPERF_DEPS_READY=1` 沒有作用：每個 lane 都會 `rm -rf` 共用的 `agentx-runtime-dsv41/p6767/venv` 再重裝。今天 4 個 node 共用，別的 node 重裝時 150 剛好在寫 json，就找不到 venv 的 python 了。
- c256 PDI64 用 `tools/rewrite_result.sh` 從 `aiperf_artifacts` 補出 json（208,456 / 188.5）。
- 修正：`run_dep8_exp5.sh` 的 `RUNTIME_ROOT` 改成 `agentx-runtime-dsv41-$(hostname -s)`，每個 node 一份（repo 的 `agentx_client.sh` 和 driver 也一樣）。

**今晚排程（全部 1h，K1K2；`tools/watch_lanes.sh` 監控）**

| node | run | expected end (Taipei) |
|---|---|---|
| 152 | exp_c512_pdi48_k12_eplbgate_r2 | 19:20 |
| 152 | exp_c512_pdi48_k12_eplbgate_fp8lmh | 21:05 |
| 153 | exp_c512_pdi56_k12_eplbgate | 19:40 |
| 153 | exp_c384_pdi64_k12_eplbgate | 21:25 |
| 153 | exp_c256_pdi64_k12_eplbgate | 23:10 |
| 150 | exp_c256_pdi96_k12 | 19:40 |
| 150 | exp_c1024_pdi16_k12 | 21:25 |
| 151 | exp_c384_pdi80_k12 | 19:40 |
| 151 | exp_c1024_pdi32_k12 | 21:25 |

- node 到期：150 / 151 22:14，152 22:50，153 00:13。

### 12-09 18:20 台北：EPLB gate r2 也 hang，root cause 指向 HiCache write_back 的 blit copy

- 152 r2（c512 PDI48 K1K2 EPLB gate，17:52 開始量）18:02 hang，跟 r1 一樣 EPLB gate 連續 2 次都 hang。
- rocgdb：8 個 GPU **都沒有任何 dispatch 在跑**（GPU use 100% 是假象）。只有 DP0 / DP6 的 QID 0 小 queue（4096）有 2 個 packet 一直沒被消化（Read < Write 差 2）。
- py-spy：8 個 scheduler 都在 prefill `alloc_for_extend` → `evict_for_alloc` → HiCache write_back（`backup_node_for_write_back` → `start_writing`）：
  - DP0 / DP1：`transfer_kv_all_layer_direct_lf_pf` → ROCr `BlitKernel::SubmitLinearCopyCommand` 在 `sched_yield` 等；
  - DP2 / DP3 / DP6 / DP7：`move_indices` → ROCr `BusyWaitSignal::WaitRelaxed` 等 signal；
  - DP4 / DP5：在 `exchange_sync_rows` 等別的 rank。
- 結論：不是 MegaMoE。是 `HSA_ENABLE_SDMA=0` 時 ROCr 用 blit kernel 做 hipMemcpy，write_back 的 copy packet 送進 queue 之後 GPU 從來沒有執行它，等於 ROCr 層的 deadlock。12-04 c1024 用 SDMA=1 時也是 write_back 卡住。EPLB gate 讓 step 變快、eviction 更頻繁，所以更容易撞到。
- 對策：HiCache 改用 `--hicache-io-backend kernel --hicache-mem-layout page_first`（GLM-5.3-Flash 一直用這組，從來沒 hang 過；DSV4 的 host pool 也支援），用 GPU kernel 直接搬 KV，不走 hipMemcpy / blit。152 的 fp8lmh 先停掉，18:13 改跑這組：

| node | run | start (Taipei) | expected end (Taipei) |
|---|---|---|---|
| 152 | exp_c512_pdi48_k12_eplbgate_iokernel | 18:13 | 19:30 |

- 資料：`results_dep8/exp_c512_pdi48_k12_eplbgate_r2/hang_pyspy.txt`、`hang_gpu_dispatch.txt`。
- 18:27 台北：153 之後的兩個 EPLB gate run 也改成 io kernel + page_first（目前在跑的 exp_c512_pdi56_k12_eplbgate 是 io direct，照跑當對照）：

| node | run | expected end (Taipei) |
|---|---|---|
| 153 | exp_c384_pdi64_k12_eplbgate_iokernel | 21:25 |
| 153 | exp_c256_pdi64_k12_eplbgate_iokernel | 23:10 |

### 12-09 19:00 台北：io kernel 也 hang，改測 HIP HW queue 數量

| run | node | window start (Taipei) | result |
|---|---|---|---|
| exp_c512_pdi48_k12_eplbgate_iokernel | 152 | 18:32 | HANG 18:47 (15 min into window) |
| exp_c512_pdi56_k12_eplbgate (io direct) | 153 | 18:14 | no hang at 18:55, running |

- io kernel 這次 8 個 rank 都卡在 `_build_late_layer_tail_metadata`（`deepseek_v4_backend_hip_radix.py:2328`，extend metadata 等 GPU 的 `BusyWaitSignal`），跟 K3 那次（151）的 hang 一樣。所以 HiCache 的 copy 只是其中一個會被卡住的地方，不是原因。
- 共同點（r2、io kernel 都有 rocgdb 資料）：某個 rank 的 queue 有 packet 沒被處理（Read < Write：QID 0 小 queue 差 2；io kernel 那次 DP0 的 compute queue QID 2 還差 213），但**整台 GPU 沒有任何 dispatch 在跑**。也就是 queue 最前面是一個 barrier packet，在等一個永遠不會到的 signal。
- 今天的 hang：K3（151）1 次，EPLB gate（152）3 次。不開 gate 的 1h run 很多次都沒 hang；153 的 EPLB gate 也還沒 hang。所以 gate 只是讓機率變高（step 變快、同步更頻繁），不像是 gate kernel 寫錯（kernel 只在 0-383 內讀 map，寫入也不會出界）。
- 假設：HIP 預設 `GPU_MAX_HW_QUEUES=4`（dump 裡每張 GPU 只有 5 條大 queue 加 1 條小 queue），SGLang 的 stream（main、alt、HiCache、DSpark、RCCL、MORI 等）多過 HW queue 數就會共用。如果 stream A 的 wait barrier 排在 HW queue 前面，而它在等的 event 是之後才由同一條 HW queue 上的 stream B 送出，就會 deadlock，症狀正好是「有 packet 但沒有 dispatch」。
- 測試：152 用跟 r1 / r2 完全一樣的設定（io direct），只加 `GPU_MAX_HW_QUEUES=16`（已確認 server process 有這個 env）：

| node | run | start (Taipei) | expected end (Taipei) |
|---|---|---|---|
| 152 | exp_c512_pdi48_k12_eplbgate_hwq16 | 18:56 | 20:15 |

### 12-09 19:50 台北：EPLB gate 放棄（hang 4 次 + 分鐘級 stall），改測 fp8 draft lm_head

| run | node | tok/s/GPU | P90 intvty | TPOT mean ms | TTFT mean s | note |
|---|---|---|---|---|---|---|
| exp_c512_pdi56_fattn_mhc_r2 (K1K2, no EPLB) | | 347,151 | 151.0 | 5.9 | 3.73 | 0 stalls >= 10 s |
| exp_c512_pdi56_k12_eplbgate | 153 | 306,974 | 152.2 | 6.4 | 6.69 | stalls 152 s + 240 s |
| exp_c512_pdi48_k12_eplbgate_hwq16 | 152 | | | | | HANG 19:12 |
| exp_c256_pdi96_k12 | 150 | 209,313 | 209.5 | 4.3 | 1.93 | |
| exp_c384_pdi80_k12 | 151 | 282,010 | 182.0 | 4.9 | 2.87 | |

- `GPU_MAX_HW_QUEUES=16` 有生效（每張 GPU 9-11 條 queue），但 152 還是 hang（量測 9 分鐘）。HW queue 共用的假設不成立。
- 這次的 rocgdb 很清楚：**8 張 GPU 全在跑 `megamoe_large_stage1`（grid 131072，prefill 大路徑）互相 spin 等**。7 個 scheduler 在 `process_batch_result_idle`（這一輪 idle），只有 DP5 在 `process_batch_result_prefill`。主 queue 後面各排 44 個 packet，DP5 排 1074 個。也就是 MegaMoE prefill 的 cross-rank 同步沒對上。
- 153 那組沒 hang 的 EPLB gate，量測期間 DP0 log 有兩段 152 s 和 240 s 的空白（都在 300 s hang 門檻以下，所以沒被判 hang）。同樣的統計在不開 gate 的 c512 PDI48 / PDI56、c256 PDI96、c384 PDI80、只有 EPLB placement 的 1h run 上都是 0 次。EPLB gate 的 -12% 就是這兩段 stall 造成的，kernel 本身的加速（verify -11.6%）被完全吃掉。
- 結論：EPLB gate 會讓 MegaMoE 的 prefill 路徑出現 cross-rank stall，有時恢復，有時 deadlock。root cause 還沒找到：gate kernel 讀寫都在範圍內，gate 只有在 MegaMoE 路徑對 padded row 給 id 384 這點跟原版一致。下一步要在 MegaMoE prefill 路徑比對各 rank 每次 call 的 token 數、是否 fallback 到 fused MoE。今晚不再跑 EPLB gate，repo recipe 的 EPLB 也維持 opt-in。
- HW queue 16、io kernel 都不是解法，也不放進 recipe。
- 150 的 c256 PDI96：吞吐 +0.4%、P90 +21（209,313 / 209.5，PDI64 是 208,456 / 188.5）。151 的 c384 PDI80：吞吐 -1.5%、P90 +12.5（282,010 / 182.0，PDI64 是 286,272 / 169.5）。

**fp8 DSpark draft lm_head（K1K2，不開 EPLB；`--speculative-dspark-lm-head-dtype fp8`）**

| node | run | start (Taipei) | expected end (Taipei) |
|---|---|---|---|
| 152 | gate_gsm8k_k12_fp8lmh | 19:44 | 20:05 |
| 152 | exp_c256_pdi64_k12_fp8lmh | 20:05 | 21:25 |
| 153 | exp_c512_pdi48_k12_fp8lmh | 19:44 | 21:05 |
| 153 | exp_c384_pdi64_k12_fp8lmh | 21:05 | 22:25 |
| 150 | exp_c1024_pdi16_k12 (running) | | 21:25 |
| 151 | exp_c1024_pdi32_k12 (running) | | 21:25 |

- 如果 GSM8K 掉超過 0.01（K1K2 是 0.907），153 的 fp8lmh 就停掉。

| GSM8K gate (19:53 Taipei) | accuracy | accept len |
|---|---|---|
| gate_gsm8k_newstack (K1K2 base) | 0.907 | 3.388 |
| gate_gsm8k_k12_fp8lmh | 0.908 | 3.395 |

- fp8 draft lm_head 準確度和 accept length 都沒掉，153 的 1h c512 照跑，152 接著跑 c256 PDI64。

### 12-09 20:10 台北：c1024 PDI16（沒開 EPLB gate）也 hang，指向 ROCr blit queue

| run | node | window start (Taipei) | result |
|---|---|---|---|
| exp_c1024_pdi16_k12 (K1K2, no EPLB) | 150 | 19:39 | HANG 19:59 (detected; ~15 min into window) |

- 7 個 rank 在 CPU collective（`c10d::Work::wait`）等 DP4。DP4 卡在 HiCache `move_indices`（io direct 的 `device_indices.cpu()`，一個很小的 D2H copy），在 ROCr `BusyWaitSignal` 等。
- DP4 的 queue：QID 0（大小 4096）Read < Write 差 2，其他 queue 都是空的，整張 GPU 沒有 dispatch。跟 r2（152）、io kernel（152）、K3（151）是同一個樣子。
- 所以 hang 不是 EPLB gate 獨有的，是 ROCr 層的 copy 問題：`HSA_ENABLE_SDMA=0` 時，hipMemcpy 交給 `hsa_amd_memory_async_copy`，由 ROCr 內部的 blit queue（就是 QID 0 這條）執行，先放一個 barrier packet 等 stream 的 signal，再放 copy kernel。barrier 等的 signal 永遠沒到，copy 就永遠不跑。EPLB gate 會讓 copy 和同步更頻繁，所以 152 上 4/4 都中。
- 測試：HIP 的 `GPU_FORCE_BLIT_COPY_SIZE`（單位 KB）讓小於這個大小的 copy 改用 shader blit kernel，直接排在 stream 自己的 queue 上，不經過 ROCr 的 blit queue，也就沒有跨 queue 的 barrier。150 用最容易 hang 的設定（c512 PDI48 K1K2 EPLB gate，152 上 4/4 都在 9-18 分鐘內 hang）加上 `GPU_FORCE_BLIT_COPY_SIZE=1048576`：

| node | run | start (Taipei) | expected end (Taipei) |
|---|---|---|---|
| 150 | exp_c512_pdi48_k12_eplbgate_shadercopy | 20:08 | 21:30 |

### 12-09 20:25 台北：153 c512 fp8lmh 也 hang（一樣在 ROCr blit copy）

| run | node | window start (Taipei) | result |
|---|---|---|---|
| exp_c512_pdi48_k12_fp8lmh (K1K2, no EPLB) | 153 | 20:02 | HANG 20:15 (detected; ~8 min into window) |

- DP1 / DP2 / DP6 卡在 `rocr::AMD::BlitKernel::SubmitLinearCopyCommand` 的 `sched_yield`，DP5 卡在 HiCache `move_indices` 等 signal，DP0 的 GPU 在 `megamoe_small_stage1` 等其他 rank。
- 今天 7 次 hang（K3、EPLB gate x4、c1024 PDI16、c512 fp8lmh）全都停在 ROCr BlitKernel 的 copy（SubmitLinearCopyCommand 或它的 signal）。跟 fp8 lm_head / EPLB gate 本身無關，它們只是讓 copy 更頻繁或時間點不同。
- fp8lmh 的 c512 throughput 沒量到；150 的 shader copy 測試若通過，c512 fp8lmh 要用 shader copy 重跑。
- 153 接著跑 exp_c384_pdi64_k12_fp8lmh（20:23 啟動，沒有 shader copy）。

### 12-09 21:00 台北：shader copy 33 分鐘沒 hang、c1024 PDI32、剩餘排程

| run | node | tok/s/GPU | P90 intvty | TPOT mean ms | note |
|---|---|---|---|---|---|
| exp_c1024_pdi32_k12 | 151 | 394,811 | 107.8 | 8.3 | 1h, no hang |
| exp_c1024_pdi8 (earlier) | | 489,125 | 45.1 | | |
| exp_c512_pdi48_k12_eplbgate_shadercopy | 150 | | | | 33 min into window at 20:58, no hang, no stall >= 10 s |

- shader copy 那組跟 152 上 4/4 hang 的設定一樣，只多了 `GPU_FORCE_BLIT_COPY_SIZE=1048576`。之前同樣的設定都在 9-18 分鐘內 hang，或在第 10、25 分鐘 stall 好幾分鐘。
- c1024 PDI32：P90 107.8，吞吐比 PDI8 少 19%。c1024 的 PDI 要看目標是吞吐還是 P90。

| node | run | expected end (Taipei) | purpose |
|---|---|---|---|
| 150 | exp_c512_pdi48_k12_eplbgate_shadercopy | 21:30 | hang fix + EPLB gate e2e |
| 151 | exp_c512_pdi48_k12_fp8lmh_shadercopy_20m | 21:40 | fp8lmh early read (20 min K1K2 PDI48: 317,590 / 141.6) |
| 152 | exp_c512_pdi48_k12_shadercopy | 22:41 | shader copy cost vs 357,725 / 142.2 |
| 153 | exp_c512_pdi48_k12_fp8lmh_shadercopy | 23:10 | fp8lmh 1h |

### 12-09 21:35 台北：EPLB gate + shader copy 跑滿 1h，c512 368,966 / 151.4

| run (1h) | node | tok/s/GPU | P90 intvty | TPOT mean ms | TTFT mean s |
|---|---|---|---|---|---|
| exp_c512_pdi48_k12_eplbgate_shadercopy | 150 | 368,966 | 151.4 | 6.0 | 2.10 |
| K1K2 PDI48 (best so far) | | 357,725 | 142.2 | | |
| exp_c512_pdi56_k12_eplbgate (no shader copy) | 153 | 306,974 | 152.2 | 6.4 | 6.69 |
| ATOM c512 (InferenceX) | | 385,392 | 172.1 | | |
| exp_c256_pdi64_k12_fp8lmh | 152 | 207,948 | 189.3 | 4.6 | 1.36 |
| K1K2 c256 PDI64 | | 208,456 | 188.5 | | |

- **沒有 hang，量測區間也沒有任何 >= 10 s 的 stall。** 同樣的設定沒有 shader copy 時，在 152 上 4/4 都 hang。比 K1K2 PDI48 吞吐 +3.1%、P90 +9.2。跟 ATOM 的差距從 -7.2% / -29.9 縮到 -4.3% / -20.7。
- 這說明 EPLB gate 在 kernel 層的收益（verify -11.6%）真的有轉成 end-to-end，之前被 ROCr blit queue 的 stall / hang 蓋掉了。
- fp8 lm_head 在 c256 沒有收益（207,948 / 189.3 vs 208,456 / 188.5）。
- repo recipe（還沒 commit）：預設 `GPU_FORCE_BLIT_COPY_SIZE=1048576`，per-conc 表加上 c512 EPLB=1 和 c1024 PDI32。等 152 的 K1K2 + shader copy 結果（量 shader copy 自己的成本）出來再 commit。

### 12-09 21:40 台北：fp8lmh + shader copy 20 分鐘、最後排程

| run (20 min) | node | tok/s/GPU | P90 intvty |
|---|---|---|---|
| exp_c512_pdi48_k12_fp8lmh_shadercopy_20m | 151 | 323,465 | 149.8 |
| K1K2 PDI48 (20 min, earlier) | | 317,590 | 141.6 |

- fp8 lm_head + shader copy 在 20 分鐘內：吞吐 +1.9%、P90 +8.2（兩個一起變，要用 152 的 K1K2 + shader copy 1h 拆開）。
- 153 原本排的 K1K2 + fp8lmh + shader copy 1h 改成全部疊上去（EPLB gate + shader copy + fp8lmh），跟 150 的 EPLB gate + shader copy（368,966 / 151.4）比，就是 fp8lmh 的貢獻。

| node | run | expected end (Taipei) |
|---|---|---|
| 152 | exp_c512_pdi48_k12_shadercopy | 22:35 |
| 153 | exp_c384_pdi64_k12_fp8lmh | 21:45 |
| 153 | exp_c512_pdi48_k12_eplbgate_shadercopy_fp8lmh | 23:10 |

| run (1h) | node | tok/s/GPU | P90 intvty |
|---|---|---|---|
| exp_c384_pdi64_k12_fp8lmh (21:47 Taipei) | 153 | 287,608 | 172.7 |
| K1K2 c384 PDI64 | | 286,272 | 169.5 |

- fp8 lm_head 在 c384：吞吐 +0.5%、P90 +3.2，很小但不是負的（c256 持平）。這個 run 沒有 shader copy，也沒有 hang。

### 12-09 22:30 台北：EPLB gate + shader copy + fp8lmh 在 153 hang；shader copy 不是完整解法

| run | node | window start (Taipei) | result |
|---|---|---|---|
| exp_c512_pdi48_k12_eplbgate_shadercopy_fp8lmh | 153 | 22:05 | HANG ~22:09 (detected 22:14) |

- 8 個 rank 都在 `_build_late_layer_tail_metadata`（extend metadata）等 ROCr `BusyWaitSignal`。GPU 沒有 dispatch，**所有 queue 都沒有 pending packet**，也就是某個 signal 再也不會被觸發。跟 152 io kernel 那次 hang 是同一個樣子。
- 152 上確認 launcher 的 env 裡有 `GPU_FORCE_BLIT_COPY_SIZE=1048576`（scheduler 的 `/proc/<pid>/environ` 被 setproctitle 蓋掉，看不出來，不過它繼承的是 launcher 的 env）。
- 結論：shader copy 讓 150 那組 EPLB gate 跑滿 1h 沒 hang（之前 152 上 4/4 都 hang），但它不是完整的解法。150 那次可能只是運氣好，或機率降低了。368,966 / 151.4 要重現過才算數。
- 重跑：

| node | run | start (Taipei) | expected end (Taipei) |
|---|---|---|---|
| 153 | exp_c512_pdi48_k12_eplbgate_shadercopy_r2 | 22:27 | 23:45 |
| 150 | exp_c512_pdi48_k12_eplbgate_shadercopy_fp8lmh_r2 | 22:27 | 23:45 |
| 152 | exp_c512_pdi48_k12_shadercopy (running) | 21:30 window | 22:35 |

- 150 拿到新的 hold job（387152，可用到 12-10 15:12 台北）。151 的 job 已到期。
- repo recipe 的 shader copy 預設先不 commit，等重跑結果。

### 12-09 22:30 台北：node 預約變更

| job | node | Slurm time limit | starts after | releases at (Taipei) |
|---|---|---|---|---|
| 399795 Jacob_GLM_hold_20261210_n150 | 150 | 24 h | 387152 ends (12-10 00:00) | 12-11 00:00 |
| 399796 Jacob_GLM_hold_20261210_n153 | 153 | 24 h | 387151 ends (12-10 00:00) | 12-11 00:00 |
| 399797 Jacob_GLM_hold_20261210_n152a | 152 | 24 h | 396329 ends (12-09 22:50) | 12-10 22:50 |
| 399798 Jacob_GLM_hold_20261210_n152b | 152 | 2 h | 399797 ends | 12-11 00:00 |

- 12-10 的兩個標準 hold（387153、387154）已取消，12-11 的（387155、387156）沒動。
- 新的 hold 都用 `--nodelist` 綁定 node。在現有的 job 釋放 node 之前，它們會停在 Pending（Resources）；script 會 sleep 到 12-11 00:00 台北為止。QoS 上限是 24 h，所以 152 拆成兩段。
- `--nodelist` 只是在排隊，不是保留：node 一釋放，同 priority 的其他 job 也可能先拿到。

## 12-09 22:45 台北：最大的瓶頸是 prefill stall，不是 kernel；新計畫

P90 tail（P85-P95 的 request）拆解，`prof_logs/tail_c512_best_1209.txt`：

| c512 | TPOT ms | step part ms | stall part ms | stall share | decode cycle ms | decode bs p50 | P90 intvty | P90 intvty, stalls removed |
|---|---|---|---|---|---|---|---|---|
| SGLang best (K1K2 + EPLB gate + shader copy) | 6.62 | 4.93 | 1.69 | 25.5% | 16.99 | 19 | 151.4 | 195.8 |
| ATOM | 5.89 | 4.63 | 1.26 | 21.4% | 15.58 | 19 | 172.1 | 212.5 |

- 跟 ATOM 的差距只剩 0.73 ms / token（stall 0.43、step 0.30），decode batch 已經一樣大。剩下的 kernel 差距分散在很多項，每項只占 decode cycle 的 1-4%（draft 0.7 ms 最大），所以 kernel 這條路的上限就是追平 ATOM（吞吐 +4%、P90 +12%），沒辦法帶來大幅領先。
- **最大的一塊是 prefill stall：占 P90 TPOT 的 25.5%。** 在 DP attention 下，任何一個 rank 在 prefill，8 個 rank 的 decode 都得停下來，等整個 prefill pass 跑完。把 stall 完全拿掉，P90 上限是 195.8（比 ATOM 的 172.1 高 14%）。
- prefill pass 的 rank 平衡（token 加權的 sum / (8 x max)）是 0.80：有一部分是在等最慢的 rank，但 MoE 是跨 rank 共同計算的，所以這不是主因。
- 現有的 `--enable-mixed-chunk` 是把 decode 當成「每個 request 1 個 token」併進 extend。DSpark 每個 request 要 verify 5 個 token，所以不能直接用。

**新計畫（依收益排序）**

| item | target | expected gain | first step |
|---|---|---|---|
| P0 hang | every config survives 1 h | prerequisite | reruns on 150/153; cut blocking D2H syncs in scheduler path |
| P1 spec-aware mixed prefill + verify | stall 1.69 -> ~0.4 ms | P90 +20-25%, tput up | design: verify rows as extend segments in the prefill forward |
| P2 DSV4.1 decode monokernel (c128/c256) | small-batch step | c256 P90 gap -12% | check sgl-amd-mono deepseek_v41 status |
| kernel leftovers (draft 0.7 ms) | step 4.93 -> 4.6 | ~5% | after P1 |

### 12-09 22:40 台北：shader copy 單獨的效果（152，沒有 hang）

| c512 PDI48, 1h | tok/s/GPU | P90 intvty | stall part ms (P85-P95) |
|---|---|---|---|
| K1K2 | 357,725 | 142.2 | 2.09 |
| K1K2 + shader copy | 361,350 | 144.8 | 1.62 |
| K1K2 + shader copy + EPLB gate | 368,966 | 151.4 | 1.69 |

- shader copy 本身沒有成本：+1.0% / +2.6（stall 變少）。EPLB gate 再加 +2.1% / +6.6。
- repo recipe 已 commit + push（SGLang-benchmarks `2deb91d`）：預設 `GPU_FORCE_BLIT_COPY_SIZE=1048576`，註解寫明它只降低 hang 的機率（EPLB gate c512 沒有它 4/4 hang，有它 1/2 hang）；per-conc 表加上 c512 EPLB=1 和 c1024 PDI32。

### 12-09 22:55 台北：更正 22:45 的計畫，並找到 prefill stall 裡最大的一塊

**更正**
- 22:45 寫的「把 stall 拿掉，P90 上限 195.8」和「P1 P90 +20-25%」都是錯的。prefill 的計算本身不會消失：DSpark verify 塞進 prefill pass，只是讓 running request 在每個 pass 裡多做 1 次 verify。PDI48 大約每 50 個 decode cycle 才有一個 pass，所以只省約 1-2%。只有像 vLLM 那樣把 prefill 切成小塊、每一步都跟 verify 混在一起，才能讓 prefill 的 MoE 搭 decode 的權重讀取一起做，但這要好幾天，而且 TTFT 會變差。P1 先不做。
- 「kernel 這條路的上限是追平 ATOM」也不對：decode 的 MoE 兩邊用的是同一顆 kernel，離 HBM 頻寬上限還很遠（見下面），做快了是兩邊都沒有的收益。

**decode：MoE 離 roofline 多遠（EPLB gate profile，verify bs ~24）**

| item | value |
|---|---|
| megamoe_small_stage1 per layer | 195.3 us |
| weights read per layer per rank (48 routed + 1 shared expert, FP4 + scales) | ~0.92 GB |
| achieved HBM bandwidth | ~4.7 TB/s |
| per layer at 6.5 TB/s | ~142 us |
| saving per decode cycle (40 layers) | ~2.1 ms of 17.0 |

- kernel 在 aiter `aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py`（FlyDSL）。195 us 裡也包含跨 rank 的 dispatch / combine。下一步先用 microbenchmark 拆出權重讀取和通訊各占多少。

**prefill stall：每個 pass 裡 GPU 有約 65 ms 是空的（prof_c512_pdi48_k12_eplbgate，rank 0 和 rank 3）**

| prefill pass | wall ms | EXTEND ms | GPU idle before EXTEND ms | GPU idle after EXTEND ms |
|---|---|---|---|---|
| 1 | 275.0 | 243.4 | 4.3 | 18.8 |
| 2 | 374.3 | 265.6 | 48.0 | 53.3 |

- 空的時候 CPU 在 `scheduler.get_next_batch_to_run` 裡做 HiCache load back：`sgl_kernel::transfer_kv_all_layer_direct_lf_pf`（io backend direct）一次 173 ms，發了 1332 次 `hipMemcpyAsync`，每次約 130 us。8 個 rank 都一樣，而且 DP attention 的 `gloo:gather` 要等最慢的 rank，所以 GPU 跑完 EXTEND 之後還要空等。
- ATOM 的 pass 是 wall 228.6 / kernel busy 219.6 ms，幾乎沒有空檔。
- 如果把這段空檔完全拿掉，stall 從 1.69 降到約 1.35 ms / token，P90 大約 151 → 159。
- 18:32 那次 io kernel run 會 hang，是在加 shader copy 之前。22:54 在 152 重新跑：best 設定 + `--hicache-io-backend kernel --hicache-mem-layout page_first`，1h，`exp_c512_pdi48_k12_eplbgate_shadercopy_iokernel`。

**node（全部 24h，從 22:48 台北開始）**

| node | job | window (Taipei) |
|---|---|---|
| 150 | 399795, then 399862 | 12-09 22:48 - 12-11 00:00 |
| 152 | 399797, then 399798 | 12-09 22:48 - 12-11 00:00 |
| 153 | 399796, then 399863 | 12-09 22:48 - 12-11 00:00 |

**CSV**：`/home/jacchang/dsv41flash-agentx-fp4-dep8-4lines-1209.csv`，4 條線：ATOM、vLLM（InferenceX API 12-09 抓的，vLLM DEP8 12-03 的 c256 / c512）、SGLang server settings、SGLang best。c1024 拿掉。產生的 script 是 `tools/make_agentx_csv_4lines.py`。

### 12-09 23:05 台北：stall 差距拆解，對照 ATOM

| prefill pass (~15-16k tokens a rank) | wall ms | kernel busy ms | GPU idle ms |
|---|---|---|---|
| SGLang best stack (EPLB gate, 2 passes) | 324.7 | 253.8 | 70.9 |
| ATOM (p50 wall) | 228.6 | 219.6 | 9.0 |

- 跟 ATOM 差 0.73 ms / token = stall 0.43 + step 0.30。stall 的差距來自 pass 長了 96 ms：GPU 空等 62 ms，kernel 34 ms。
- 空等那段是 scheduler thread 在做 HiCache load back（io backend direct，在 CPU 上逐頁 memcpy）。佐證：只加 shader copy（改變 hipMemcpy 的走法），stall 就從 2.09 降到 1.62。
- ATOM 的做法（`atom/kv_transfer/offload/hybrid/dsv4/connector.py` `start_load_kv`）：load 丟給背景的 `_load_executor`，等 `load_finished` 之後 request 才進 prefill，scheduler 那一步完全不等。
- P1（照 vLLM 的 mixed step）取消，之後只對照 ATOM。

### 12-09 23:10 台北：150 的 fp8 lm_head 重跑 hang，改跑 profile A/B

| run | node | result |
|---|---|---|
| exp_c512_pdi48_k12_eplbgate_shadercopy_fp8lmh_r2 | 150 | HANG 22:51 |

- hang 位置跟之前一樣在 HiCache：DP4、DP7 卡在 `HiCacheController.move_indices`（cache_controller.py:1216），DP1 卡在 `Event.synchronize`，其他 rank 在 `MLPSyncBatchInfo.all_gather` 等。EPLB gate + shader copy + fp8 lm_head 這組已經 hang 2/2。
- 150 改跑 `chains/run_150_prof_io.sh`：best 設定 io direct 與 io kernel 各跑一次 profile（300 步，量測開始 10 分鐘後），比較 prefill pass 裡 GPU 空等多久。兩個跑完大約 00:40 台北。

### 12-09 23:40 台北：recipe 改成最佳設定，fork branch，給同事的草稿

- recipe 預設值改成目前最好的設定：c256 PDI96、c384 PDI80、c512 PDI48 加上 EPLB。driver 的 `--no-eplb` 可以關掉 EPLB。用 DRY_RUN 比對過，跟 best run 的 server 參數和環境變數一致。SGLang-benchmarks commit `a002de9`，已經 push。
- repo 裡的 patches 是最新的：3 個 patch 套到 `sglang_56082` 之後，跟 `sglang_eplb` 逐檔比對完全一樣。
- fork branch：Jacob0226/sglang `dsv41-agentx-mi355x-1209`（`f262a33e0e`），Jacob0226/aiter `dsv41-agentx-mi355x-1209`（`03bcb6c47`）。
- driver 的路徑和 container 名稱改成跟著 `$USER` / `$HOME`，同事可以用自己的帳號跑。
- 給同事的草稿：`progress_1209_draft.md`。
- CSV 改成每條線、每個 conc 只放一個點（c384 拿掉 fp8 lm_head 那個點）。

### 12-09 23:48 台北：c512 EPLB gate + shader copy 重跑（153）

| c512 PDI48, 1h | tok/s/GPU | P90 intvty |
|---|---|---|
| exp_c512_pdi48_k12_eplbgate_shadercopy (150) | 368,966 | 151.4 |
| exp_c512_pdi48_k12_eplbgate_shadercopy_r2 (153) | 368,556 | 151.4 |

- 第二次也沒有 hang，結果幾乎一樣。recipe 的 c512 預設值（commit `a002de9`）確認可以重現。
- 23:49 153 開始跑 `exp_c384_pdi80_k12_shadercopy`（1h）：用 recipe 現在的 c384 預設值（PDI80、K1K2、shader copy）重跑。原本的 282,010 / 182.0 是在 shader copy 變成預設之前量的。大約 01:35 跑完。

### 12-10 00:05 台北：iokernel 在 152 hang；發現 hang 會被 rocgdb attach 解開，改成自動 kick

| run | node | result |
|---|---|---|
| exp_c512_pdi48_k12_eplbgate_shadercopy_iokernel | 152 | HANG 23:49 (at ~2/3 of the measured phase) |

- 8 個 rank 全部卡在 `_build_late_layer_tail_metadata` 的 `torch.tensor(tail_lens_cpu, device=...)`（pageable H2D 同步），每條 HSA queue 的 Read 等於 Write，沒有 dispatch 在跑。shader copy 沒有根治，只是換了卡住的位置。
- 關鍵發現：hang_watch 依序 rocgdb attach 8 個 scheduler 之後，server 在 5 到 10 秒內自己恢復。回頭查今天 11 次 hang，8 次都是這樣（fp8lmh 3 次全部、iokernel 2 次、EPLB gate 2 次、c1024 1 次）。所以這不是軟體 deadlock，而是 GPU queue 停住，被 debugger 的 queue suspend/resume 重新排程之後就跑完。
- 排除的原因：每張 GPU 只有 1 個 KFD process、6 條 queue（`sched_policy=0`，沒有 oversubscription）；`numa_balancing`、KSM、proactive compaction 都是 0；KFD `evicted_ms` 全部是 0。
- 新的 `hang_watch3.sh`：scheduler 停 20 秒、而且 `/metrics` 還有 running request 時，先用 py-spy 記錄每個 rank 卡在哪，再平行 rocgdb attach 踢一下，每次寫進 `$RDIR/KICKS`；連踢 3 次沒恢復才 dump 並停 lane。`launch_lane.sh` 改用它，150 和 153 正在跑的 lane 也補上了。
- 這是讓實驗能跑完的 workaround，不是 fix。之後的結果會一併列出 kick 次數；每次 kick 大約讓所有 request 停 25 到 35 秒，會拉低 P90。
- 00:02 152 開始跑 `exp_c512_pdi48_k12_eplbgate_shadercopy_fp8lmh_kick`（best + fp8 DSpark lm_head，1h），大約 01:35 跑完。

### 12-10 00:40 台北：MegaMoE small-input kernel 時間戳分析（150，8-rank microbench）

工具：`tools/bench_megamoe_small.py`（8 rank，48 個 local expert 全部被打到，含 shared expert），`aiter_ts` 是加了時間戳的 aiter copy（`AITER_FLYDSL_MEGA_TS=1`，每個 CTA 在每個階段記 `s_memrealtime`）。production 跑的是 bucket 256 的 kernel（`dcu224 ... en7 ... v41sh1m64n128x256`，trace 中位數 195 us），bench 的 T=224 是同一個 kernel。

| T=224, rank 0 | n CTAs | role done (us) | plan (us) | GEMM1 end median/max (us) |
|---|---|---|---|---|
| producer | 224 | 22.4 | 29.1 | 120.5 / 137.4 |
| shared GEMM1 | 62 | 107.8 | 110.8 | 116.2 / 169.9 |
| other (idle until plan) | 226 | 1.8 | 29.1 | 152.2 / 173.1 |

- 每個 GEMM1 unit 讀 655 KB 權重，512 個 CTA 同時跑、每個 48 us，合起來大約 7 TB/s，GEMM1 期間 HBM 已經滿了。之前以為「每個 CTA 被延遲卡住」是錯的，加深 GEMM1 預取（下表 g1pf3）也證實沒用。
- 真正浪費的是 plan 之前的 29 us：dispatch 是 xGMI-bound（每個 rank 大約 7 MB），這段時間只有 62 個 CTA 在讀 shared 權重，HBM 幾乎閒著。
- shared GEMM1 只分給 62 個 CTA，每個要跑 105 us，跑完才去搶 routed unit。bucket 512（T=320）把它分到 254 個 CTA，中位數 5 us。

| A8W4 bucket 256 knob, 8 ranks | T=224 (us) | T=160 (us) |
|---|---|---|
| base (2 runs) | 203.9 | 188.4 |
| shared_dispatch_cu 128 + xcd | 200.3 | 188.6 |
| + shared_tile (128,64,128) | 197.1 | 188.4 |
| + n_major 2 | 198.0 | 188.5 |
| ring GEMM1 pf 3 / nbuf 5 | 203.1 | 190.1 |
| ring GEMM2 pf 3 | 219.2 | 201.2 |

- 每一組的輸出 checksum 跟 base 完全一樣（bit for bit）。
- bucket 512 的 shared 分配方式套到 bucket 256：T=224 快 3.3%，T=160 不變。每層大約省 6 us，40 層大約 0.26 ms/cycle，不大。
- 下一步：測試 plan 之前先把 routed 權重預取進 MALL（256 MB Infinity Cache）是否有效。如果有效，讓 plan wait 期間閒著的 CTA 去預取，潛力大約每層 20 us。

## 12-10 10:00 台北：昨晚的結果、prefill pass 重新比較、今天的三條 lane

**昨晚的結果（c512 PDI48，1h）**

| run | TTT/GPU | P90 Int | gate |
|---|---|---|---|
| previous best (exp_c512_pdi48_k12_eplbgate_shadercopy) | 368,966 | 151.4 | 0.903 |
| p3draftwoa (draft fp8 wo_a) | 364,579 | 151.1 | 0.903 |
| p4greedyfold (greedy draft + 2D markov fold) | 368,767 | 152.4 | 0.901 |
| p2moe rerun | 364,458 | 150.2 | - |
| p5 (draft mega mHC + fp8 lm_head) | - | - | 0.894 |
| c384 PDI80 p2moe | 285,169 | 184.2 | - |

- 同設定重跑落在 364k 到 369k 之間（約 1% 雜訊）。draft 的這幾個改動都量不出收益。
- p5 的 gate 差 0.001，1h 被自動跳過。
- 台北 02:00 左右我的 session 中斷，150 / 152 / 153 從 02:42 / 04:42 / 02:54 起閒置到 09:00。

**更正：prefill pass 的 GPU 空等不是 65 ms**
- 12-09 23:05 寫的「每個 pass 空等約 65 ms，來自 HiCache load back」只看了 2 個 pass，其中一個剛好有 load back。
- 用 `prof_c512_best_iodirect` / `prof_c512_best_iokernel`（各 6 個 pass）重算，空等是 18-27 ms。CPU 層的 hit rate 只有 0.0001，load back 很少發生。

| ms per pass (rank 0) | SGLang (iodirect, 6 passes) | ATOM (2 passes) | gap |
|---|---|---|---|
| tokens | 16,056 | 15,518 | - |
| wall | 276.8 | 220.2 | 56.6 |
| GPU idle | 26.7 | 0.7 | 26.0 |
| attention | 49.5 | 36.1 | 13.4 |
| moe | 105.1 | 93.9 | 11.2 |
| copy/memset | 11.2 | 0.8 | 10.4 |
| norm/act + gemm + other | 87.6 | 94.5 | -6.9 |

- 每個 token 的 prefill 慢 21%（17.2 對 14.2 us）。
- attention：SGLang 是 `opus_mla_v41_prefill` 33.2 + `_q_rope_quant` 6.4 + `inverse_rope_group_quant` 6.3 ms，ATOM 的 prefill 用 decode 那顆 `fused_norm_rope_attn_rope_cast`，33 ms。

**估算收益（相對目前 best）**

| item | P90 Int | TTT/GPU |
|---|---|---|
| gap to ATOM today | +13.7% | +4.4% |
| prefill pass to ATOM level | +5-6% | +5% |
| all 3 verify kernel fusions | +2% | +2% |
| wo_a fused quant only | +0.6% | +0.6% |

- P50 TTFT 輸 ATOM 是 PDI 等待造成的：PDI32 時 SGLang 的 P50 是 c256 0.73 / c384 0.85 s，跟 ATOM 的 0.71 / 0.90 一樣。

**wo_a fused quant（sglang_p6 = p4 + `SGLANG_HIP_DSV41_WO_A_FUSED_QUANT=1`）**
- aiter `batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant`（ATOM 用的 `_fq`），在 wo_a 的 epilogue 直接輸出 wo_b 要的 mxfp8，拿掉 `_mxfp8_quant_rows`。
- `tools/bench_woa_fq.py`（G=8, N=1024, K=4096）：1 到 16384 行的 codes / scales 跟現在的路徑 bit-identical。

| rows | unfused us | fused us |
|---|---|---|
| 22 | 10.0 | 7.8 |
| 128 | 12.2 | 9.5 |
| 16384 | 512.2 | 437.3 |

- GSM8K gate 0.914（`gate_gsm8k_k12_eplbgate_p6woafq`）。

**prefill fused attention（sglang_p7 = p6 + `SGLANG_HIP_DSV41_FUSED_ATTN_WO_A_PREFILL=1`）**
- `_fused_attn_wo_a_rope` 原本只在 decode / verify 回傳 (cos, sin, positions)；p7 讓一般的 EXTEND 也走同一個 fused 分支。prefill 用的 inputs（SWA cache、page indices、壓縮 cache）跟 decode 一樣，所以 backend 不用改。

**今天的 lane（台北）**

| node | run | expected end |
|---|---|---|
| 153 | p6 gate (0.914), then `exp_c512_pdi48_k12_eplbgate_shadercopy_p2moe_p6woafq` 1 h | ~11:20 |
| 152 | `prof_c512_best_long`: 1000-step profile (~20 passes) + 60 s py-spy on DP0 / DP3 | ~10:30 |
| 150 | `atom_prof_c512_long`: ATOM 20 s profile (~15 passes), then p7 gate + 1 h | ~11:50 |

- profile 從 300 step 加到 1000 step、ATOM 從 3 秒加到 20 秒，讓每邊都有 15 個以上的 pass，比較不會被單一個 pass 的雜訊誤導。
- 沒有用 `BenchFixedLength/GLM.sh` / `ATOM_GLM.sh`：兩個 script 只支援 GLM（TP8 / MTP），沒有 DSV4.1 的 DP attention、DSpark、MegaMoE；而且 fixed-length 的隨機輸入沒有 agentic 約 140k 的 cached prefix，attention 的成本不同。

## 12-10 12:45 台北：p6 / p7 結果、長 profile 的 prefill 和 decode 比較

**c512 PDI48，1h**

| run | TTT/GPU | P90 Int | gate |
|---|---|---|---|
| p6 wo_a fused quant | 369,357 | 152.8 | 0.914 |
| p7 = p6 + prefill fused attention | 369,762 | 153.0 | 0.907 |
| ATOM | 385,392 | 172.1 | - |

- 兩個都在 1% 雜訊內，保留為新的 best stack（數字略高、gate 都過）。

**Prefill：8 個 rank 全部平均（SGLang 168 個 pass、ATOM 185 個），換算成每個 rank 16k token**

| ms per 16k-token pass | SGLang | ATOM | gap |
|---|---|---|---|
| wall | 290.3 | 239.5 | 50.8 |
| kernel busy | 256.6 | 239.5 | 17.1 |
| GPU idle | 33.7 | 0.0 | 33.7 |
| moe | 113.7 | 110.8 | 2.9 |
| attention | 50.9 | 38.7 | 12.2 |
| copy/memset | 10.6 | 1.0 | 9.6 |
| norm/act | 19.5 | 20.8 | -1.3 |
| other (GEMM, indexer, engram) | 60.3 | 69.0 | -8.7 |

- 結論：SGLang 的 prefill kernel 合計只慢 7%（每 token 15.66 對 14.62 us）。attention 的 12 ms 由 p7 換成 ATOM 同一顆 `fused_norm_rope_attn_rope_cast` 處理掉；MoE 是同一顆 kernel，只慢 3 ms；GEMM、indexer SGLang 反而快 9 ms。
- 最大的差距是 GPU 空等 33.7 ms，佔 pass 差距的 2/3。ATOM 的 prefill wall 等於 busy。
- `prof_c512_best_long` 是 p6 之前的 stack（sglang_eplb）。p7 的長 profile 正在 152 跑（`prof_c512_p7_long`）。

**Prefill 空等的位置（rank 0，21 個 pass）**

| position | ms per pass |
|---|---|
| before the EXTEND forward | 14.9 |
| after the EXTEND forward | 5.8 |
| inside, gaps >= 0.3 ms | 1.5 |
| inside, gaps < 0.3 ms | ~11 |

- py-spy（DP0 / DP3 各 60 秒）：scheduler 主線程 40-48% 的時間在 `MLPSyncBatchInfo.all_gather` 的 gloo gather / broadcast，也就是等最慢的 rank。
- 8 個 rank 的 `gloo:gather` 對齊後：要 prefill 的那一步，每個 rank 在 `get_next_batch_to_run` 裡組 prefill batch 要 13-64 ms CPU，最慢的 rank 決定大家。GPU 上只排了一個 decode step（約 15 ms）的工作，所以空等。
- 組 prefill batch 的 CPU 時間（py-spy，每個 pass 約）：radix `match_prefix` 約 20 ms（`calc_priority` 一次、`init_next_round_input` 又一次）、HiCache write-back 的 `transfer_kv_all_layer_direct_lf_pf` 約 6 ms、prefill delayer 的協商約 5 ms。
- `--hicache-io-backend kernel`（舊的 6-pass profile）空等 10.9% 對 direct 的 9.6%，沒有幫助。
- radix child key 是 256 個 int 的 tuple，每個節點建 key + 查 dict 要 7.85 us；改成 bytes 是 0.85 us。估計每個 pass 省約 6 ms CPU。
- EXTEND 之後：DSpark 的下一個 decode 要等 extend 的結果，CPU 等 GPU 跑完才排，所以又空約 6-11 ms。

**整體時間佔比（rank 0，22.7 秒）**

| phase | share of wall | GPU idle |
|---|---|---|
| decode | 73.5% | 1.2% |
| prefill pass | 26.5% | 11.3% |

**Decode step（8 個 rank，依每個 rank 的 batch 分組）**

| bs per rank | SGLang step ms | ATOM step ms |
|---|---|---|
| 8-15 | 16.78 | 15.76 |
| 16-23 | 16.96 | 16.09 |
| 24-31 | 17.47 | 16.50 |

| bs 16-23, ms per step | SGLang | ATOM |
|---|---|---|
| moe | 7.96 | 8.38 |
| attention | 2.04 | 1.62 |
| copy/memset | 0.77 | 0.18 |
| norm/act | 1.34 | 1.07 |
| gemm | 2.55 | 2.29 |
| other | 2.19 | 2.41 |

- decode 每步慢 0.87 ms（5.4%），兩邊都沒有空等，差距全在 kernel。MoE SGLang 反而快 0.42 ms。
- copy/memset 是 30 多顆零碎的 torch kernel（fill、index、copy），合計 0.77 ms。
- 這份 profile 沒有 p6：`_mxfp8_quant_rows` 257 us 和 non-fq 的 wo_a 464 us（ATOM fq 約 275 us）在 p6 已拿掉，p7 profile 會確認。

## 12-10 13:10 台北：p7 長 profile；prefill attention 反而變慢、空等來自 HiCache write-back

**p7 的 prefill attention（`prof_c512_p7_long`，換算成每個 rank 16k token）**

| ms per 16k-token pass | pre-p7 SGLang | p7 SGLang | ATOM |
|---|---|---|---|
| attention total | 50.9 | 60.6 | 38.7 |
| fused_norm_rope_attn_rope_cast | - | 54.96 | 36.26 |

| layer | p7 SGLang us | ATOM us |
|---|---|---|
| 0 (SWA only) | 1181 | 669 |
| 1 (SWA only) | 1321 | 740 |
| 2-19, each | ~2900 | ~1880-1950 |

- p7 讓 prefill attention 從 50.9 變成 60.6 ms：同一顆 kernel（template 參數相同、兩個 container 的 aiter source md5 相同、grid 都是 (T,1,1) x 256，T=16k 時兩邊的 auto `num_splits` 都是 1），在 SGLang 每層慢 1.5 倍，連只有 SWA 的前兩層也慢 1.75 倍。
- 兩邊每個 token 讀的行數公式相同（SWA min(p+1,128)；CSA 加 min((p+1)/4, 512)；HCA 加 (p+1)/128）。
- 差別在 KV 的排法：SGLang 是 `v41_new` interleaved，每行 528 bytes（512 data + 16 scale），kernel 拿到 stride 528 的 view；ATOM 每個 source 是一整塊 [all data | all scales]，data stride 512、scale stride 16（`planes.split_source`）。ATOM 的 extend source 是這次 forward 剛算的 chunk KV，SGLang 是 paged SWA cache。
- 當時懷疑 528 bytes 的 row stride（不是 128 的倍數）讓 load 不對齊。下一節的 microbench 否定了這個推測：真正的原因是 compiler。

**Prefill 前的空等 = HiCache write-back 的 CPU launch**

| max write-back copies on any rank | idle before EXTEND, ms |
|---|---|
| < 300 | 8.0 |
| >= 300 | 22.7 |

- `direct` IO 每個 (layer, page) 一次 `hipMemcpyAsync`（132 KB，host pool 是 pinned，所以在 side stream 上顯示成 DtoD），每次約 11 us CPU。最慢的 rank 一次最多 3,400 次。
- 位置：`prepare_for_extend` → `evict_from_tree_cache` → `backup_node_for_write_back` → `start_writing` → `transfer_kv_all_layer_direct_lf_pf`，EXTEND 之後還有一批。最慢的 rank 拖住 gloo 的 MLP sync，8 個 rank 一起空等。
- 空等約等於 7 ms + 11 us x 最多那個 rank 的 write-back 次數。
- CPU tier 命中率只有 0.0001（c1024 也只有 0.0006），所以 HiCache 在這個 workload 幾乎沒有收益，只有成本。

| kernels per prefill pass | SGLang | ATOM |
|---|---|---|
| all | 2,327 | 1,132 |
| copy/memset | 1,002 | 146 |
| small gaps total, ms | 10.2 | 0.23 |

**這次改的東西**

- `sglang_p8` = p7 + radix child key 改成 bytes（`RadixKey.child_key_at`：一次 hash，比對用 memcmp；256 個 int 的 tuple 每次查都要重算 hash）。`tools/check_radix_bytes_key.py`：array 和 list 產生相同的 key，每個節點 3.23 → 0.61 us。
- `agentx_dsv41_dep8_exp5.sh` 加了 `NO_HICACHE=1`（不開 host tier，evict 時直接釋放，不先 copy 到 host）。
- 改 exp5.sh 時換掉了 NFS 上的 inode，正在跑的 152 p8 gate 讀到 "Stale file handle"，server 起來後沒跑 GSM8K 就結束；13:02 重跑。之後改 script 只用不換 inode 的方式。

**下午的 lane（台北時間）**

| node | run | start | end |
|---|---|---|---|
| 150 | c384 PDI80 p7, 1h | 12:25 | 13:30 |
| 150 | gate p7 NO_HICACHE, then c512 iokernel 1h | 13:30 | 15:00 |
| 152 | gate p8, then c512 p8 1h | 13:02 | 14:30 |
| 153 | c256 PDI96 p7, 1h | 12:25 | 13:30 |
| 153 | bench_attn_layout, then c512 p7 NO_HICACHE 1h | 13:30 | 14:45 |

## 12-10 14:00 台北：prefill attention 慢 1.45 倍的原因是 compiler，不是輸入；aiter_p3

**同一顆 kernel、同樣的輸入（`tools/bench_attn_rows.py`，T=16384，H64，us）**

| case | SGLang container, aiter_p2 | ATOM container, ATOM aiter | SGLang container, aiter_p3 |
|---|---|---|---|
| no rows | 548 | 336 | 333 |
| SWA 128 | 1047 | 629 | 627 |
| topk 256 + SWA 128 | 1928 | 1346 | 1356 |
| topk 512 + SWA 128 | 2744 | 1886 | 1906 |

- 三欄都在 150 的同一張 GPU 上跑。SGLang container 的數字和 153 上一樣，所以不是 node 的差別。
- ATOM trace 每層約 1,880-1,950 us、SWA-only 層約 670 us，和 ATOM 欄的 topk 512 + SWA 128 / SWA 128 對得上；SGLang trace 的 2,900 / 1,180 us 也和 aiter_p2 欄對得上。所以兩邊每個 token 讀的行數相同（ATOM 的 `_indptr_scan` 也是 min((p+1)/2, 512) + min(p+1, 128)），差別全在 kernel 本身。
- 兩個 aiter 的 775 個 csrc 檔和 `optCompilerConfig.json` md5 全部相同。差別只在 compiler：ATOM container 是 ROCm 7.2.4 / clang 22，SGLang container 是 ROCm 10 (TheRock, HIP 7.15) / AMD clang 23。clang 23 編出來的這顆 kernel 慢 1.45 倍。
- `aiter_p3` = aiter_p2，只把 `module_fused_norm_rope_attn_rope_cast.so` 換成 ATOM container 編好的（這個 module 不 link torch，只依賴 HIP runtime）。`tools/check_attn_so.py`：prefill 和 verify 形狀的輸出 bitwise 相同。
- verify（T=120）兩個 build 都是 32 us，所以 decode 不受影響。預估每個 prefill pass 省約 18 ms（290 ms 的 6%），也就是整體約 1.7%，加上 P90 的 prefill stall 縮短。

**排除掉的假設**

| case, us | stride 528 | stride 576 | stride 640 | split planes |
|---|---|---|---|---|
| aiter_p2, topk 512 + SWA 128 | 2676 | 2659 | 2659 | 2656 |
| aiter_p3, topk 512 + SWA 128 | 1879 | 1877 | 1809 | 1763 |
| aiter_p3, SWA 128 | 721 | 652 | 631 | 638 |

- KV 的排法（SGLang interleaved 528 bytes 一行，ATOM 是分開的 data / scale plane）在 aiter_p2 上沒有差別。換成快的 build 之後，split planes 再快 6%（SWA-only 層 13%），量不大，先不做。
- `q_is_rotated`、SWA 放 prefix 還是 extend、pad 成 -1 還是 clamp 到 row 0，差別都在 5% 以內。
- decode 的 attention 差距不是這顆 kernel：SGLang 的 fused attention decode（1,034 us）和 `mega_mhc`（717 us）都比 ATOM（1,219 / 921 us）快。SGLang 多的是 `_dense_to_csr_kernel`（每步 174 us，ATOM 直接建 CSR）和零碎的 topk / k-norm kernel。
- aiter_p2 載入的 14 個 JIT module 裡，12 個在 ATOM container 有不 link torch 的 build（`aiter_p4` 全部換掉）。因為 ATOM 的 `mega_mhc` 在 decode 反而比較慢，p4 沒有排 1h，要先逐個 microbench。

**p7 在其他 concurrency（1h）**

| run | TTT/GPU | P90 Int | kicks |
|---|---|---|---|
| c384 PDI80 p7 | 289,014 | 190.6 | 0 |
| c384 previous best | 285,169 | 184.2 | - |
| c384 ATOM | 303,239 | 201.6 | - |
| c256 PDI96 p7 | 210,450 | 216.6 | 0 |
| c256 previous best | 209,313 | 209.5 | - |
| c256 ATOM | 222,237 | 238.7 | - |

- 兩個都是新的 best。c384 和 ATOM 差 4.7% / 5.5%，c256 差 5.3% / 9.3%。
- p8 gate（radix bytes key）0.906，過了。

**目前的 lane（台北時間）**

| node | run | start | end |
|---|---|---|---|
| 150 | gate p7 NO_HICACHE, then c512 p7 + aiter_p3 1h | 13:40 | 15:10 |
| 152 | c512 p8 1h | 13:25 | 14:35 |
| 153 | c512 p7 NO_HICACHE 1h | 13:36 | 14:45 |

## 12-10 14:45 台北：hang 的嫌疑是 ROCm 10 CLR 新的 dispatch 提交路徑；clang 23 慢在主迴圈的 waitcnt

**兩種 hang**

| type | host side | GPU queues | kick |
|---|---|---|---|
| A (most) | every rank in a host sync, `BusyWaitSignal::WaitRelaxed` | Read == Write on all queues, no dispatch | resumes in 5-10 s |
| B (NO_HICACHE c512, 14:21) | all 8 in `Event.synchronize` (process_batch_result_prefill) | DP0: no dispatch, QID 2 has 1,879 and QID 5 has 30 packets pending; DP1-7 inside `megamoe_large_stage1` | 4 kicks, never resumed |

- B 是 DP0 的 queue 卡住（有 packet、沒在跑），其他 7 張卡在 MegaMoE 裡等 DP0 的資料，所以整個 EP 死鎖。
- 今天的兩次 kick（150 p3、152 p8，各一次）都是 A。

**嫌疑：ROCm 10 CLR 新增、預設開啟的提交路徑（ROCm 7.2.4 的 CLR 沒有這些 flag，ATOM 沒 hang 過）**

| flag (ROCm 10 CLR) | default | meaning |
|---|---|---|
| DEBUG_CLR_DOORBELL_SKIP | 16 | up to 16 consecutive dispatches may skip the doorbell flush |
| DEBUG_CLR_AQL_DEV_QUEUE | 1 | AQL ring buffer in device memory |
| DEBUG_CLR_USE_MOVDIR64B | 1 | MOVDIR64B full-packet writes |

- 預設值來自 ROCm/rocm-systems `clr/rocclr/utils/flags.hpp`；兩個 container 的 flag 名單比對在 `analysis_1210/{sgl,atom}_hip_flags.txt`。
- 為什麼 kick 有用：rocgdb attach 會開 debug trap，KFD 要重新 map 這個 process 的 queue，CP 會重讀 write pointer。如果 doorbell 被跳過（CP 不知道有新 packet），重新 map 後就會繼續跑；所以 A 的 dump 看到的是已經跑完的 queue。
- 還沒證實。A/B：153 跑 `exp_c512_pdi48_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_nohicache_clrsafe`（三個 flag 設 0），152 之後跑同一組 stack 但用預設值，比 hang / kick 次數和效能。scheduler 裡用 rocgdb `getenv` 確認三個 flag 都是 "0"。
- `hang_watch4.sh` + `tools/hang_pkt.py`：每次 attach 都把每個 queue read index 前後的 AQL packet 解出來（type、barrier/fence、kernel symbol、dependent 和 completion signal 的值）。下次 B 發生就能看到 DP0 卡在哪個 packet、等哪個 signal。`launch_lane.sh` 已改用它。
- `stop_lane.sh` 原本只停 `hang_watch.sh`，停不到 `hang_watch3.sh`；153 的 c384 lane 留下一個舊 watcher，已用 PID 停掉，script 也修好了。

**clang 23 慢在哪（`analysis_1210/isa_attn/`）**

| prefill kernel `fwd<64,1,1,64,1,P,0>` | clang 23 | clang 22 |
|---|---|---|
| VGPR / AGPR | 348 / 92 | 439 / 183 |
| waves per SIMD | 1 | 1 |
| VGPR spill | 0 | 0 |
| mfma / ds_read / global_load (static) | 960 / 1264 / 308 | 960 / 1264 / 308 |
| s_waitcnt in main loop, P=0 | 290 | 260 |
| s_waitcnt in main loop, P=1 | 454 | 388 |

- 指令內容一樣（mfma、LDS、global load、v_exp 數量全同，所以不是 device library），occupancy 也一樣。差在 clang 23 的排程：主迴圈多 12-17% 的 `s_waitcnt`，load 和 mfma 重疊得少，等 memory 等比較久。要再確認需要 PMC counter（SQ_WAIT_INST_ANY 等），GPU 空出來再跑。
- 同一個 module 111 個 kernel 裡 83 個的 register / spill 不同；verify（T=120）實測一樣快，所以不是每顆都慢。
- 12-11 17:20 更正：這一段分析的 `fwd<64,1,1,64,1,P,0>`（`attention_64rows_h64.cu`）不是 bench 跑的那顆 kernel，所以「waitcnt 多 12-17%」不是 regression 的原因。真正慢的是 `attention_32rows.cu` 的 `fused_norm_rope_attn_rope_cast_fp8_qk_decode_64`：clang 23 多用約 33 個 register（含 AGPR），occupancy 從 2 掉到 1（見 12-11 11:30 和 14:00）。
- prefill 其他大 kernel 每 token 都不比 ATOM 慢（MegaMoE 6.57 vs 7.48 us、mega_mhc 0.91 vs 1.01 us、flydsl GEMM 持平）；MegaMoE 和 flydsl 是 FlyDSL 自己的編譯流程，不經過 hipcc。

**目前的 lane（台北時間）**

| node | run | start | end |
|---|---|---|---|
| 150 | c512 p7 + aiter_p3 1h | 13:50 | 15:10 |
| 152 | c512 p8 1h, then c512 p8 + aiter_p3 + NO_HICACHE 1h (CLR default) | 13:25 | 16:10 |
| 153 | c512 p8 + aiter_p3 + NO_HICACHE + CLR flags 0, 1h | 14:31 | 15:50 |

## 12-10 15:15 台北：prefill 每顆 kernel 和 ATOM 比（p7 長 profile，8 個 rank，換算成每 rank 16k token）

完整清單：`analysis_1210/prefill_kern_cmp_p7.txt`（`tools/prefill_kern_cmp.py analysis_1210/p7 0.1`，SGLang 160 個 pass、ATOM 185 個）。

| group, ms per 16k-token pass | SGLang p7 | ATOM | diff |
|---|---|---|---|
| sparse attention (fused_norm_rope_attn_rope_cast) | 56.60 | 37.85 | +18.74 |
| MoE (megamoe + routing) | 114.63 | 111.76 | +2.87 |
| mHC (mega_mhc, post, boundary, stream state) | 18.07 | 24.30 | -6.23 |
| dense GEMM + quant + act | 51.10 | 51.52 | -0.42 |
| indexer (logits, top-k, CSR) | 11.98 | 10.56 | +1.42 |
| Engram (lookup, gate) | 5.48 | 6.84 | -1.36 |
| KV write / q norm-rope-quant | 1.36 | 1.21 | +0.15 |
| metadata | 1.38 | 0.00 | +1.38 |
| copy / memset / torch elementwise | 5.71 | 0.89 | +4.82 |
| other | 1.28 | 0.82 | +0.46 |
| total | 267.6 | 245.7 | +21.9 |

- 扣掉 attention，SGLang 只多 3.2 ms（1.5%）。aiter_p3 把 attention 換成 clang 22 的 build 後（55.0 → 36.3 ms），兩邊 prefill kernel 合計只差約 3 ms。
- ATOM 的 `_stream_state_kernel`（4.42 ms，mHC 初始 state）在 SGLang 是 torch 的 expand + copy（算在 copy 那組，Memcpy DtoD 3.60 ms），mHC + copy 合起來 SGLang 23.8、ATOM 25.2。
- MoE 是同一顆 kernel，差的 2.9 ms 包含 kernel 內等最慢 rank 的時間（EP 不平衡），不全是 kernel 本身。

## 12-10 15:35 台北：aiter_p3 1h 結果；關掉 doorbell skip 仍然 hang；hang 的新證據

**c512 PDI48 1h**

| run | TTT/GPU | P90 Int | kicks |
|---|---|---|---|
| p7 + aiter_p3 (clang 22 attention) | 370,507 | 156.2 | 1 |
| p7 | 369,762 | 153.0 | 0 |
| p8 (radix bytes key) | 367,400 | 153.1 | 1 |
| ATOM | 385,392 | 172.1 | - |

- aiter_p3：TTT +0.2%、P90 +2.1%。TTT 比 kernel 估算的 +1.7% 少。保留為 best。
- p8 和 p7 打平。

**NO_HICACHE（前 20 分鐘，window_metrics）**

| run | 10 min | 20 min |
|---|---|---|
| p7 | 273,151 / 150.6 | 332,388 / 154.3 |
| p7 NO_HICACHE | 261,187 / 152.1 | 322,157 / 156.6 |

- 吞吐 -3.1%、P90 +1.5%：沒有 host tier，evict 掉的 prefix 只能重算。不是淨收益。

**hang：前一節的 CLR 推測不成立，修正**

- `clrsafe`（doorbell skip 0、MOVDIR64B 0）14:57 kick 一次恢復，14:58 hard hang。
- 修正：image 的 CLR 是 `ROCclr 6b0e43f3`，那個 commit 的 `flags.hpp`（`analysis_1210/clr_flags_image.hpp`）裡 `DEBUG_CLR_AQL_DEV_QUEUE` 預設是 0，不是前一節寫的 1（那是更新的 develop）。
- 和 ROCm 7.2.4 不同、會影響 queue 的預設（`analysis_1210/clr_flags_diff_724_vs_image.txt`）：

| flag | ROCm 7.2.4 | image | status |
|---|---|---|---|
| DEBUG_CLR_DOORBELL_SKIP | - | 16 | set 0, still hangs |
| DEBUG_CLR_USE_MOVDIR64B | - | 1 | set 0, still hangs |
| DEBUG_HIP_DYNAMIC_QUEUES | false | 1 | testing |
| ROC_CPU_WAIT_FOR_SIGNAL | true | false | testing |

- 兩邊實際都是 `Direct Dispatch: 1`（AMD_LOG_LEVEL=3 的 init log）。

**新證據（hang_watch4 的 packet dump，kick 2-4）**

- 8 個 rank 的主 compute queue（QID 2）都停在同一個 read index，三次 kick 之間不動；write 比 read 多約 1,455；沒有 dispatch 在跑。
- read index 上的 packet header 是 INVALID，後面有些已經是寫好的 kernel（`bmm_a8w8_mxscale`、`megamoe_small_stage1`、`mega_mhc`），有些 rank 連續 3 個都是 INVALID。
- kick 1（恢復的那次）時所有 queue 都是空的。
- 解讀：CP 停在一個沒寫好或沒退休的 packet 上。如果 CP 取走 packet 時會把 header 改成 INVALID，那它是一個在等 signal 的 barrier，對上 `ROC_CPU_WAIT_FOR_SIGNAL=false`（跨 queue 的依賴改用 GPU barrier）。
- `tools/hang_pkt.py` 現在會把 head 的 INVALID packet 當 barrier 解出 dependent signal 和值，並印 raw bytes；`hang_watch5.sh` 最後的 dump 再加所有 native thread 的 backtrace。`launch_lane.sh` 已改用 hang_watch5。

**確認 clang 22**

- 已確認的：同 source、同 flag、輸出 bitwise 相同，只換 .so 就差 1.45 倍；指令內容相同、差在排程（主迴圈 waitcnt 多 12-17%），屬於 backend codegen 的行為。
- 試過在 SGLang container 用 clang 22 + ROCm 10 的 HIP header 重編，header 不相容（`max`、`__expf` 找不到），編不起來。
- 下一步：同一份 LLVM IR 分別給 clang 22 / 23 的 backend 編，才能完全排除 header。

**lane（台北時間）**

| node | run | start | end |
|---|---|---|---|
| 150 | prof_c512_p7_aiterp3_long (p7 + aiter_p3, 1000-step profile) | 15:22 | ~16:05 |
| 152 | c512 p8 + aiter_p3 + NO_HICACHE 1h (CLR default, control) | 14:47 | ~16:10 |
| 153 | same + DYNAMIC_QUEUES 0 + CPU_WAIT_FOR_SIGNAL 1 + doorbell skip 0 + MOVDIR64B 0, 1h | 15:25 | ~16:45 |

## 12-10 16:00 台北：實驗規則（使用者指定）

- 單項優化一律跑 AgentX 20 分鐘（`DURATION=1200`，`launch_c512_exp.sh` 的預設），和 baseline 的前 20 分鐘比（`tools/window_metrics.py`）。有變好的收集起來，最後一起跑一次 60 分鐘。
- 20 分鐘的可信度（同一個工具算）：

| run | 20 min | 60 min |
|---|---|---|
| p7 | 332,388 / 154.3 | 371,660 / 153.0 |
| p7 + aiter_p3 | 328,674 / 156.2 | 372,329 / 156.2 |
| p8 | 330,193 / 153.5 | 369,256 / 153.1 |

- P90 的排序 20 和 60 分鐘一致；TTT 的差距在 1% 內時排序會變，所以 20 分鐘只用來判斷 P90 和超過 1% 的 TTT 變化。
- hang 測試不受這條限制（看的是同樣時間內會不會 hang），但也要說明。

## 12-10 16:35 台北：152 的新 best 用了哪些優化；為甚麼 c512 不需要 HiCache

**152 = `exp_c512_pdi48_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_nohicache`（1h，0 kick）**

| step (cumulative, 1h c512) | switch | TTT/GPU | P90 Int |
|---|---|---|---|
| Before (old stack) | - | 322,450 | 95.5 |
| new stack + sched1024 | `sglang_56082`, `aiter_86f6e`, `MEGA_MOE_DECODE_MTPR=1024`, mem 0.80 | 354,725 | 120.2 |
| + PDI 48 | `--prefill-decode-interval 48` | 355,554 | 139.9 |
| + K1 HIP mega mHC, K2 decode fused attention + wo_a | `SGLANG_HIP_DSV41_MEGA_MHC_HIP=1`, `SGLANG_HIP_DSV41_FUSED_ATTN_WO_A=1` | 357,725 | 142.2 |
| + shader copy | `GPU_FORCE_BLIT_COPY_SIZE=1048576` | 361,350 | 144.8 |
| + static EPLB in router gate | `SGLANG_HIP_ROUTER_GATE_STATIC_EPLB=1`, `--init-expert-location eplb/c512_map_all.pt` | 368,966 | 151.4 |
| + p2moe, draft fp8 wo_a, greedy draft, markov fold | `aiter_p2`, `DRAFT_WO_A_FP8`, `DSPARK_USE_GREEDY_DRAFT`, `MARKOV_FOLD` | 364,458-368,767 | 150.2-152.4 |
| + p6 wo_a fused quant | `SGLANG_HIP_DSV41_WO_A_FUSED_QUANT=1` | 369,357 | 152.8 |
| + p7 prefill fused attention | `SGLANG_HIP_DSV41_FUSED_ATTN_WO_A_PREFILL=1` | 369,762 | 153.0 |
| + aiter_p3 (clang 22 attention .so) | `AITER=aiter_p3` | 370,507 | 156.2 |
| + p8 radix bytes key | `SRC=sglang_p8/python` | 367,400 | 153.1 |
| + NO_HICACHE (152) | `NO_HICACHE=1` | **374,619** | **162.4** |
| ATOM | - | 385,392 | 172.1 |

- 各項的意思：
  - K1：mHC 換成 aiter 的 HIP `mega_mhc`（一顆 kernel 做完 mHC pre）。
  - K2：decode / verify 的 attention 換成 aiter `fused_norm_rope_attn_rope_cast`，順便做 wo_a 前段；p7 把同一顆 kernel 也用在 prefill。
  - shader copy：1 MB 以下的 copy 用 shader 在 stream 自己的 queue 上做，不經跨 queue 的 barrier（減少 hang，也少了 stall）。
  - EPLB gate：router gate kernel 直接輸出 physical expert id，靜態 EPLB 不用另外一步轉換。
  - p2moe：MegaMoE bucket 256 的 shared expert 改用 bucket 512 的分配（microbench T=224 快 3.3%）。
  - draft fp8 wo_a、greedy draft、markov fold：DSpark draft 端的小改動，1h 量不出收益，但沒變差所以留著。
  - p6：wo_a 的 GEMM 和後面的 quant 合成一顆。p8：radix tree 的 child key 改成 bytes，match_prefix 每個節點 3.23 → 0.61 us。
- 同設定重跑有約 1% 雜訊；p2moe 到 p8 這幾行彼此的差距都在雜訊內。真正大的跳躍是 new stack、PDI 48、EPLB gate，以及最後的 NO_HICACHE。

**為甚麼 c512 不需要 HiCache？KV 不是裝不下嗎？**

結論：在 DSV4.1 上，c512 這個 workload 的 KV 裝得下。「KV 裝不下」是 DeepSeek-V3 / GLM 這類模型的經驗，DSV4.1 每個 token 的 KV 小一個數量級。

| per DP rank (from server.log / benchmark.log) | value |
|---|---|
| KV bytes per token (all layers) | 1,527 B |
| device full KV pool | 84,525,568 tokens (129 GB) |
| device SWA pool | 2,483,200 tokens |
| unique tokens seen in 1h, 8 ranks total | 385,258,389 |
| unique tokens per rank (even split) | ~48.2M (57% of full pool) |
| peak running-request usage, full / SWA | 12% / 2% |
| HiCache host pool | 0.8 x device (67.6M tokens, 146 GB) |
| peak host pool usage (p8 1h) | 8.2% |
| prefix cache hit, HiCache / NO_HICACHE / theoretical | 96.6% / 96.4% / 97.1% |

- 為甚麼每個 token 只要 1.5 KB：main KV 是 FP4；壓縮層只存壓縮後的 KV（CSA 每 4 個 token 一筆，HCA 每 128 個 token 一筆）；SWA 只留最後 128 個 token（加上 `--swa-prefix-tails 6144` 的 tail），放在另外一個小 pool。對比：如果每個 token 要 35 KB（DeepSeek-V3 MLA FP8：576 B x 61 層），同樣 129 GB 只裝得下約 3.7M tokens，那時 HiCache 就是必要的。
- 一小時裡每個 rank 看到的不重複 token 約 48M，device pool 有 84.5M，所以整個 working set 幾乎都留在 GPU 上。host tier 最多只用到 8.2%，CPU tier 命中率 0.0001（c1024 也只有 0.0006）。
- HiCache 也幫不了剩下的 0.7%（97.1% − 96.4%）：host pool 設成 device 的 0.8 倍，比 device 還小，只能放 device 趕出來的東西，而這些很少再被用到。開 HiCache 只多了 0.2 個百分點。
- 成本卻每個 pass 都要付：evict 時要先把 KV copy 到 host（`direct` IO，每個 (layer, page) 一次 `hipMemcpyAsync`，約 11 us CPU，最慢的 rank 一次最多 3,400 次），最慢的 rank 拖住其他 7 個 rank，prefill 前空等 8-23 ms。NO_HICACHE 直接釋放，沒有這段。
- 還沒確認的：full pool 只用到約一半，為甚麼還會 evict？evict 是看所有 sub-pool 的需求一起算的（`capacity.py` 的 `KVDemand.same_tokens`），我推測是 SWA pool（2.48M tokens，每個 cached prefix 留 6,144 的 tail，大約只放得下 400 個）先滿，才觸發 evict。還沒有用 log 證實。

**注意事項**

- NO_HICACHE 的淨效果還沒定案：152 這次（p8 + aiter_p3）TTT +2.0%、P90 +6.1%（對 p8），但 p8 那次有 1 次 kick，aiter_p3 自己也貢獻 P90 約 +2%。之前 p7 的 20 分鐘 A/B 是 TTT −3.1%、P90 +1.5%。
- 所以現在跑一組乾淨的 20 分鐘 A/B（同一個 stack，只差 HiCache）：152 開 HiCache、153 NO_HICACHE 重跑，16:27 開始，約 17:00 出結果。
- 會改變結論的情況：跑更久（working set 超過 84.5M tokens / rank）、conc 更高，或 router 讓某個 rank 的 working set 特別大。到時 device pool 不夠，HiCache 才會有收益。

**ROCm 7.2.4 runtime 實驗（不需要 root）：SGLang 這個 image 跑不起來**

- 只換 ROCr：TheRock 的 `rocm_sdk` 會用絕對路徑載入自己的 HIP 7.15，它要的 `hsa_amd_vmem_export_fabric_handle` 在 7.2.4 ROCr 沒有，import torch 就失敗。
- HIP + ROCr 一起換（`rt724_site/sitecustomize.py` 讓 `rocm_sdk` 跳過 HIP，`LD_PRELOAD` 7.2.4 ROCr）：torch import 過了，第一次 launch kernel（`torch.randn`）就在 7.2.4 的 `libamdhip64` 裡 segfault。TheRock 編的 torch 的 code object 打包格式 7.2.4 runtime 不認得。
- 結論：這個 image 的 torch 只能配 ROCm 10 runtime。要做同樣的對照，得把我們的 stack 移到 ROCm 7.2.4 的 SGLang image（153 上有 `rocm/sgl-dev:v0.5.23-rocm724-mi35x-20261117`），aiter JIT、FlyDSL、mori 都要重新確認或重編。

**Prefill kernel 對照更新：換成 aiter_p3 之後 prefill 和 ATOM 打平**

`analysis_1210/prefill_kern_cmp_p3.txt`（p7 + aiter_p3 的 1000-step profile，8 rank 平均，每個 16,384-token pass）。

| per 16k prefill pass, ms | SGLang p7 | SGLang p7 + aiter_p3 | ATOM |
|---|---|---|---|
| wall | 303.3 | 277.6 | 277.4 |
| kernel busy | 264.7 | 245.8 | 239.5 |
| sum of kernels | 267.6 | 249.9 | 245.7 |
| sparse attention | 56.60 | 38.52 | 37.85 |
| MoE (megamoe + routing) | 114.63 | 113.81 | 111.76 |
| mHC | 18.07 | 18.02 | 24.30 |
| dense GEMM + quant + act | 51.10 | 51.26 | 51.52 |
| indexer | 11.98 | 12.32 | 10.56 |
| Engram | 5.48 | 5.31 | 6.84 |
| KV write / q norm-rope-quant | 1.36 | 1.35 | 1.21 |
| metadata | 1.38 | 1.54 | 0.00 |
| copy / memset / torch elementwise | 5.71 | 6.62 | 0.89 |
| other | 1.28 | 1.22 | 0.82 |

- attention 從慢 18.7 ms 變成只慢 0.7 ms，確認 prefill 的差距就是 clang 23 那顆 attention。
- 現在一個 prefill pass 的 wall time 兩邊一樣（277.6 vs 277.4 ms）。SGLang 的 kernel 總和還多 4.2 ms（copy / memset +5.7、MoE +2.1、indexer +1.8、metadata +1.5，mHC −6.3 扣回來），但 pass 裡的空等比 ATOM 少。
- 這個 profile 還開著 HiCache。NO_HICACHE 去掉 write-back 之後，prefill 前的空等應該還會再少。
- 所以和 ATOM 剩下的差距（TTT −2.8%、P90 −5.6%）主要不在 prefill kernel，要往 decode cycle（之前量到慢約 0.8 ms / step 的小 kernel）和 prefill / decode 的排程去找。

**lane（台北時間）**

| node | run | start | end |
|---|---|---|---|
| 150 | prefill pass breakdown of the p7 + aiter_p3 profile (CPU only, done) | 16:33 | 16:34 |
| 152 | c512 p8 + aiter_p3, HiCache on, 20 min | 16:27 | ~17:00 |
| 153 | c512 p8 + aiter_p3 + NO_HICACHE, 20 min (repeat) | 16:27 | ~17:00 |

## 12-10 17:20 台北：HiCache A/B、不靠 ATOM container 編 clang 22 attention、hang 的更正

**HiCache A/B（同一個 stack p8 + aiter_p3，只差 HiCache，前 20 分鐘，window_metrics）**

| run | 10 min | 20 min | kicks |
|---|---|---|---|
| HiCache on (152, `..._aiterp3_hicache_20m`) | 277,865 / 152.8 | 335,947 / 157.6 | 0 |
| NO_HICACHE (152, 1h best, first 20 min) | 279,344 / 158.2 | 331,232 / 161.5 | 0 |
| NO_HICACHE repeat (153, `..._nohicache_20m`) | HANG at 16:52 | - | 3 |

- NO_HICACHE：吞吐 −1.4%、P90 +2.5%。和 p7 的 A/B（−3.1% / +1.5%）同方向：省掉 write-back 的空等讓 P90 變好，但被 evict 的 prefix 要重算，吞吐變差。
- 所以 152 那次 1h 的 +2.0% 吞吐有一部分是運氣（對照組 p8 有 1 次 kick）。NO_HICACHE 是用吞吐換 P90，不是淨收益。要不要開看目標是 P90 還是吞吐。
- 修正前一節「c512 不需要 HiCache」的說法：容量上不需要，但開著吞吐比較高。

**不靠 ATOM container 編 clang 22 版的 attention**

- `toolchains/rocm724/`：從 `rocm/atom-dev` 複製的 ROCm 7.2.4 `lib/llvm`（clang 22）、`include`、`amdgcn` bitcode、`share/hip`、`bin/.hipVersion`。少了 `.hipVersion` / `share/hip` 時 clang 會把 HIP 當成舊版，`__clang_cuda_complex_builtins.h` 出現 `max` 找不到的錯誤（之前以為是 header 不相容，其實是這個）。
- `tools/build_attn_clang22.sh <aiter source> <out>`：在 SGLang container 裡直接用這套工具鏈編 `module_fused_norm_rope_attn_rope_cast.so`，要先 unset container 的 `CPATH`（指向 ROCm 10 的 include）。產出只依賴 `libamdhip64.so.7`。

| build, T=16384 H64, us | no rows | SWA 128 | topk 256 + SWA 128 | topk 512 + SWA 128 |
|---|---|---|---|---|
| clang 23 (aiter_p2) | 580 | 1,070 | 1,931 | 2,737 |
| clang 22, ATOM-built .so (aiter_p3) | 333 | 627 | 1,356 | 1,916 |
| clang 22, NFS toolchain in SGLang container | 364 | 698 | 1,361 | 1,938 |

- NFS 工具鏈編的版本 3 個 case 中 2 個和 aiter_p3 bitwise 相同，T120 topk512 最大誤差 0.00098（相對 7e-8）。
- clang 23 scheduler 選項（每組重編 7 個 .cu，因為 kernel template 在 header 裡，linker 會保留第一個 weak host stub，只重編一個 .cu 換不到）：`max-ilp` 2,755 → 2,560 us，其他還在跑（`attn_c23/summary2.txt`）。

**hang：更正「hard hang 時沒有 dispatch 在跑」**

- 重看三次 hard hang 的 dump（clrsafe、clr724、這次的 nohicache_20m），每個 rank 都有一個 MegaMoE kernel 在執行中（`megamoe_small_stage1` 或 `megamoe_large_stage1`），而且 waves 都還在，全部停在同兩個 PC。之前的「沒有 dispatch」是看錯了。
- clrsafe 那次只有 7 個 rank 有 MegaMoE 在跑，GPU 1 沒有。
- MegaMoE 是 8 個 rank 互相等對方資料（跨 rank flag）的 kernel，所以 hard hang 是：所有 rank 都在 MegaMoE 裡 spin，等一個永遠沒看到的 flag。queue head 那些 INVALID packet 只是已經被 CP 取走、排在 MegaMoE 前面的 barrier，不是原因。
- 兩種可能，下一次 hang 就能分辨：
  - flag 已經寫了但等的那一方看不到（cache / coherence 問題）。這也能解釋為甚麼 rocgdb attach 會讓 soft hang 恢復：debugger suspend / resume waves 時會讓 cache 失效，下一次讀就看到了。
  - flag 真的沒被寫：某個 rank 跑的是不同的 MegaMoE instance，或者跑錯順序。
- `tools/hang_wave.py`（rocgdb script）：挑每個 rank 不同 PC 的 wave，印 PC 附近的指令、load 用到的寄存器、poll 的地址和那個地址現在的值。用 `tools/spin_test.hip`（一個永遠 spin 的 kernel）驗證過。`hang_watch6.sh` = hang_watch5 + 每次 attach 都跑 hang_wave.py，`launch_lane.sh` 已改用它。

**lane（台北時間）**

| node | run | start | end |
|---|---|---|---|
| 150 | clang 23 scheduler options for the attention module (GPU 0) | 17:04 | ~17:30 |
| 152 | c512 p8 + aiter_p3 + HiCache 1h with hang_watch6 (60 min number for the HiCache side, second hang capture) | 17:22 | ~18:35 |
| 153 | hang capture: c512 p8 + aiter_p3 + NO_HICACHE 1h with hang_watch6 (hang test, not a perf run) | 17:08 | ~18:20 |

## 12-10 17:35 台北：clang 23 scheduler 選項結果；MegaMoE 單獨壓力測試

**clang 23 scheduler 選項（`attn_c23/summary2.txt`，T=16384 H64 topk 512 + SWA 128，us）**

| option | us | bitwise vs aiter_p3 |
|---|---|---|
| none (clang 23) | 2,755 | 3/3 |
| `--amdgpu-sched-strategy=max-ilp` | 2,560 | 3/3 |
| `--amdgpu-sched-strategy=iterative-ilp` | 2,646 | 2/3 |
| `-enable-post-misched=1` | 2,682 | 3/3 |
| max-memory-clause / metric-bias 0 / no unclustered / trackers / relaxed occupancy | 2,736-2,768 | 3/3 |
| `--amdgpu-sched-strategy=iterative-minreg` | 3,132 | 3/3 |
| clang 22 (NFS toolchain) | 1,938 | 2/3 |

- 最好的 max-ilp 只快 7%，離 clang 22 還差 32%。clang 23 用選項救不回來，要用 clang 22 編這顆 module，或請 compiler team 修 regression。

**hang 是不是 MegaMoE 的問題：還不能確定**

- 支持的證據：三次 hard hang 有 wave dump 的兩次，8 個 rank 都在 MegaMoE 裡（nohicache_20m 是 `megamoe_small_stage1`，clr724 是 `megamoe_large_stage1`）。nohicache_20m 的 DP1-7 每個 rank 的 wave 只停在 8 個 PC（spin），DP0 的 wave 分散在 239 個 PC（不一樣）。clrsafe 那次只有 7 個 rank 有 MegaMoE dispatch。
- 還不能怪 MegaMoE 的理由：ATOM 也用 MegaMoE 卻沒 hang（但 ATOM 是 ROCm 7.2.4、自己的 aiter）；也可能是 SGLang 的呼叫方式（兩個 instance：decode 容量 1024 的 small route 和 prefill 容量 16384 的 large route，加上每層的 layer slot），或 ROCm 10 runtime 的記憶體一致性。
- `tools/stress_megamoe.py`：不經過 SGLang，照 `mega_moe_flydsl.py` 的用法建兩個 instance，decode step 是 40 層的 CUDA graph replay（每個 rank 真實 row 數隨機），prefill pass 是 40 層 eager large call（各層 select_layer_state，max_tokens 相同、每個 rank 的 row 數隨機），`--side-stream` 讓另一條 stream 同時跑 GEMM 和 copy。卡住 30 秒就印 HANG，`tools/stress_hang_dump.sh` 自動用 rocgdb dump。
- 2 分鐘 smoke：311,800 次 call（784 次 prefill pass），沒有 hang。17:29 開始在 150 跑 60 分鐘（約 940 萬次 call，比 server hang 前 20 分鐘的次數多）。
- 如果單獨跑會 hang，這就是給 MegaMoE 開發者的最小 repro；如果不會，就逐一加回 SGLang 的元素（層與層之間的 attention kernel、DSpark draft、HiCache copy、CPU 端同步）找出觸發條件。

**lane（台北時間）**

| node | run | end |
|---|---|---|
| 150 | MegaMoE stress 60 min (`results_dep8/stress_megamoe/side60`) | ~18:30 |
| 152 | c512 p8 + aiter_p3 + HiCache 1h, hang_watch6 | ~18:35 |
| 153 | c512 p8 + aiter_p3 + NO_HICACHE 1h, hang_watch6 | ~18:20 |

## 12-10 18:00 台北：抓到 hang 時 MegaMoE waves 在等什麼

`results_dep8/exp_c512_pdi48_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_nohicache_hangwave`（153，17:41 hard hang，3 次 kick 沒恢復，hang_watch6 的 `hang_wave.py` 輸出在 `hang_gpu_dispatch.txt`）。8 個 rank 都在同一個 `megamoe_small_stage1_..._v41sh1m64n128x256` dispatch 裡。

| rank | spin PC (kernel offset) | loop | value in memory |
|---|---|---|---|
| DP0 | +107864 | `global_load_dword v4, s[18:19] sc0 sc1` until `v4 == s34` | 4 consecutive words all 0x001fbe24 |
| DP1-7 | +171168 | `global_load_dwordx2` until `(v >> 1) == s[34:35]` | slot 0x...180900 = 0x200_003f7c48 (epoch 0x1fbe24), next slot = epoch 0x1fbe25 |

- 解讀：DP1-7 已經走到 kernel 後段（+171168），在等某個 rank 的 epoch 變成這次的值；它們看到的 slot 中有的已經是 0x1fbe25（這次），有的還是 0x1fbe24（上一次）。DP0 還停在前段（+107864），等的那幾個 word 都是 0x1fbe24。所以是 DP0 在等其他 rank、其他 rank 在等 DP0，互相等。
- 0x1fbe24 = 2,080,292，大約是這個 instance 被呼叫的次數，所以是一個每次 call 加一的 epoch。
- 還分不出的：DP0 期望的 `s34` 沒印出來，所以不知道 DP0 等的 flag 是「其他 rank 根本沒寫」還是「寫了 DP0 看不到」。`hang_wave.py` 已補上：印比較用的 sgpr、全部 sgpr、64 bytes 的 slot 內容。下一次 hang 就能確定。
- MegaMoE 單獨壓力測試（150，`results_dep8/stress_megamoe/side60`）：27 分鐘、510 萬次 call、沒有 hang，已經比 server hang 前的 208 萬次多。如果 60 分鐘都沒 hang，就表示要 SGLang 環境裡的其他東西才會觸發。之後接著跑 prefill 30% 的版本（`side60_pre30`）。

**lane（台北時間）**

| node | run | end |
|---|---|---|
| 150 | MegaMoE stress `side60`, then `side60_pre30` (60 min each) | ~19:35 |
| 152 | c512 p8 + aiter_p3 + HiCache 1h, then c384 p8 + aiter_p3 + HiCache 1h | ~18:35, ~19:50 |
| 153 | c256 p8 + aiter_p3 + HiCache 1h (started 17:56) | ~19:10 |

## 12-10 18:35 台北：MegaMoE 壓力測試 60 分鐘結果、c512 HiCache 1h

| run | MegaMoE calls | steps (prefill) | hang |
|---|---|---|---|
| stress `side60` (decode graph + 10% prefill + side stream) | 11,773,120 | 294,328 (29,516) | no |

| run (c512 1h) | TTT | P90 |
|---|---|---|
| ATOM | 385,392 | 172.1 |
| p8 + aiter_p3 + HiCache | 375,212 | 157.3 |
| p8 + aiter_p3 + NO_HICACHE | 374,619 | 162.4 |
| p7 + aiter_p3 | 370,507 | 156.2 |

- 單獨跑 MegaMoE 1 小時 1,177 萬次 call 沒 hang，約是 server hang 前次數的 5.7 倍，所以「MegaMoE 單獨就會 hang」不成立，還不能直接報給 MegaMoE 開發者。現在跑 `side60_pre30`（prefill 30%），之後要逐項加回 SGLang 的元素。
- c512 HiCache 1h 沒 hang。和 NO_HICACHE 比 TTT 一樣，P90 低 5.1，所以 c512 目前最好的是 NO_HICACHE（P90 高 3%）。距離 ATOM：TTT −2.6%，P90 −5.6% ~ −8.6%。
- 152 接著跑 c384（約 19:50 結束）。

## 12-10 19:15 台北：c384 hang（18:58）抓到的狀態、每次 hang 都是 DP0、c256 結果

**c384 p8 + aiter_p3 + HiCache（152）18:58 hard hang**，約跑 20 分鐘，3 次 kick 都沒恢復。`tools/hang_ranks.py` 整理每個 rank 正在跑的 kernel：

| rank | active dispatch | spin / PC |
|---|---|---|
| DP0 | flydsl_mxfp8_4wave_v5_k1280 (dense GEMM, 256 WGs) | waves at +8820..+8876 (ds_read / mfma), same PCs at kick 1, 2, 3 and final |
| DP1-4, DP6 | megamoe_large_stage1 | +6892: poll count_done, memory 0x589, expects 0x58a |
| DP5, DP7 | megamoe_large_stage1 | +41088: poll, memory 0x1620, expects s33 = 0x1628 |

- DP1-7 都在等 DP0 寫這次 prefill MoE 的 epoch（DP1 看到上一次的 0x589，要 0x58a）。DP0 根本還沒進到這次 MoE：它卡在 MoE 前面的 dense GEMM。
- DP0 的 GEMM waves 1 分多鐘內 PC 完全不變，而且停在 `ds_read` / `v_mfma` 這種本身不會等的指令，不是在 spin。GPU0 上另一條 queue（QID 5）頭上的 kernel（`get_and_clear_swa_pages_kernel`）也一直沒被派發。所以是 GPU0 上整個不前進，不是 kernel 在等 flag。
- dmesg 沒有 GPU 錯誤（沒有 page fault、RAS、reset）。KFD sysfs 顯示每張 GPU 只有自己的 scheduler、各 6 條 queue，GPU0 沒有多出來的 process 或 queue。
- MegaMoE 的 flag 是寫到對方、在自己 memory 上 poll，所以不是 7 個 rank 一起 poll GPU0。

**以前的 hang 也都是 DP0**（`tools/hang_ranks.py`，有 dispatch 資料的幾次）：

| run | DP0 | DP1-7 |
|---|---|---|
| p7prefillattn_nohicache (06:20) | no dispatch | megamoe_large_stage1 |
| p8_aiterp3_nohicache_clrsafe (06:58) | no dispatch, queue head = barrier, bmm pending | megamoe_small_stage1 |
| p8_aiterp3_nohicache_hangwave (17:41) | megamoe_small_stage1, earlier phase (+107864) | megamoe_small_stage1, later phase (+171168) |
| c384 p8_aiterp3_hicache (18:58) | dense GEMM, waves frozen | megamoe_large_stage1 |

- 修正 17:35 那節「是不是 MegaMoE」的結論：卡住的永遠是 DP0，而且 DP0 常常根本不在 MegaMoE 裡。MegaMoE 只是讓其他 7 個 rank 原地等，所以看起來像 MegaMoE hang。MegaMoE 單獨壓力測試 1 小時 1,177 萬次 call 也沒 hang。現在還不能報給 MegaMoE 開發者。
- 以前 kick（rocgdb attach，會把 queue 暫停再恢復）能救回 soft hang，也符合「GPU0 的 queue 停住，重新 map 後又動起來」。
- 還分不出是 SGLang 的 DP0 角色（DP0 多做的 CPU 工作、metrics 等）還是物理 GPU0（Crusoe VM 上 PCI 0000:00:01.0）。下一步是把 GPU 順序轉一格（`GPUS_ORDER=1,2,3,4,5,6,7,0`，DP0 跑在 GPU1、DP7 跑在 GPU0），看卡住的會跟著 DP0 還是跟著 GPU0。

**c256 1h（153）**

| run (c256 1h) | TTT | P90 |
|---|---|---|
| ATOM | 222,237 | 238.7 |
| p8 + aiter_p3 + HiCache | 213,742 | 221.2 |
| p7 | 211,586 | 216.6 |

- 用 clang 22 的 attention 加 p8 後，c256 TTT +1.0%，P90 +2.1%。距離 ATOM：TTT −3.8%，P90 −7.3%。

**lane（台北時間）**

| node | run | end |
|---|---|---|
| 152 | c512 p8 + aiter_p3 + NO_HICACHE 1h, GPU order rotated (`gpurot1`) | ~20:25 |
| 153 | c384 p8 + aiter_p3 + HiCache 1h rerun (`hicache_r2`) | ~20:30 |
| 150 | MegaMoE stress `side60_pre30`, then c384 HiCache 1h GPU rotated (`hicache_gpurot1`) | ~19:35, ~20:50 |

- 152 第一次啟動 `gpurot1` 時，我用 rocgdb 檢查 DP0 的 queue 在哪張 GPU，rocgdb 超時被殺，DP0 被留在暫停狀態。已經清掉重跑（舊目錄改名 `_aborted`）。之後不在 lane 執行中 attach rocgdb 做檢查。

## 12-10 20:35 台北：GPU 輪換第一次結果、壓力測試 prefill 30%

| run (c512 1h) | TTT | P90 | hang |
|---|---|---|---|
| ATOM | 385,392 | 172.1 | - |
| p8 + aiter_p3 + NO_HICACHE, GPU rotated (`gpurot1`) | 376,382 | 162.4 | no |
| p8 + aiter_p3 + NO_HICACHE, GPU 0..7 (best so far) | 374,619 | 162.4 | no |
| p8 + aiter_p3 + HiCache, GPU 0..7 | 375,212 | 157.3 | no |

| run | MegaMoE calls | steps (prefill) | hang |
|---|---|---|---|
| stress `side60_pre30` (30% prefill + side stream, 60 min) | 5,839,960 | 145,999 (43,845) | no |

- GPU 輪換（DP0 在 GPU1、DP7 在 GPU0）1 小時沒 hang，TTT 和原順序同一個 stack 一樣（+0.5%）。一次不夠下結論：原順序的 NO_HICACHE 1h 也有一次沒 hang。152 再跑一次（`gpurot1_r2`，~21:45）。
- MegaMoE 單獨壓力測試兩輪共 1,761 萬次 call 都沒 hang。

**lane（台北時間）**

| node | run | end |
|---|---|---|
| 152 | c512 NO_HICACHE 1h GPU rotated, run 2 (`gpurot1_r2`) | ~21:45 |
| 153 | c384 HiCache 1h rerun, GPU 0..7 (`hicache_r2`) | ~20:40 |
| 150 | c384 HiCache 1h GPU rotated (`hicache_gpurot1`) | ~20:50 |

## 12-10 20:40 台北：c384 1h（GPU 0..7，重跑）

| run (c384 1h) | TTT | P90 | hang |
|---|---|---|---|
| ATOM | 303,239 | 201.6 | - |
| p8 + aiter_p3 + HiCache (`hicache_r2`) | 292,528 | 194.0 | no |
| p7 | 290,633 | 190.6 | no |

- 比 p7 TTT +0.7%、P90 +1.8%。距離 ATOM：TTT −3.5%，P90 −3.8%。
- 153 接著跑原 GPU 順序的 c512 NO_HICACHE 1h（`nohicache_order0_r2`，~21:55），作為 hang 頻率基準，和 152 的 GPU 輪換版比。

## 12-10 20:55 台北：c384 GPU 輪換、hang 樣本累計

| run (c384 1h) | TTT | P90 | hang |
|---|---|---|---|
| p8 + aiter_p3 + HiCache, GPU rotated (`hicache_gpurot1`, 150) | 293,132 | 194.6 | no |
| p8 + aiter_p3 + HiCache, GPU 0..7 (`hicache_r2`, 153) | 292,528 | 194.0 | no |
| p8 + aiter_p3 + HiCache, GPU 0..7 (152, 18:58) | - | - | yes, ~20 min |

- c384 兩次完整 run 結果一致（相差 0.2%）。
- 目前 p8 + aiter_p3 的 1h 樣本：GPU 0..7 共 5 次 hang 3 次（nohicache_20m、hangwave、c384 152；hicache_1h 和 c384 r2 沒 hang），GPU 輪換 2 次 0 次。樣本還太少。
- 150 加跑轉 4 格的順序（`gpurot4`，`GPUS_ORDER=4,5,6,7,0,1,2,3`，DP0 在 GPU4、DP4 在 GPU0），~22:05。

**lane（台北時間）**

| node | run | end |
|---|---|---|
| 152 | c512 NO_HICACHE GPU rotated by 1, run 2 (`gpurot1_r2`) | ~21:55 |
| 153 | c512 NO_HICACHE GPU 0..7 (`order0_r2`) | ~22:00 |
| 150 | c512 NO_HICACHE GPU rotated by 4 (`gpurot4`) | ~22:05 |

## 12-10 21:35 台北：153 又 hang（21:21），hang 跟 node 有關，修正 GPU 輪換的推論

**153 `nohicache_order0_r2`（GPU 0..7）21:21 hard hang**，約 25 分鐘。

| rank | active dispatch | queue |
|---|---|---|
| DP0 | none | main queue 1,273 packets pending, nothing dispatched |
| DP1-7 | megamoe_small_stage1 (+22544..+23560) | - |

- 又是 DP0：GPU 上沒有任何 kernel 在跑，主 queue 卻還有 1,273 個 packet 沒執行，CPU 端卡在 `process_batch_result_decode` 的 `Event.synchronize`。和 c384 那次一樣，是 GPU0 的 queue 整個不前進。

**hang 和 node 的關係（12-10 所有 lane）**

| node | runs | hangs | c512 NO_HICACHE hangs | compact_stall (21:26) |
|---|---|---|---|---|
| 153 | 10 | 6 | 6 of 6 | 5,577,194 |
| 152 | 6 | 1 | 0 of 2 | 173,546 |
| 150 | 4 | 0 | - | 1,865,734 |

- 修正 20:55 那節：GPU 輪換的 run 全部排在 152 / 150，原順序 hang 的幾次幾乎都在 153，所以「輪換後沒 hang」可能只是換了 node，不能拿來下結論。
- 正確的實驗：在 153 上跑 GPU 輪換版（`nohicache_gpurot1_n153`，~22:45）。153 原順序 6 次全 hang，如果輪換後 hang 的是 GPU0 上的 DP7，就是 GPU0 / 硬體或 VM；如果還是 DP0，就是 SGLang DP0；如果不 hang，表示和 DP0 + GPU0 的組合有關。
- 可能的機制：KFD 因為 memory eviction（例如 host page 被 compaction 搬動，使 userptr 失效）暫停整個 process 的 queue，恢復失敗就一直停著；rocgdb attach 會重新 map queue，所以 kick 救得回 soft hang。153 的 direct compaction 次數最多，但 150 也不少卻沒 hang，目前只是假設。正在跑的 152 / 150 lane 上，所有 process 的 KFD `evicted_ms` 都是 0。
- 新增 `hang_watch7.sh`（`launch_lane.sh` 已用 r+ 改用它）：lane 開始時、第一次 kick 前、最後 dump 時記錄 KFD 每個 process 每張 GPU 的 `evicted_ms` / `cu_occupancy`、queue 列表和 `/proc/vmstat` 的 page 搬移 / compaction 計數（`kfd_start.txt`、`kick_N/kfd.txt`、`kfd_final.txt`）。152 / 150 現在的 lane 還是 hang_watch6。
- 153 第一次排的 `order0_r3` 在載入時被我按 PID 停掉、改排輪換版（目錄改名 `_aborted`）。

**lane（台北時間）**

| node | run | end |
|---|---|---|
| 153 | c512 NO_HICACHE GPU rotated by 1 (`gpurot1_n153`, hang_watch7) | ~22:45 |
| 152 | c512 NO_HICACHE GPU rotated by 1, run 2 (`gpurot1_r2`) | ~21:55 |
| 150 | c512 NO_HICACHE GPU rotated by 4 (`gpurot4`) | ~22:05 |

## 12-10 22:00 台北：152 GPU 輪換第二次

| run (c512 1h) | TTT | P90 | hang |
|---|---|---|---|
| NO_HICACHE GPU rotated by 1, 152 (`gpurot1_r2`) | 374,311 | 161.9 | no |
| NO_HICACHE GPU rotated by 1, 152 (`gpurot1`) | 376,382 | 162.4 | no |

- 152 接著跑原 GPU 順序（`order0_n152`，hang_watch7，~23:10），量 152 自己的 hang 率。

## 12-10 22:15 台北：150 GPU 輪換 4 格

| run (c512 1h) | TTT | P90 | hang |
|---|---|---|---|
| NO_HICACHE GPU rotated by 4, 150 (`gpurot4`) | 371,125 | 161.4 | no |

- 150 接著跑原 GPU 順序（`order0_n150`，hang_watch7，~23:25）。

## 12-10 22:45 台北：153 GPU 輪換版也 hang（22:24），卡住的 rank 換成 DP5

**153 `nohicache_gpurot1_n153`（`GPUS_ORDER=1,2,3,4,5,6,7,0`，DP0 在 GPU1、DP7 在 GPU0）**：22:04 soft hang（kick 救回），22:23 再停，kick 4 救回一個 batch，最後 22:24 hard hang。rocgdb 確認 DP0 的 queue 在 agent 2（GPU1）、DP7 在 agent 1（GPU0），輪換有生效。

| rank (GPU) | active dispatch | spin PC |
|---|---|---|
| DP0 (GPU1), DP6 (GPU7) | megamoe_small_stage1 | +8052 (early phase) |
| DP1-4 (GPU2-5), DP7 (GPU0) | megamoe_small_stage1 | +103820 (later phase) |
| DP5 (GPU6) | megamoe_small_stage1 + vectorized add (residual) | no waves on the GPU |

- 卡住的不是 DP0、也不是 GPU0，而是 DP5（GPU6）。所以「永遠是 DP0」或「永遠是 GPU0」都不成立；原順序下剛好每次都是 DP0。
- DP5 的 MegaMoE 後面那個 add 帶 barrier bit，CP 已經派發它，表示 DP5 很可能已經跑完這次 MegaMoE；但 DP0、DP6 還在 MegaMoE 前段等 flag。17:41 那次也是「有 rank 已經往後走、有 rank 還在前段等」。如果屬實，就是有 rank 在 flag 沒送到對方的情況下完成了 MegaMoE，是 MegaMoE 跨 rank 協議的 race，問題又回到 MegaMoE。還需要一份 kick 之前的乾淨 dump 才能確定。
- KFD：hang 開始 21 秒時（kick 2 的快照、rocgdb attach 之前）所有 process 的 `evicted_ms` 都是 0。約 30 秒後、kick 2 的 rocgdb attach 期間，8 個 process 在 8 張 GPU 上同時被 evict 且不再恢復（final 時 202 秒）。dmesg 沒有任何 amdgpu 訊息。所以 eviction 不是 hang 的起因，比較像 kick 造成的副作用；kick 之後的 dump 都可能被 kick 改變過。
- scratch：這次卡住的 `megamoe_small_stage1_..._2048_256_dn8_b16ra` 和 c384 那次 DP0 的 `flydsl_mxfp8_4wave_v5_k1280` 都不用 scratch（`private_segment_fixed_size` 0，`tools/co_scratch.py`）。只有 prefill 的 `megamoe_large_stage1` 有 176-392 bytes spill。scratch 等待不是這次的原因。

**12-10 c512 NO_HICACHE（p8 + aiter_p3）1h hang 統計**

| node | GPU 0..7 | GPU rotated |
|---|---|---|
| 153 | 5 of 5 | 1 of 1 |
| 152 | 0 of 1 | 0 of 2 |
| 150 | - | 0 of 1 |

- 153 原順序那欄不含 p7 的 `p7prefillattn_nohicache`（也 hang），算進去是 6 of 6。
- 153 是最穩定的復現平台。下一個 run：153 原順序、`MAX_KICKS=0`（`order0_nokick_n153`，hang_watch7），第一次停住就 dump、不先 kick，拿乾淨的狀態（含 KFD 計數）。

**lane（台北時間）**

| node | run | end |
|---|---|---|
| 153 | c512 NO_HICACHE GPU 0..7, MAX_KICKS=0 (`order0_nokick_n153`) | ~23:55 or at the first stall |
| 152 | c512 NO_HICACHE GPU 0..7 (`order0_n152`) | ~23:10 |
| 150 | c512 NO_HICACHE GPU 0..7 (`order0_n150`) | ~23:25 |

## 12-10 23:25 台北：152 原順序 1h、spur job 換新

| run (c512 1h) | TTT | P90 | hang |
|---|---|---|---|
| NO_HICACHE GPU 0..7, 152 (`order0_n152`) | 375,370 | 161.5 | no |

- 152 的 c512 NO_HICACHE（p8 + aiter_p3）現在是原順序 0 of 2、輪換 0 of 2，153 是 5 of 5 / 1 of 1。
- spur job 399795 / 399796 / 399797 在 22:48 滿 24 小時（TIMEOUT），新的 job：152 = 399798，150 = 399862，153 = 399863。container 和正在跑的 lane 沒受影響。
- 152 接著跑 `order0_nokick_n152`（MAX_KICKS=0）。

## 12-10 23:50 台北：目前 best 對 ATOM（c256 / c384 / c512）

| conc | SGLang TTT | ATOM TTT | TTT gap | SGLang P90 Int | ATOM P90 Int | P90 Int gap |
|---|---|---|---|---|---|---|
| c256 | 212,982 | 222,237 | -4.2% | 221.3 | 238.7 | -7.3% |
| c384 | 291,083 | 303,239 | -4.0% | 194.0 | 201.6 | -3.8% |
| c512 | 374,619 | 385,392 | -2.8% | 162.4 | 172.1 | -5.7% |

| conc | framework | P50 TTFT (s) | P90 TTFT (s) | P50 TPOT (ms) | P90 TPOT (ms) |
|---|---|---|---|---|---|
| c256 | SGLang | 1.20 | 1.95 | 4.17 | 4.52 |
| c256 | ATOM | 0.71 | 1.89 | 3.62 | 4.19 |
| c384 | SGLang | 1.21 | 2.09 | 4.83 | 5.16 |
| c384 | ATOM | 0.90 | 2.79 | 4.43 | 4.96 |
| c512 | SGLang | 0.95 | 1.65 | 5.81 | 6.16 |
| c512 | ATOM | 1.23 | 4.50 | 5.08 | 5.81 |

- SGLang 的 run（全部 1h、GPU 0..7、p8 + aiter_p3 clang 22 attention + K1K2 + EPLB gate + shader copies）：
  - c256：`exp_c256_pdi96_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_hicache`（PDI 96，HiCache）
  - c384：`exp_c384_pdi80_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_hicache_r2`（PDI 80，HiCache）
  - c512：`exp_c512_pdi48_k12_eplbgate_shadercopy_p2moe_p8_aiterp3_nohicache`（PDI 48，NO_HICACHE）。同一個 stack 另外 4 次 1h 是 373,527-374,674 / 161.4-162.4，結果穩定。
- ATOM 是 InferenceX 12-07 的點（`dsv41flash-agentic-fp4-mi355x-atom-dep8-ix1207`，在 `/home/jacchang/dsv41flash-agentx-fp4-dep8-4lines-1209.csv`）。
- 這一節的 TTT / P90 Int 用 result json（和 InferenceX 同算法），所以和前面幾節 `window_metrics.py` 的 60 分鐘數字差 0.4% 以內。
- TPOT = 1000 / interactivity，和 InferenceX 的定義一樣（SGLang json 裡的 `tpot` p50 / p90 和這個算法一致）。
- TPOT 的差距（P50 慢 9-15%、P90 慢 4-8%）就是 P90 Int 的差距，剩下的主要是 decode。
- P50 TTFT 輸 ATOM 是 PDI 等待造成的（c256 PDI 96、c384 PDI 80，換來較高的 P90 Int）；P90 TTFT 在 c384 / c512 反而比 ATOM 好。

## 12-10 23:55 台北：更正 150 也 hang 過、scratch reclaim 重測

| run (c512 1h) | TTT | P90 | hang |
|---|---|---|---|
| NO_HICACHE GPU 0..7, 150 (`order0_n150`) | 375,732 | 162.2 | 1 stall (22:59), resumed by kick |

- 更正：`order0_n150` 不是沒 hang，22:59 停了 25 s，被 kick 1 救回來（`KICKS`、`kick_1/`）。所以 150 是原順序 1 of 1、輪換 0 of 1；不是只有 153 會 hang，只是 153 頻率最高。
- 這次的樣子和之前不同：
  - kick 前的 KFD dump：evicted_ms 全 0，各 GPU cu_occupancy 41-64（GPU 上還有 wave）。
  - py-spy（不碰 GPU）：8 個 rank 都在 `BusyWaitSignal`，7 個在 `_build_late_layer_tail_metadata`、DP4 在 `_extend_k_slots`（prefill 的 host sync）。
  - 隨後 rocgdb attach 時 8 個 rank 都是 "No dispatches are currently active"，所有 queue read == write。也就是在 rocgdb 之前就恢復了（可能是自己恢復，或讀 KFD sysfs 有影響，目前分不出來）。
- 之前的 `order0_nokick_noscratchreclaim_n153` 無效：`agentx_dsv41_dep8_exp5.sh` 第 64 行把 `HSA_NO_SCRATCH_RECLAIM` 寫死成 0。23:48 停掉（`_aborted`）。
- 新腳本 `agentx_dsv41_dep8_exp6.sh`（只改第 64 行成 `${HSA_NO_SCRATCH_RECLAIM:-0}`）和 `run_dep8_exp6.sh`（支援 GPUS_ORDER）。
- 現在跑的（全部 c512 NO_HICACHE GPU 0..7、MAX_KICKS=0、1h；hang 測試所以不是 20 分鐘）：

| node | run | scratch reclaim |
|---|---|---|
| 153 | `order0_nokick_noscratchreclaim_exp6_n153` | off (HSA_NO_SCRATCH_RECLAIM=1) |
| 150 | `order0_nokick_noscratchreclaim_exp6_n150` | off (HSA_NO_SCRATCH_RECLAIM=1) |
| 152 | `order0_nokick_n152` | on (=0, baseline) |

## 12-11 00:15 台北：12-10 做了哪些優化（摘要）

- p6 wo_a fused quant：wo_a GEMM 直接輸出 mxfp8，拿掉 `_mxfp8_quant_rows`。
- p7 prefill fused attention：prefill 也走 `fused_norm_rope_attn_rope_cast`（和 ATOM 一樣）。
- aiter_p3：找出 prefill attention 慢 1.45 倍是 clang 23 造成，換成 clang 22 編的 .so；prefill pass 和 ATOM 打平（277.6 vs 277.4 ms）。
- p8 radix bytes key：`match_prefix` 每個節點 3.23 → 0.61 us。
- c512 改成 NO_HICACHE：省掉 HiCache write-back 的 prefill 前空等。
- 結果：c512 從 368,966 / 151.4 → 374,619 / 162.4（TTT / P90 Int）；c384 291,083 / 194.0、c256 212,982 / 221.3 也用新 stack 重跑。
- hang：建了 `hang_watch7`、`hang_ranks.py`、GPU 輪換與 scratch reclaim 實驗；root cause 還在查。

## 12-11 08:00 台北：昨晚的進度（00:00 到 08:00）

- 00:00 三台的 hold job 照腳本規則在午夜結束；00:08 重新借了 150 / 152 / 153（406156 / 406157 / 406158，24h，到 12-12 00:08）。12-11 07:00 的兩個預約（387155 / 387156）已取消，12-11 加進 `skip-dates.txt`。job 結束沒有影響 container 裡的 lane。
- 00:35 左右我的 session 中斷，三台從 lane 結束（00:30 / 00:34 / 01:05）到 09:00 都閒置。

**scratch reclaim 實驗（c512 NO_HICACHE GPU 0..7、MAX_KICKS=0、1h；hang 測試）**

| node | HSA_NO_SCRATCH_RECLAIM | result |
|---|---|---|
| 150 | 1 | hang 00:28 |
| 152 | 0 (baseline) | hang 00:32 |
| 153 | 1 | no hang (1h done) |

- 關掉 scratch reclaim 150 照樣 hang，scratch 的假說不成立。152 這是第一次 hang（之前 0 of 4），所以 hang 不只在 153。
- 兩次 hang 的樣子相同（`hang_gpu_dispatch.txt`、`hang_pyspy.txt`）：
  - DP0：`megamoe_small_stage1`（m64n128）的 dispatch 還是 active，但 0 個 wave；後面帶 barrier bit 的 `mhc_post` 跟著卡住，queue 還有 173 個 packet。
  - 另外 7 個 rank：6 個 queue 全部 read == write，最後幾個 packet 的 completion signal 都是 0。也就是同一個 MegaMoE call 它們都已經做完。
  - 8 個 host 全部在 `torch.tensor(tail_lens_cpu, device=device)`（`deepseek_v4_backend_hip_radix.py:2328`，同步的 H2D copy）的 `BusyWaitSignal`。7 個 rank 的 GPU 已經沒有工作，host 卻還在等 signal。
- 這和 MegaMoE 自己的協議死鎖不同：如果是協議死鎖，DP0 上應該有 wave 在 spin。現在 DP0 的 wave 都結束了，但 CP 沒有收掉這個 dispatch；其他 rank 的 H2D copy 也沒有完成。比較像是 completion / signal 這一層卡住。這一型（dispatch active、0 wave）累計 4 次：22:24、23:41、00:28、00:32。
- 150 在 22:59 那次 soft hang 也類似：rocgdb attach 之前就恢復了。

**P50 TTFT 為什麼輸（`tools/ttft_breakdown.py`，reqlog；`/tmp/cycle.py`，first-token 時間分群）**

| c256, s | P50 | P90 |
|---|---|---|
| TTFT | 1.19 | 1.93 |
| wait (received -> forward entry) | 0.91 | 1.55 |
| queue_time (part of wait) | 0.78 | 1.33 |
| prefill (forward entry -> prefill finished) | 0.24 | 0.28 |

| prefill cycle, s | SGLang | ATOM |
|---|---|---|
| c256 (PDI 96) | 1.48 | - |
| c384 (PDI 80) | 1.43 | - |
| c512 (PDI 48) | 1.02 | 0.87 |

- 中位數附近的 request，78% 的 TTFT 在等 prefill 輪到它，prefill 本身只有 0.24 s，不是 prefill kernel，也不是 idle。
- 等待來自固定的 PDI 節奏：c256 每 1.48 s 一次 prefill（96 個約 12.6 ms 的 decode step + 一個 pass），平均要等半個週期（約 0.74 s），正好等於 queue_time 的中位數 0.78 s。
- ATOM 用 `--prefill-admit-policy adaptive`（`atom/model_engine/prefill_delayer.py`）：用量到的 decode step、pass 成本和等待的 request 數做 rent-or-buy 決定何時 prefill，最少 40 個 decision 一次。c512 它的週期 0.87 s 比我們 1.02 s 短，但 P50 TTFT 反而比我們差（1.27 vs 0.95 s）。
- c256 / c384 沒有 ATOM 的逐 request 資料，ATOM 在那兩點的週期還沒量到。
- PDI 32 時 SGLang 的 P50 TTFT 和 ATOM 一樣（12-09 的結果），所以這是 PDI 換 P90 Int 的取捨。

**P90 Int / TTT 最大的瓶頸是 decode step（`tools/tpot_breakdown.py`，aiperf 的 inter-chunk gap）**

| c512, ms | SGLang | ATOM |
|---|---|---|
| decode step (median chunk gap) | 16.13 | 14.64 |
| tokens per chunk | 3.59 | 3.53 |
| P85-P95 step part a token | 4.80 | 4.62 |
| P85-P95 stall part a token | 1.36 | 1.26 |
| P85-P95 median chunk gap | 16.44 | 15.55 |

| decode step bs 16-23 (`tools/dec_step_dump.py`) | SGLang | ATOM |
|---|---|---|
| span p50, ms | 17.09 | 16.10 |
| kernels a step | 891 | 664 |
| kernels shorter than 6 us | 433 | 229 |
| their busy, us | 1,967 | 1,024 |

- ATOM 的數字來自本地的 `atom_dep8_c512`（TPOT p50 5.11，和 InferenceX 的 5.08 一致）。
- 決定 P90 的那群 request（P85-P95），差距 2/3 在 decode step、1/3 在 stall；P50（也就是 TTT）幾乎全是 decode step（16.13 vs 14.64 ms）。accept length 兩邊一樣，不是 draft 的問題。
- 一個 decode step SGLang 多 204 個短 kernel、多 943 us，差不多就是整個 decode step 的差距（0.99 ms）。這是下一個要做的。

## 12-11 09:40 台北：clang 23 從哪來、哪些 kernel 經過它、別的 kernel 是不是比較快

**來源**（`analysis_1211/docker/rocm.Dockerfile`，sglang main）

- `GPU_ARCH=gfx950-rocm1000` 的 image 從 `ubuntu:24.04` 開始（`rocm1000-base` stage），用 pip 從 `https://stable.repo.amd.com/rocm/whl-next/` 裝 `rocm-sdk-core / libraries / devel / device-gfx950==10.0.0`（TheRock 的 wheel）和 `torch==2.11.0+rocm10.0.0`。
- `ROCM_HOME`、`ROCM_PATH` 指到 `_rocm_sdk_devel`，`/opt/rocm` 也 symlink 過去。compiler 是 `rocm-sdk-devel` 裡的 `llvm/bin/clang`。
- 更正（10:00）：`ubuntu:24.04` 本身沒有 clang（line 210 的 apt 只裝 `build-essential`，也就是 gcc）。clang 23 是 line 252-257 的 `pip install rocm-sdk-core==10.0.0` 帶進來的：`_rocm_sdk_core/lib/llvm/bin/clang-23`、`libLLVM.so.23.0git`，`/opt/venv/bin/hipcc` 也是 `rocm-sdk-core` 的 entry point。`rocm-sdk-devel` 裡有一份一樣的 clang 23（line 291 `rocm-sdk init` 展開），line 316 把 `$ROCM_HOME/llvm/bin` 放到 PATH 前面。clang 的版本由 line 186 `ROCM1000_SDK_VERSION="10.0.0"` 決定，Dockerfile 沒有單獨裝 clang 的那一行。
- image 裡確認：`/opt/venv/bin/hipcc`，HIP 7.15.26333，`AMD clang version 23.0.0git (ROCm/llvm-project 8f497e09)`。ATOM image（`rocm/atom-dev:nightly_202612050750`）是 `AMD clang version 22.0.0git (roc-7.2.4 26084 f58b06dc)`。兩個都是 AMD 的 clang，22 是 ROCm 7.2.4 正式版，23 是 ROCm 10 的開發版。
- `BUILD_AITER_ALL=1`：aiter 的 JIT module 在 build image 時就用 clang 23 預編好。

**哪些 kernel 經過 clang 23**

| code | compiler | example |
|---|---|---|
| aiter HIP C++ modules (JIT, `module_*.so`) | clang 23 (hipcc) | `fused_norm_rope_attn_rope_cast`, `mega_mhc`, `mhc_post`, `add_rmsnorm_quant` |
| sgl-kernel (`common_ops.so`) | clang 23 | `sglang::topk_mode_1`, `fused_k_norm_rope_flashmla` |
| torch (`libtorch_hip.so`) | clang 23 | `at::native` elementwise / copy / fill |
| hipBLASLt, RCCL | clang 23 | `Cijk_*`, all-reduce |
| Triton | Triton's own LLVM | `_router_gate_kernel`, `_dense_to_csr_kernel` |
| FlyDSL (MegaMoE, `flydsl_mxpsh` GEMM) | FlyDSL's own MLIR / LLVM | `megamoe_*`, `flydsl_mxpsh_*` |

- hipcc 是 clang 的 wrapper，所以「經過 clang 23」就是所有 HIP C++ 編的 kernel，包含 image 裡預編好的 library。Triton、FlyDSL 和手寫的 asm kernel 不經過它。

**同一顆 kernel，clang 23（SGLang trace）對 clang 22（ATOM trace）**（`tools/same_kernel_cmp.py`，`analysis_1211/same_kernel_{decode,prefill}.txt`；aiter csrc md5 兩邊相同）

| kernel (decode bs 16-23 unless noted) | clang 23 us | clang 22 us | ratio |
|---|---|---|---|
| fused_norm_rope_attn_rope_cast <64> (decode) | 31.81 | 32.91 | 0.97 |
| fused_norm_rope_attn_rope_cast <32> (decode) | 29.74 | 31.48 | 0.94 |
| mega_mhc_kernel <5120,25> | 11.31 | 11.71 | 0.97 |
| mega_mhc_small_m_kernel | 11.34 | 10.76 | 1.05 |
| mhc_post_kernel | 4.86 | 4.57 | 1.06 |
| add_rmsnorm_quant_kernel | 4.60 | 4.37 | 1.05 |
| mega_mhc_kernel <5120,8> (prefill) | 20.62 | 20.31 | 1.02 |
| prefill attention fwd<64,1,1,64,1,P,0> (bench, T=16384) | 2,744 | 1,906 | 1.44 |
| control: megamoe_small m64n128 (FlyDSL, no clang) | 195.1 | 197.6 | 0.99 |

- 不經過 clang 的 FlyDSL / MegaMoE 當對照，比值在 0.99-1.06，所以這個方法本身約有 ±5% 的雜訊（兩邊的 batch 分布不完全一樣）。
- 除了 prefill attention 慢 1.44 倍，其他 hipcc kernel 都在雜訊內；最大的兩顆（decode attention、mega_mhc）clang 23 反而略快 3-6%。
- 所以整個降到 clang 22 不一定比較好：只換有 regression 的那一顆（aiter_p3 的做法），同時把 1.44 倍的 case 回報給 compiler team（兩個 commit 見上）。

## 12-11 11:30 台北：四個 node 的進度（11:50 改寫：每件事要解決的問題和預期收益）

目標是 c512 AgentX 贏 ATOM。目前 best（p8 + aiter_p3 + EPLB、PDI 48、NO_HICACHE）是 TTT 374,619、P90 Int 162.4，ATOM 是 385,392 / 172.1（−2.8% / −5.7%）。差距主要在 decode step（16.13 vs 14.64 ms），其中 SGLang 每個 step 多 204 個短 kernel、多 943 us。

| node | problem | type | expected gain at c512 / goal | status at 11:50 |
|---|---|---|---|---|
| 150, 153 | server stalls in 6 of 8 1h runs since 12-11 00:00 (4 hard hangs, 2 rescued by kick) | stability bug | a hung run has no result; root cause, then fix or report to the owner | hang_watch8 capture, 11:28-12:28 |
| 151 | is MegaMoE required for the hang? | stability bug | same stack with `--moe-a2a-backend none`, 1h, no kick | started 11:45 |
| 151 | clang 23 builds `attention_32rows.cu` 1.45x slower | compiler regression | 0 for our runs (best already uses the clang 22 .so); TTT +0.2%, P90 Int +2.1% for a clang 23 image (aiter_p3 1h, 12-10) | root cause found, fix tested |
| 152 | decode: q norm and K store are two launches a layer (3.7 + 5.9 us), ATOM fuses them (4.0 us) | perf | about 160 us of the 16.13 ms step: TTT and P90 Int about +1% each (upper bound) | profiling the precondition (q rope moved into attention) |
| 152 | K3: top-k CSR built 38 times a step | perf | expected 0.13 ms a step (+0.8%) | done: TTT −1.3%, P90 Int flat, dropped |

- 160 us 的估法：每層省掉 q norm 那次 launch，K store 也不用再 rope q，約 4 us，乘 40 層。前提是 attention kernel 吸收 q rope 後不能變慢，所以 152 先量這個前提，再決定要不要寫 fused kernel。
- K3 的 −1.3% 在雜訊內（那輪 10:26 被 kick 一次，停約 40 s），但沒有看到預期的 +0.8%，所以不保留。

**hsawait shim 的開銷（153，前 20 分鐘 / 60 分鐘，window_metrics，TTT / P90 Int）**

| run | 20 min | 60 min |
|---|---|---|
| best (p8 + aiter_p3, NO_HICACHE) | 331,232 / 161.5 | 376,287 / 162.4 |
| best + hsawait shim | 332,982 / 162.1 | 378,221 / 163.0 |

- shim 沒有可見的開銷，可以一直開著抓 hang。

### hang：一週了 root cause 還沒找到；是不是 MegaMoE 還沒有證明

每次 hang 的共同點：有一個 rank 的 GPU 停止前進，其他 7 個 rank 在 MegaMoE 裡等它。MegaMoE 是唯一一顆會 spin 等其他 rank 的 kernel，所以不管停住的原因是什麼，最後看起來都是「卡在 MegaMoE」。關鍵是停住的那個 rank 在做什麼，目前看到三種樣子：

| shape | runs | lagging rank | a MegaMoE protocol bug alone explains it |
|---|---|---|---|
| A | 12-10 17:41, 12-11 11:18 | MegaMoE waves still polling, in an earlier phase than the other ranks | yes |
| B | 12-10 22:24, 23:41; 12-11 00:28, 00:32 | MegaMoE dispatch still active with 0 waves (finished but never retired) | no |
| C | 12-10 06:20, 06:58, 18:58, 21:21; 12-11 10:18 | nothing dispatched although packets are queued, or a dense GEMM whose wave PCs never move | no |

- A 型可以是 MegaMoE 跨 rank 協議的 race。B、C 型不行：協議死鎖會留下在 spin 的 wave，不會是「wave 都結束了但 dispatch 沒收掉」或「GEMM 的 wave 停在 `ds_read` / `v_mfma` 幾分鐘不動」。這兩型指向 kernel 以下的層（CP 收 dispatch、memory fabric）。
- 能同時產生三型的一個可能：某個跨 GPU 的寫入沒有完成。dispatch 要等寫入確認才會收掉（B）；對方等不到旗標（A）；卡住的 memory 交易也可能讓整張 GPU 不前進（C）。MegaMoE 是跨 GPU 細粒度寫入的主要來源，所以它仍是觸發條件的頭號嫌疑，但出錯的地方可能在 driver / firmware / fabric。這只是假設，還沒有證據。
- 已排除：CLR / ROCr doorbell（hsawait v2：8 個 rank 的 doorbell 都敲到最後一個 packet，沒有倒退）、KFD queue eviction（hang 期間 `evicted_ms` 不變）、scratch reclaim、HiCache、只有某一台 node（三台都 hang 過）、只有 DP0 或 GPU0（GPU 輪換後換成 DP5）、MegaMoE 單獨跑（壓力測試 1,177 萬次 call，沒有 hang）。
- 為什麼拖了一週：我一直在逐一排除 host 端和 driver 的假設，卻沒有先做最直接的對照，也就是同一個 stack 關掉 MegaMoE。另外 12-10 23:00 之前的 dump 都是 kick（rocgdb attach）之後拍的，狀態已經被改過。

**判定實驗（11:45 開始）**

| test | runs | if 0 hangs | if it hangs |
|---|---|---|---|
| same stack, `--moe-a2a-backend none` (RCCL all-gather + fused MoE), c512 1h, MAX_KICKS=0 | 3 x 1h (151 now; 150 / 153 after 12:28) | MegaMoE is required: report to the MegaMoE (FlyDSL) developers with the A / B / C dumps | not MegaMoE: report to the ROCm driver / firmware team with the B / C dumps |

- 有 MegaMoE 時最近 8 次裡 6 次停住。如果沒有 MegaMoE 的機率一樣高，連續 3 次都不 hang 的機率約 (2/8)^3 ≈ 1.6%，所以 3 次乾淨就足以下結論。
- `none` 比 MegaMoE 慢，這組只看會不會 hang，不看效能。
- 150 / 153 這輪的 hang_watch8 每個 rank 拍兩次（間隔 10 s），用來看落後的 rank 是「很慢但在走」還是「完全停住」，也就是分辨 A 型和 B、C 型。

### clang 23：目標、策略和 root cause

- 目標：讓 clang 23 編出和 clang 22 一樣快的 kernel。我們自己的 run 已經用 clang 22 的 .so（aiter_p3）繞過了，所以這件事影響的是用官方 SGLang image（clang 23，`BUILD_AITER_ALL=1`）的人，價值是上面那一列的 TTT +0.2%、P90 Int +2.1%。
- 策略兩條一起做：(1) 在 aiter source 修，讓 clang 23 不再退化；(2) 收集 reproducer，回報 compiler 的 regression。

| build of `attention_32rows.cu` (bench kernel `fp8_qk_decode_64<.., SplitTail=false>`) | topk 512 + SWA 128 (us) | SWA 128 extend (us) | VGPR | AGPR | waves/SIMD |
|---|---|---|---|---|---|
| clang 22 | 1894.8 | 666.9 | 249 | 0 | 2 |
| clang 23 | 2760.2 | 1071.1 | 256 | 26 | 1 |
| clang 22 frontend + opt, clang 23 codegen | 2709.2 | 1064.9 | 256 | 26 | 1 |
| clang 22 frontend, clang 23 opt + codegen | 2738.4 | 1069.4 | - | - | - |
| clang 23, kernel forced to 2 waves/SIMD | 2017.3 | 819.8 | 256 (26 spilled) | 0 | 2 |

- 更正：早上寫的「prefill attention fwd<64,1,1,64,1,P,0>」不對。bench 真正跑的是 `fused_norm_rope_attn_rope_cast_fp8_qk_decode_64`，在 `attention_32rows.cu`。早上 11 個 flag 變體改的是 `attention_64rows_h64.cu`，作廢。
- root cause 在 clang 23 的 AMDGPU backend（codegen）：同一份 clang 22 優化過的 IR，clang 22 的 codegen 用 249 個 register，clang 23 要 282 個（256 VGPR + 26 AGPR）。
- 這顆 kernel 的宣告是 `__launch_bounds__(HeadTile * 4, SplitTail ? 2 : 1)`。bench 用的 `SplitTail=false` 只要求 1 wave/SIMD，所以 clang 23 選擇多用 AGPR、把 occupancy 從 2 降到 1，慢 1.45 倍。
- hipcc 的 flag 解不了：試了 26 個 backend 選項，register 數都沒變。包括 scheduler strategy（含 iterative-minreg）、關掉 machine scheduler、新的 MFMA rewrite stage、MFMA VGPR form、pending queue、RP tracker、reschedule stage、pre-RA 和 codegen 前段的 IR pass、basic register allocator。連不排程都要 282 個，所以 pressure 在 scheduling 之前就形成了。
- source 修法：把那行改成 `__launch_bounds__(HeadTile * 4, 2)`，clang 23 就從 2760 降到 2017 us。剩下的 6% 是硬壓進 256 個 register 時 spill 了 26 個 VGPR 到 scratch。這個改法不影響 clang 22，它本來就是 249 個、2 waves。
- 是不是 clang 23 的 bug：不是正確性 bug（source 允許 occupancy 1，compiler 沒有違反規則），而是效能 regression：同一份 IR 多用 33 個 register。會用 clang 22 的 opt IR 加兩條 codegen 命令當 reproducer，回報到 ROCm/llvm-project（clang 23 是 `8f497e09`，clang 22 是 roc-7.2.4 `f58b06dc`）。
- 下一步：試能不能從 source 降低這顆 kernel 的 register pressure，把剩下的 6% 也拿回來；寫 aiter 的修正和 compiler issue 草稿（不會自己發出去，先給你看）。


## 12-11 13:00 台北：hang 判定第一次結果、兩個 dump 的比較、decode 合併的前提

| node | job | goal | status at 13:00 |
|---|---|---|---|
| 151 | c512 1h, `--moe-a2a-backend none`, no kick | is MegaMoE required for the hang | run 1 of 3: 1h done, no hang |
| 150 | same as 151 | run 2 of 3 | started 12:36 (after the MegaMoE capture hung 11:45) |
| 153 | same as 151 | run 3 of 3 | started 12:36 (after the MegaMoE capture hung 12:01) |
| 152 | decode: q norm + K store in one launch | TTT and P90 Int about +1.4% (215 us of the 15 ms step) | precondition measured, writing the kernel next |

**hang 判定（`--moe-a2a-backend none`，其他和 best 相同）**

| arm | 1h runs since 12-11 00:00 | stalled |
|---|---|---|
| MegaMoE | 10 | 8 (6 hard hangs, 2 rescued by kick) |
| none | 1 | 0 |

- 還要 150 / 153 兩次都不 hang 才下結論（約 13:45 結束）。`none` 的吞吐約低 11%，這組不看效能。

**11:28 這輪 MegaMoE capture：兩個 dump 間隔約 80 s**

| node | lagging rank at dump 1 | dump 2 | shape |
|---|---|---|---|
| 150 (hang 11:45) | DP0, 16 waves in `megamoe_large_stage1` +45512 to +47044 | same PCs, no queue moved | A |
| 153 (hang 12:01) | DP0, `megamoe_small_stage1` dispatch active with 0 waves; DP1-7 idle | every rank's queue advanced about 500k packets | B |

- 150 的 DP0 是真的停住，不是很慢：80 s 內 16 個 wave 的 PC 完全沒變。而且它們不是停在輪詢旗標的 loop，而是停在一般的 GEMM 指令：`buffer_load_dwordx4`、`s_waitcnt lgkmcnt(0)`、`v_mfma_ld_scale`、`s_barrier`。DP1-7 則在後段（+100684）等 DP0。
- 一個 wave 停在 `s_waitcnt` 80 s 不動，表示它發出去的 memory 請求一直沒回來。所以這次 A 型的根源也不是 MegaMoE 協議（協議死鎖會停在輪詢 loop），和 B、C 型一樣指向 kernel 以下的層。
- 153 的 B 型在第一次 rocgdb attach（會 suspend / resume queue）之後自己恢復了，和 12-09 觀察到「attach 常常能救回 hang」一致。
- 目前的推論：某個 rank 的 memory 交易（可能是跨 GPU 的 XGMI 存取）沒有完成，或 CP 沒有收掉已經結束的 dispatch。MegaMoE 是跨 GPU 細粒度存取最多的 kernel，所以可能是觸發條件，但卡住的地方在它下面。`none` 三次都不 hang 的話，報告要同時給 MegaMoE 開發者和 ROCm driver / firmware 團隊。

**decode：q rope 移進 attention 的代價（152，`prof_c512_p8_qrope_attn` 對 `prof_c512_p8_stack`，DP0，bs 16-23）**

| kernel | before us / call | after us / call | before us / step | after us / step |
|---|---|---|---|---|
| `fused_k_norm_rope_flashmla` | 5.6 | 4.3 | 225.3 | 173.2 |
| fused attention (all instances) | 31.5 | 31.9 | 1231 | 1247 |
| `_rmsnorm_fake_quant_fp8_kernel` (q norm) | 4.2 | 4.2 | 167.1 | 166.6 |

- 前提成立：attention 吸收 q rope 只慢 0.4 us / call，K store 快 1.3 us，每個 step 淨省約 35 us。
- 兩次 run 的 token 分布不同（MegaMoE 選的 tile 不同），所以整個 step 的時間不能直接比，只比單顆 kernel。
- 合併後的預期：q norm 加 K store 現在是 340 us / step，ATOM 合併版是 4.0 us × 40 = 160 us，省約 180 us；加上 q rope 的 35 us，共約 215 us（step 的 1.4%）。
- 做法：新的 tree（sglang_p8 的 copy，不動正在用的 sglang_p8），一個 launch 開 2B 個 block，前 B 個做 K store（沿用現在的 kernel），後 B 個做 q_lora 的 RMSNorm 加 per-32 ue8m0 fp8 量化（輸出 bf16 norm 給 indexer、fp8 code 和 scale 給 wq_b）。RMSNorm 的加總順序和 Triton 不同，無法保證 bitwise 一樣，所以用 GSM8K 驗，再跑 20 分鐘 A/B。


## 12-11 14:00 台北：hang 不是 MegaMoE 獨有、ROCm 對照實驗、decode 合併 A/B 進行中

| node | job | problem it addresses | status at 14:00 |
|---|---|---|---|
| 150 | torch-only stress test (GEMM + RCCL all_reduce in a CUDA graph, 1 h), then 2 x 1 h ATOM c512 | hang: can it be reproduced without SGLang; does ROCm 7.2.4 (ATOM) also hang | stress 13:18-14:18, 363k steps, 0 stalls so far; ATOM runs follow |
| 151 | c512 1 h, `--moe-a2a-backend none`, run 2 | hang: more samples without MegaMoE | measuring, ends about 14:30 |
| 152 | decode: q norm + K store in one launch, 20 min A/B | perf: expected TTT and P90 Int +0.5 to +1.1% | GSM8K 0.904 passed; flag-off arm done; flag-on arm ends about 14:35 |
| 153 | c512 1 h, `--moe-a2a-backend none`, run 3 | hang: decisive test | done 13:54, no hang, 0 kicks |

### hang：不是 MegaMoE 造成的（MegaMoE 關掉也會 hang）

| arm | 1 h runs | stalled |
|---|---|---|
| MegaMoE (since 12-11 00:00) | 10 | 8 |
| none (RCCL instead of MegaMoE) | 3 | 1 (150, 13:11) |

| 150 hang without MegaMoE (13:11, about 4 min into the measured phase) | observation |
|---|---|
| host | all 8 schedulers in `Event.synchronize` (process_batch_result_decode) |
| GPU | every rank has one active dispatch: `ncclDevKernel_Generic_1`, `runRing<bf16, FuncSum, ProtoSimple>`, same grid |
| waves | alive; PCs change between the two dumps; all in the `s_sleep` / system-scope load / `buffer_inv` wait loops |
| queues | QID 2 read index unchanged for 90 s, about 2,640 packets pending |
| GPU use | 0% on all 8 |

- 回答「是不是 MegaMoE 造成的」：不是。沒有 MegaMoE 時一樣會 hang，而且樣子一樣是「每張 GPU 都卡在跨 GPU 的通訊 kernel 裡等別張 GPU」。這次是 RCCL 的 all-reduce，8 個 rank 全都在輪詢對方應該寫的 flag，等了 90 秒都沒等到。
- 新的形態記為 D：wave 在輪詢 loop 裡跑（PC 會動），和 A 型（wave 停在一般的 memory 指令上、PC 不動）不同，但都在等跨 GPU 的資料。MegaMoE 和 RCCL 的共同點是 GPU 之間靠「寫到對方記憶體、自己輪詢」同步，所以出錯的地方在它們下面：ROCm 10 的 user space（ROCr / CLR）、driver 或 firmware / XGMI fabric。
- 沒有 MegaMoE 的 hang 機率看起來比較低（3 次 1 次，MegaMoE 是 10 次 8 次），所以 MegaMoE 會提高觸發的機率（跨 GPU 的細粒度存取比較多），但不是根源。
- 原本的計畫「報給 MegaMoE 開發者」取消，改報 ROCm（runtime / driver / firmware）。報告草稿在 `hang_report/ROCM_HANG_DRAFT.md`，還沒發，先給你看。
- 更正：之前說「ATOM 沒 hang 過」的證據不夠。ATOM 只有 1 次完整的 1 h c512 run（其他幾次是 RCCL segfault 等別的問題，沒跑完）。以每小時 0.8 次的機率，1 小時沒 hang 有 20% 是運氣。所以 150 接著跑兩次 1 h 的 ATOM（ROCm 7.2.4，同一台、同一個 driver、同樣用 MegaMoE）。

**接下來的判定（策略：找出是哪一層，交給負責的團隊；同時做出不用 SGLang 的 reproducer）**

| test | node | if it hangs | if it never hangs |
|---|---|---|---|
| torch-only stress (`tools/ar_stress.py`, ROCm 10) | 150, 13:18-14:18 | ROCm 10 + RCCL reproducer without SGLang: attach to the ROCm report | the trigger needs more of SGLang's pattern (MegaMoE, copies, more queues); keep the SGLang runs as the reproducer |
| ATOM c512 2 x 1 h (ROCm 7.2.4) | 150, after the stress test | the platform (driver / firmware / fabric) is involved, not only ROCm 10 user space | points to ROCm 10 user space; next is SGLang on the ROCm 7.2.4 image on 153 |

### decode：q norm 和 K store 合成一個 launch（152）

| batch | K cache | q norm bf16 diffs | fp8 code / scale diffs | two launches (us) | one launch (us) |
|---|---|---|---|---|---|
| 1 | identical | 0 | 0 / 0 | 3.5 | 2.1 |
| 20 | identical | 0 | 0 / 0 | 4.2 | 2.3 |
| 64 | identical | 0 | 0 / 0 | 4.2 | 2.4 |
| 120 | identical | 0 | 0 / 0 | 4.3 | 2.4 |
| 640 | identical | 2 / 819,200 | 0 / 0 | 5.3 | 3.3 |

- 時間是 CUDA graph 裡連續執行的 microbenchmark（`tools/test_qnorm_kstore.py`）。實際 step 裡兩顆 kernel 是 4.2 + 4.3 us（有 PDL 等待、cache 比較冷），所以實際省的應該比 microbenchmark 多。
- 新的 tree 是 `sglang_p9`，flag `SGLANG_HIP_DSV41_FUSED_QNORM_KSTORE=1`。只在 decode / target verify、2-D bf16、q_lora 1280、wq_b 吃 MXFP8 的時候啟用；query 的 RoPE 一律移進 attention。
- GSM8K 0.904（p7 baseline 0.899）。

| 20 min A/B (152) | 10 min TTT / P90 Int | 20 min TTT / P90 Int |
|---|---|---|
| p9, flag off | 279,073 / 156.7 | 327,718 / 159.6 |
| p9, flag on | running | running |

- flag off 那輪 13:43 被 kick 一次（停約 40 s），所以 20 分鐘的數字偏低，主要比 10 分鐘的。
- 預期：每層省 1.8 到 4 us，每個 step 省 70 到 170 us，TTT 和 P90 Int 各 +0.5 到 +1.1%（13:00 寫的 +1.4% 偏高）。

### decode step 和 ATOM 的差距重新量（同樣 bs 16-23，trace 層級）

| ms | SGLang (p8, q rope in attention) | ATOM |
|---|---|---|
| verify / decode forward p50 | 14.6 | 14.44 |
| DSpark draft | 1.6 | 1.21 |
| decode-to-decode cycle p50 | 16.5 | 16.1 |
| client chunk gap p50 (1 h runs, no profiler) | 16.13 | 14.64 |

| kernel category (us / decode cycle = verify + draft + glue, bs 16-23) | SGLang | ATOM |
|---|---|---|
| copy / memset | 731 | 168 |
| K store + q norm (ATOM: `_norm_rope_window`) | 365 | 173 |
| indexer top-k | 369 | 392 |
| mHC, all kernels (`mega_mhc` + `_hc_mix_*`, `mhc_post`, `small_m`) | 998 | 990 |
| MoE | 7,840 | 8,220 |

- 15:20 台北更正表頭：這張表是整個 decode 週期（一個 VERIFY 開始到下一個 VERIFY 開始，含 draft 和中間的 glue），不是只有 verify。copy / memset 731 us 拆開是 verify 338、verify 到 draft 之間 119、draft 218、draft 到 verify 之間 57（`tools/copy_by_region.py`，`analysis_1211/copy_by_region_sgl.txt`）。
- 在 GPU 上、同樣的 batch size，verify 只比 ATOM 慢 0.16 ms，draft 慢 0.39 ms。所以每個週期 GPU 上的差距約 0.4 ms，比 client 量到的 1.5 ms 小很多。
- 不一致的原因：開 profiler 時 ATOM 的週期從 14.64 變成 16.1 ms，SGLang 只從 16.13 變成 16.5 ms。所以用 profile 比兩邊的週期會低估差距，剩下約 1.1 ms 要用不開 profiler 的方法找（下一步）。
- top-k 和 mHC 兩邊一樣快（我們的 `mega_mhc` 快 0.2 ms，正好抵掉多出來的小 kernel），MoE 我們已經比較快，這三項不用做。K3（top-k CSR 每個 index source 只建一次）上午已經測過沒有收益。
- 可以做的：copy / memset 多 0.56 ms（graph 外的 input 準備和 DSpark 的小 kernel，例如 `cuda_graph_buffer_registry` 每個 step 的 fill）、draft 慢 0.39 ms、q norm 合併（進行中）。
- P90 Int 的差距（5.7%）比 decode step 的差距大，有一部分來自 prefill 卡住 decode，所以 prefill admission（ATOM 的 adaptive）可能比我原本估的重要。

### clang 23

| variant | topk 512 + SWA 128 (us) | SWA 128 extend (us) | VGPR | AGPR | waves/SIMD |
|---|---|---|---|---|---|
| clang 22 | 1861.4 | 669.4 | 239 | 0 | 2 |
| clang 22 + fix | 1883.1 | 682.5 | 235 | 0 | 2 |
| clang 23 | 2745.7 | 1068.7 | 256 | 31 | 1 |
| clang 23 + fix | 2057.2 | 823.7 | 256 (spill 132 B) | 0 | 2 |

- 更正：11:30 寫「這個改法不影響 clang 22」不對。clang 22 加上 `__launch_bounds__(..., 2)` 後排程會變，慢約 1%。所以 aiter 的修法改成只在 clang 23 以上生效（`#if __clang_major__ >= 23`），clang 22 維持原樣。patch 在 `clang_attn/issue_repro/aiter_fix.patch`。
- compiler issue 的 reproducer 做好了：`clang_attn/issue_repro/kernel.bc`（51 KB，只有一顆 kernel），兩個 compiler 用同一條 codegen 指令，clang 22 是 239 VGPR / occupancy 2，clang 23 是 256 VGPR + 31 AGPR / occupancy 1。kernel 帶 `amdgpu-agpr-alloc="0"`，clang 23 還是用了 AGPR，多出 62 個 `v_accvgpr_read/write`。草稿在 `clang_attn/issue_repro/ISSUE_DRAFT.md`，還沒發。
- 表裡的 VGPR 是 bench 的那一個 instance（kernel 9 到 12），和 11:30 表裡的 249 是不同 instance。

## 12-11 15:00 台北：q norm 合併保留、draft step 是剩下最大的差距、hang 換更像 serving 的 reproducer

| node | job | problem it addresses | status at 15:00 |
|---|---|---|---|
| 150 | ATOM c512 1 h, ROCm 7.2.4, retry 2 and 3 | hang: does ATOM (same MegaMoE, same driver) hang in 1 h | retry 1 died in init (not a hang); retry 2 past init 14:51, measuring |
| 151 | torch-only stress v2, 1 h (`tools/ar_stress2.py`) | hang: reproducer without SGLang | started 14:46, 0 stalls so far |
| 152 | decode: today's three flags on `sglang_p11`, all off vs all on, 20 min each | perf: total gain of the decode work | off arm running, on arm ends about 15:35 |
| 153 | decode: DSpark draft through Mega-mHC on `sglang_p10`, off vs on, 20 min each | perf: expected TTT and P90 Int +0.6 to +0.7% | off arm ends 15:02, on arm about 15:25 |

### decode：q norm + K store 合併的 A/B 結果（152）

| 20 min A/B | 10 min TTT / P90 Int | 15 min TTT / P90 Int | 20 min TTT / P90 Int |
|---|---|---|---|
| p9, flag off | 279,073 / 156.7 | 314,663 / 158.7 | 327,718 / 159.6 |
| p9, flag on | 280,402 / 158.8 | 314,958 / 161.6 | 327,145 / 161.5 |
| on vs off | +0.5% / +1.3% | +0.1% / +1.8% | -0.2% / +1.2% |

- P90 Int 三個時間點都高 1.2 到 1.8%，TTT 持平（±0.5% 是雜訊範圍）。預期是兩者各 +0.5 到 +1.1%，P90 Int 有達到，TTT 沒看到。
- 決定保留（之後的 stack 都開 `SGLANG_HIP_DSV41_FUSED_QNORM_KSTORE=1`）。

### decode：剩下的差距幾乎都在 draft step

| step kind (bs 16-23) | SGLang (ms) | ATOM (ms) | gap (ms) |
|---|---|---|---|
| verify | 14.55 | 14.45 | 0.10 |
| draft | 1.56 | 1.16 | 0.40 |

| draft step item | SGLang (ms) | ATOM (ms) | what differs |
|---|---|---|---|
| mHC (stats, sinkhorn, post, combine, norm) | 0.19 | 0.06 | SGLang runs 8 launches a stage, ATOM one Mega-mHC per sublayer |
| copy / memset | 0.22 | 0.06 | about 30 small torch ops build the draft attention metadata in the graph |
| `_mxfp8_quant_rows` | 0.065 | 0 | the attention input is quantized twice (wkv and wq_a), the shared expert input once |
| vocab GEMM + argmax | 0.23 | 0.21 | ATOM gathers rows and splits the vocab, about the same total |
| MoE | 0.36 | 0.34 | same kernel |

- verify step 已經和 ATOM 一樣快（我們的 bs 略小，換算後差不到 1%）。剩下可以辨認的差距是 draft step 的 0.4 ms，一個週期（verify + draft）約 16.1 ms，占 2.5%。
- draft 的 mHC：verify 早就用 Mega-mHC，draft 的 3 個 stage 卻還走舊的多 kernel 路徑（建 stage 時寫死 `boundary_mhc_fusions=False`）。改成和 target 一樣：attention 的輸入、norm 和係數一次 launch，attention 的 hc_post 併進 FFN 那一次。每個 stage 從 8 個 launch 變 3 個。flag `SGLANG_HIP_DSV41_DSPARK_MEGA_MHC=1`，tree `sglang_p10`。
- 同一個 launch 再輸出 attention 輸入的 MXFP8，wkv 和 wq_a 共用，省兩次 quant。flag `SGLANG_HIP_DSV41_DSPARK_ATTN_MXFP8_INPUT=1`，tree `sglang_p11`。
- vocab GEMM 不做：ATOM 是先 all-gather 再切 vocab，總時間和我們差不多。

| change | GSM8K | accept len | expected gain (TTT and P90 Int) | A/B |
|---|---|---|---|---|
| draft Mega-mHC (p10) | 0.894, rerun 0.904 | 3.402 / 3.403 | +0.6 to +0.7% (0.10 to 0.12 ms a cycle) | 153, running |
| + draft attention MXFP8 input (p11) | 0.897 | 3.383 | +0.1% (13 us a cycle) | 152 with the q norm fusion, running |
| draft attention metadata in one kernel | not built | | +0.4 to +0.6% (60 to 100 us a cycle) | next |

- 第一次 GSM8K 0.894 差門檻 0.001，重跑 0.904。之前 15 次 gate 的範圍是 0.894 到 0.914，accept len 範圍 3.372 到 3.403，這三次都在範圍內。draft 只影響接受率不影響輸出 token，accept len 沒變，表示 draft 的數學和原本一致。
- 153 off 那輪目前 10 min 280,841 / 158.7、15 min 315,464 / 161.4，on 那輪約 15:25 出來。

### hang：純 torch 的 stress 1 小時沒 hang，換成更像 serving 的負載

| test | result |
|---|---|
| stress v1 (graph of GEMM + RCCL all_reduce, D2H + host sync a step), 150, 1 h | 622,852 steps, 0 stalls |
| SGLang none (no MegaMoE), 151 run 2, 1 h | no hang (none arm now 4 runs, 1 stalled) |
| ATOM c512 retry 1, 150 | died in init: DP rank 4 reached the TCPStore 4 min before the slowest rank and timed out after 300 s; not a hang |

- v1 沒 hang：graph 裡單純的 RCCL ring all-reduce 自己不會卡，觸發需要 serving 裡別的東西。
- SGLang 和 ATOM 都有、v1 沒有的：engram 表格放在 host 記憶體（每張 GPU 約 94 GiB，`cudaHostRegister`），GPU kernel 每個 forward 直接隔著 PCIe 隨機讀它。沒有 ATS 時 GPU 用自己的 page table 映射這些 host page，隨機讀幾乎每列都 translation miss。另外還有 SDMA 拷貝和多個 stream 同時跑。A 型 hang（wave 停在 memory 指令）可能和這種 host 讀取壓力有關，還沒證實。
- v2 加上這三樣，每個可以單獨開關：80 GiB host 表格（graph 裡兩層做隨機 gather）、256 MiB 的 SDMA 拷貝、側 stream 上的 GEMM。151 已經開始跑 1 h。如果 v2 會 hang，就是不用 SGLang 的 reproducer，再逐一關掉三樣找出是哪一個。
- ATOM 的 retry 1 是啟動時各 rank 慢了幾分鐘（page-lock 94 GiB），不是 hang。retry 2 已經過了 init。
- `hang_report/ROCM_HANG_DRAFT.md` 已經補上 v1 的結果，還沒發。

## 12-11 15:10 Taipei: weekly report (best c256 / c384 / c512)

| conc | start TTT | start P90 Int | now TTT | now P90 Int | vLLM TTT | vLLM P90 Int | ATOM TTT | ATOM P90 Int |
|---|---|---|---|---|---|---|---|---|
| c256 | 192,752 | 139.7 | 212,982 | 221.3 | 206,961 | 200.0 | 222,237 | 238.7 |
| c384 | n/a | n/a | 291,083 | 194.0 | n/a | n/a | 303,239 | 201.6 |
| c512 | 322,450 | 95.5 | 374,619 | 162.4 | 353,736 | 101.7 | 385,392 | 172.1 |

- 1 h AgentX, DEP8, MI355X. Start = 12-04 (10 DSV4.1 PRs + #54844, no #56082); vLLM and ATOM = InferenceX (12-03, 12-07).
- This week: c256 +10.5% TTT / +58% P90 Int, c512 +16% / +70%.
- vs vLLM: from behind (c256 -6.9% / -30%, c512 -8.8% / -6.1%) to ahead (c256 +2.9% / +11%, c512 +5.9% / +60%).
- vs ATOM, still behind: TTT -2.8 to -4.2%, P90 Int -3.8 to -7.3%.
- Optimizations: per-conc PDI (96 / 80 / 48), static EPLB with fused router gate, ATOM's HIP mega mHC kernel, fused attention + wo_a, FP8 draft wo_a, faster prefix match, no HiCache at c512; today q-norm + K-store fusion (+1.2% P90 Int).
- clang23: 33 more registers in prefill attention; occupancy 2 to 1, 1.45x slower.
  - Workaround: clang22-built aiter.
  - Partial source fix (`__launch_bounds__` min 2 waves, clang ≥23): 2746 to 2057 us, vs 1906 on clang22.
  - LLVM reproducer ready.
- Hang: the GPU queue stops consuming packets while waves spin.
  - Hang tests on 150/153 without rescue: 8/10 MegaMoE runs stalled within 1 h (6 never recovered), 1/4 with RCCL.
  - Stress tests have not reproduced it; ATOM control runs ongoing; ROCm report drafted.
