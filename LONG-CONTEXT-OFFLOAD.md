# Long-Context (`4K–16K` Native DRAM) & Tiered Host-RAM ("System VRAM") Paged KV Offload (`32K–40K`) on Tenstorrent Grayskull `e75`

This engineering guide documents the chunked prefill (`C = 256`), blockwise online-softmax decode, and tiered Host-RAM paged KV-cache offloading architecture that unlocks **full `40,960`-token native Qwen3-4B context** on a **`8.0 GB` Tenstorrent Grayskull `e75`** (`device_id=1`, `11×8 = 88` Tensix worker cores, `1000 MHz`, `56 W` TDP, `tt-metal v0.55.0`) paired with **`61.95 GB` Host DDR5 RAM** (`AMD Ryzen 7 7700`, `AVX-512` + `AVX-512 BF16`).

All empirical measurements below are persisted verbatim in [`results/e75_qwen3_long_context_benchmark.json`](results/e75_qwen3_long_context_benchmark.json).

---

## 1. Headline Measured Results (`qwen3:4b-q4_K_M`, `bfp8`, Grayskull `e75`)

![Long-Context & Host-RAM KV Offload Executive Summary](diagrams/e75_long_context_offload.png)

- **100% Live Needle-in-a-Haystack Passkey Retrieval (`15 / 15` across `2K–32K` + `40K` ceiling = `16 / 16` + `4 / 4` batched `B=4, 4K`):**
  - Every 6-digit passkey placed at `Start (10%)`, `Middle (50%)`, and `End (90%)` was retrieved **verbatim** at `2K`, `4K`, `8K`, `16K` (native `e75` DRAM) and `32K` / `40K` (cold Host-RAM paged KV blocks!).
- **Native On-Device DRAM Working Context (`kv_offload="auto"` → `on_device`):**
  - **`B = 1`:** `1K` (`4.18 GB`), `2K` (`4.32 GB`), `4K` (`4.60 GB`), `8K` (`5.16 GB`), and **`16,384` tokens (`6.285 GB / 8.0 GB`, `1.715 GB` headroom)** — 100% resident in `e75` DRAM!
  - **`B = 4, ctx = 4,096`:** **`6.384 GB / 8.0 GB`** DRAM, `953.6 prefill tok/s`, `2.80 aggregate decode tok/s`, **`4/4` NIAH exact match**.
  - Auto-sizing (`max_safe_ctx_e75()`): `B=1 → 18,176`, `B=4 → 4,352`, `B=8 → 2,048`, `B=16 → 1,024`, `B=32 → 512`.
- **Tiered Host-RAM ("System VRAM") Paged KV Offload (`kv_offload="auto"` → `host_ram`):**
  - Unlocks **`32,768` tokens** (`4.605 GB` `e75` DRAM + `3.938 GB` Host DDR5 RAM) and Qwen3-4B's full **`40,960`-token native ceiling** (`4.609 GB` `e75` DRAM + `5.062 GB` Host DDR5 RAM) while keeping **100% of `bfp8` weights resident on `e75`** and **`3.39 GB` of `e75` DRAM headroom free**!
- **Cold-KV Backend Shootout (`host_avx512` vs `pcie_stream` over PCIe Gen3 x4):**
  - At `32,768` tokens (`28,672` cold tokens in Host RAM + `4,096` hot tokens on `e75`):
    - **`host_avx512`** (vectorized Host DDR5 BF16 GQA + exact FP32 LSE merge): **`1,903.4 ms/tok` (`0.53 tok/s`)**, only `0.58 MiB/tok` PCIe traffic!
    - **`pcie_stream`** (streaming cold pages across PCIe Gen3 x4 onto `e75`): **`11,360.5 ms/tok` (`0.09 tok/s`)**, `3.94 GiB/tok` PCIe traffic!
    - **Winner:** **`host_avx512` is `5.97×` faster at `32K` (`2.01×` faster at `8K`)** with **`PCC = 0.996861`** and **`top1_agree = True`** vs `pcie_stream`!
  - **Surprising bonus at `16K`:** Running `16K` in `host_ram` mode (`4K` hot + `12K` cold in DDR5) decodes at **`1,487 ms/tok` (`0.67 tok/s`)** — **`2.58×` faster** than `16K` pure `on_device` decode (`3,836 ms/tok`, `0.26 tok/s`) while using **`1.68 GB` less `e75` DRAM**!

---

## 2. Architecture: How It Works

### 2.1 Chunked FlashAttention-2 Prefill (`chunk_size = 256`) & Extended RoPE (`40,960`)
Single-shot prefill on Grayskull `e75` fails above `S = 352` tokens for two hardware reasons:
1. `ttnn.fill_cache` enforces `num_kv_heads * (S_pad / 32) <= 88` cores (`update_cache_op.cpp:57`), capping `n_kv = 8` at `S_pad <= 352`.
2. Single-shot attention buffers overflow Grayskull's `1 MiB` per-core L1 SRAM at long `S`.

`qwen3_e75_ttnn.py` solves both cleanly:
- **Paged Block Pool:** Allocates `k_caches` / `v_caches` in `ttnn.bfloat16` (required by Grayskull `#12931`) as `[num_blocks, n_kv, 256, 128]` (identical total bytes to contiguous) plus a tiny `256`-token `k_tail_caches` / `v_tail_caches` buffer (`36 MB` at `B=1`) for in-place `ttnn.update_cache` during decode.
- **Native Paged Fill + FlashAttention-2:** Processes incoming prompts in tile-aligned `C = 256` chunks (`c_pad = 256` for multi-chunk prompts so every chunk hits a single cached `q_chunk_size=128, k_chunk_size=128, exp_approx_mode=False` kernel with zero causal leakage):
  - Writes each chunk's `K, V` directly into physical block `c` via `ttnn.experimental.paged_fill_cache`.
  - Computes exact causal FlashAttention-2 over all prior blocks `0..c` via `ttnn.transformer.chunked_scaled_dot_product_attention(..., chunk_start_idx=pos, program_config=SDPAProgramConfig(q_chunk_size=128, k_chunk_size=128, exp_approx_mode=False))`.
- **Extended RoPE:** Precomputes `cos`/`sin` tables up to `max_seq_len` (up to `40,960` tokens with Qwen3's native `rope_theta = 1,000,000.0`; costs only `20 MB` DRAM at `40K`).

### 2.2 Layer-Outer Prefill + Tiered Hot/Cold Paged Decode (`32K–40K`)
When `max_seq_len > max_safe_ctx_e75(...)` (e.g., `32,768` or `40,960` on `4B bfp8`):
1. **Prefill (`_prefill_layer_outer_host_ram`):**
   - Allocates **one shared single-layer scratch KV buffer** on `e75` (`128 MB` at `32K`, `160 MB` at `40K`, reused across all 36 layers!).
   - For each layer `idx = 0..35`, runs all `C = 256` chunks through layer `idx` on `e75` using native `chunked_scaled_dot_product_attention` (**100% on-device FlashAttention-2**, zero repeated cold-page PCIe sweeps!).
   - Offloads the cold prefix `[0 : cold_len)` **once per layer** into `HostColdPageStore` (`bf16` pages of `page_size = 512` tokens in Host DDR5 RAM), and copies the hot suffix `[cold_len : seq_len)` directly on-device into layer `idx`'s persistent `4,096`-token hot window (`0.56 GB` across all 36 layers).
   - Deallocates the `128–160 MB` scratch buffer immediately after layer 35.
2. **Decode (`_decode_step_paged` + Exact FP32 Log-Sum-Exp Merge):**
   - Because cold pages strictly precede the hot window (`[0, cold_len)` vs `[cold_len, cur_pos]`), cold attention is **100% non-causal**.
   - Hot window (`<= 4,096` tokens) is evaluated on `e75` in `2,048`-token concatenated batches (`concat` along `dim=2` -> `[1, n_kv, 2048, 128]`, avoiding Grayskull's slow `dim=0` transpose-reduce!), producing exact `(m_hot, l_hot, O_hot)`.
   - Cold pages in Host DDR5 RAM are evaluated via vectorized `AVX-512` `bfloat16` GQA online-softmax (`HostColdPageStore.attend_host_avx512`), producing `(m_cold, l_cold, O_cold)` with only `~16 KiB/layer` (`0.58 MiB/tok` total) PCIe traffic.
   - Both partitions are combined via exact FP32 log-sum-exp merge (`paged_kv_offload.merge_online_softmax`):
     $$m = \max(m_{\text{cold}}, m_{\text{hot}}), \quad \alpha_i = l_i \exp(m_i - m), \quad O = \frac{\alpha_{\text{cold}} O_{\text{cold}} + \alpha_{\text{hot}} O_{\text{hot}}}{\alpha_{\text{cold}} + \alpha_{\text{hot}}}$$
   - If generation grows past `hot_window_tokens`, the oldest `512`-token page is automatically evicted from `e75` to `HostColdPageStore` via ring-managed physical block IDs.

---

## 3. Empirical Benchmarks (`qwen3:4b-q4_K_M`, `bfp8`, Live Grayskull `e75`)

![Long-Context Prefill, Decode & Cold-Backend Shootout](diagrams/long_context_scaling.png)

### 3.1 Context Scaling (`1K` to `40K` Tokens, `B = 1`)

| Target Context | Mode / Cold Backend | Prompt Tokens | Prefill (ms / tok/s) | Decode (ms/tok / tok/s) | `e75` DRAM (of `8.0 GB`) | Host RAM KV | Mean / Peak Power (`tt-smi`) | Peak ASIC Temp |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `1,024` | `on_device` | `1,000` | `953 ms` (**`1,049.0 tok/s`**) | `515 ms` (`1.94 tok/s`) | `4.18 GB` (`3.83 GB` free) | `0.00 GB` | `38.6 / 46.0 W` | `58.1 °C` |
| `2,048` | `on_device` | `2,024` | `1,954 ms` (**`1,036.0 tok/s`**) | `635 ms` (`1.57 tok/s`) | `4.32 GB` (`3.68 GB` free) | `0.00 GB` | `39.3 / 48.0 W` | `58.3 °C` |
| `4,096` | `on_device` | `4,072` | `4,208 ms` (**`967.7 tok/s`**) | `1,093 ms` (`0.92 tok/s`) | `4.60 GB` (`3.40 GB` free) | `0.00 GB` | `39.8 / 49.0 W` | `58.7 °C` |
| `8,192` | `on_device` | `8,168` | `9,679 ms` (**`843.9 tok/s`**) | `2,006 ms` (`0.50 tok/s`) | `5.16 GB` (`2.84 GB` free) | `0.00 GB` | `40.6 / 50.0 W` | `59.7 °C` |
| `16,384` | `on_device` | `16,360` | `24,547 ms` (**`666.5 tok/s`**) | `3,836 ms` (`0.26 tok/s`) | **`6.29 GB`** (`1.72 GB` free) | `0.00 GB` | `42.1 / 51.0 W` | `61.9 °C` |
| `16,384` | `host_ram` (`host_avx512`) | `16,360` | `37,143 ms` (`440.5 tok/s`) | **`1,487 ms` (`0.67 tok/s`)** | **`4.61 GB`** (`3.40 GB` free) | `1.69 GB` | `44.3 / 52.0 W` | `63.5 °C` |
| **`32,768`** | `host_ram` (`host_avx512`) | `32,744` | `96,028 ms` (**`341.0 tok/s`**) | **`1,898 ms` (`0.53 tok/s`)** | **`4.61 GB`** (`3.40 GB` free) | `3.94 GB` | `46.6 / 53.0 W` | `65.0 °C` |
| **`40,960`** | `host_ram` (`host_avx512`) | `40,836` | `133,075 ms` (**`306.9 tok/s`**) | **`2,116 ms` (`0.47 tok/s`)** | **`4.61 GB`** (`3.39 GB` free) | `5.06 GB` | `48.8 / 56.0 W` | `68.0 °C` |
| `B=4, 4,096` | `on_device` (batched) | `4 × ~923` | `3,872 ms` (**`953.6 tok/s`**) | `2.80 agg tok/s` (`0.70/user`) | **`6.38 GB`** (`1.62 GB` free) | `0.00 GB` | — | — |

### 3.2 Cold-Page Decode Backend Shootout (`host_avx512` vs `pcie_stream`)

| Context (`Cold / Hot`) | Host RAM KV | `host_avx512` (ms/tok) | `pcie_stream` (ms/tok) | Speedup | Logits PCC (`avx512` vs `pcie`) | Top-1 Agree? |
|---|---:|---:|---:|---:|---:|:---:|
| `8,192` (`4K / 4K`) | `0.56 GB` | **`1,280.3 ms` (`0.78 tok/s`)** | `2,568.2 ms` (`0.39 tok/s`) | **`2.01×`** | **`0.996827`** | **Yes** |
| `32,768` (`28K / 4K`) | `3.94 GB` | **`1,903.4 ms` (`0.53 tok/s`)** | `11,360.5 ms` (`0.09 tok/s`) | **`5.97×`** | **`0.996861`** | **Yes** |

### 3.3 Mathematical Parity & Live Needle-in-a-Haystack Verification

![Tiered Memory Architecture and Live 2K–32K NIAH Heatmap](diagrams/long_context_memory_and_niah.png)

| Verification Check | Setup | PCC | Max Abs Err | Exact Match / Top-1 |
|---|---|---:|---:|:---:|
| CPU Chunked Causal vs Monolithic FP32 SDPA | `S=1050, C=256, 32Q/8KV` | **`1.000000`** | `1.79e-6` | Exact |
| CPU Hybrid `HostColdPageStore` (`bf16`) + Hot LSE vs FP32 | `S=4096 (3K cold + 1K hot)` | **`0.999986`** | `5.56e-4` | Exact |
| Live `e75` `qwen3:0.6b` Chunked Prefill vs PyTorch FP32 | `S=422` (NIAH `748291`) | **`0.954190`** (`0.9893` at `S=1024`) | `5.82` | **Top-1 Match + `748291`** |
| Live `e75` `qwen3:0.6b` `host_ram` vs `on_device` | `256` cold + `166` hot | **`0.999999`** | **`0.0000`** | **100% Greedy Match + `748291`** |
| Live `e75` `qwen3:4b` Chunked Prefill vs PyTorch FP32 | `S=422` (NIAH `583920`) | **`0.921195`** | `9.29` | **Top-1 Match + `583920`** |
| Live `e75` `qwen3:4b` `host_ram` vs `on_device` | `256` cold + `166` hot | **`0.999998`** | **`0.0000`** | **100% Greedy Match + `583920`** |
| **Live `e75` `qwen3:4b` NIAH (`2K, 4K, 8K, 16K, 32K` × 3 depths)** | `15` unique 6-digit passkeys | — | — | **`15 / 15 (100.0%)` Exact** |
| **Live `e75` `qwen3:4b` 40K NIAH (`40,836` prompt tokens)** | Needle at `15%` (cold Host RAM) | — | — | **`PASS ('914268')`** |
| **Live `e75` `qwen3:4b` Batched `B=4, ctx=4K` NIAH** | `4` independent passkeys | — | — | **`4 / 4 (100.0%)` Exact** |

---

## 4. Usage: Standalone Native `ttnn` CLI & OpenAI HTTP Server (No Ollama Required!)

> **Runtime Independence:** Neither `qwen3_e75_ttnn.py` nor `e75_server.py` requires the Ollama runtime daemon. `e75_server.py` is a standalone native `ttnn` server exposing **first-class OpenAI-compatible endpoints (`/v1/chat/completions`, `/v1/models`)** alongside optional Ollama-compatible endpoints (`/api/chat`, `/api/chat_batch`, `/api/tags`). Local Ollama GGUF blobs are simply used as a convenient zero-download local weight source (direct HuggingFace `safetensors` / `bf16` weights are equally supported as a clean weight source without installing Ollama).

### Direct CLI (`qwen3_e75_ttnn.py`)
```bash
source ../env.sh

# 8K or 16K native on-device working context (auto -> on_device)
python3 qwen3_e75_ttnn.py \
  --model qwen3:4b-q4_K_M --profile bfp8 --max-seq-len 16384 --kv-offload auto \
  --cache-dir .tt_weight_cache --no-think --prompt "Summarize Grayskull e75 memory hierarchy."

# Full 32K or 40K working context (auto -> host_ram with AVX-512 DDR5 cold KV pages)
python3 qwen3_e75_ttnn.py \
  --model qwen3:4b-q4_K_M --profile bfp8 --max-seq-len 32768 --kv-offload auto \
  --hot-window 4096 --page-size 512 --cache-dir .tt_weight_cache --no-think \
  --prompt "Analyze this long log..."
```

### Standalone Native `ttnn` Server (`e75_server.py`, Default `max_seq_len=8192`)
```bash
source ../env.sh

# Default: 8K native on-device DRAM (5.16 GB / 8.0 GB)
python3 e75_server.py --model qwen3:4b-q4_K_M --max-seq-len 8192 --kv-offload auto

# Extended 32K–40K working window with automatic Host-RAM paged KV offloading
python3 e75_server.py --model qwen3:4b-q4_K_M --max-seq-len 40960 --kv-offload auto --hot-window 4096

# OpenAI-compatible request (works with any OpenAI SDK / curl, zero Ollama dependency):
curl -s http://127.0.0.1:11435/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3:4b-q4_K_M",
  "temperature": 0.0,
  "max_tokens": 64,
  "enable_thinking": false,
  "messages": [{"role": "user", "content": "What is 17 * 23? Reply with only the integer."}]
}' | python3 -m json.tool
```

---

## 5. Honest Latency & Hardware Caveats

1. **On-Device `16K` Decode (`0.26 tok/s`) vs Host-RAM `16K–32K` Decode (`0.53–0.67 tok/s`):** Because Grayskull `v0.55.0` lacks `scaled_dot_product_attention_decode` (`TILE_HEIGHT` macro conflict), on-device paged decode tiles over `2,048`-token concatenated KV batches (`~12.7 ms/batch/layer` × `36` layers). At `16K` (`8` batches), on-device decode takes `3.84 s/tok`, whereas offloading `12K` cold tokens to Host DDR5 (`host_avx512`) drops decode latency to **`1.49 s/tok` (`2.58×` faster)**! For latency-sensitive `8K–16K` workloads, you can even force `--kv-offload host_ram --hot-window 2048` to trade a ~35% slower prefill for **2.5× faster decode**.
2. **Layer-Outer Prefill PCIe Overhead at `32K–40K`:** Layer-outer chunked prefill achieves **`341 tok/s` at `32K`** (`96 s`) and **`307 tok/s` at `40K`** (`133 s`) — **10× faster than 8-thread CPU prefill** while keeping `e75` DRAM at `4.61 GB`, though slower than chunk-outer `on_device` prefill (`666–1,049 tok/s`) due to transferring `[S, 2560]` hidden states between layers.
3. **Peak Power at `40K`:** Sustained `40K` prefill reaches `48.8 W` mean / `56.0 W` peak (`68.0 °C` ASIC — right at the `56 W` TDP envelope and `7 °C` below thermal throttling).
4. **Grayskull `ttnn.slice` Zero-Copy Aliasing Pitfall:** In `tt-metal v0.55.0`, calling `ttnn.slice` with full-tensor bounds returns a zero-copy alias; calling `.deallocate(True)` on it frees persistent KV DRAM in-place. All slice sites in `qwen3_e75_ttnn.py` are now protected by `_safe_slice()`.
