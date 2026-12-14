# Benchmarks & Parity Report — Qwen3 on Tenstorrent Grayskull `e75`

All measurements in this report are verbatim empirical outputs captured on live hardware (`device_id=1`, Tenstorrent Grayskull `e75`, `11×8 = 88` worker cores, `1000 MHz` AICLK, `8.0 GB` LPDDR4X-3200 DRAM, `56 W` TDP, firmware `80.17.0.0`, `tt-kmd 1.33`, `tt-metal v0.55.0`) and persisted in machine-readable JSON at [`results/e75_qwen3_benchmark.json`](results/e75_qwen3_benchmark.json).

---

## 1. Executive Summary

| Metric | `qwen3:4b-q4_K_M` (`e75`, `bfp8`) | `qwen3:4b-q4_K_M` (`e75`, `bfp4_mlp`) | `qwen3:0.6b` (`e75`, `bfp8`) | CPU Ollama (`qwen3:4b-q4_K_M`, 8T Ryzen 7 7700) |
|---|---:|---:|---:|---:|
| **Device DRAM (`B=1, ctx=1024`)** | `4.133 GB` (`3.867 GB` free) | `2.881 GB` (`5.119 GB` free) | `0.704 GB` (`7.296 GB` free) | ~4.0 GB Host RAM |
| **Device DRAM (`B=32, ctx=512`)** | `6.242 GB` (`1.758 GB` free) | `4.990 GB` (`3.010 GB` free) | `2.344 GB` (`5.656 GB` free) | N/A (`--parallel 2`) |
| **Warm Load Time (disk tile cache)** | `10.45 s` (`B=1`) / `15.37 s` (`B=32`) | `7.99 s` (`B=1`) / `12.82 s` (`B=32`) | `2.40 s` (`B=1`) / `6.39 s` (`B=32`) | ~2 s (already resident) |
| **Mean Layer PCC vs PyTorch FP32** | **`0.995921`** (36 layers) | `0.989503` (36 layers) | **`0.998857`** (28 layers) | Reference |
| **Output Logits PCC / Top-5 Overlap** | **`0.963041`** / **`1.000`** | `0.932528` / `0.800` | **`0.983792`** / `0.800` | Reference |
| **Behavioral Parity vs Live Ollama (6 tasks)** | **`6 / 6 (100.0%)`** | Not recommended for Class C | N/A | `6 / 6 (100.0%)` |
| **Exact `prompt_eval_count` Match** | **`6 / 6 (100.0%)`** | **`6 / 6 (100.0%)`** | — | Reference |
| **Prefill `S=32` / `S=128` / `S=256`** | `150.3` / `503.9` / **`826.2 tok/s`** | `150.8` / `518.3` / **`827.0 tok/s`** | `509.8` / `1409.6` / **`2036.4 tok/s`** | `30.1 tok/s` (mean) |
| **Decode `B=1` (single-user)** | `4.44 tok/s` (`225.3 ms/tok`) | `4.54 tok/s` (`220.1 ms/tok`) | `10.96 tok/s` (`91.2 ms/tok`) | `5.37 tok/s` (mean) |
| **Decode `B=8` (aggregate)** | `28.49 tok/s` (`280.8 ms/step`) | `28.49 tok/s` (`280.8 ms/step`) | `52.66 tok/s` (`151.9 ms/step`) | — |
| **Decode `B=16` (aggregate)** | `55.96 tok/s` (`285.9 ms/step`) | `58.64 tok/s` (`272.9 ms/step`) | `121.15 tok/s` (`132.1 ms/step`) | — |
| **Decode `B=32` (aggregate)** | **`111.31 tok/s`** (`287.5 ms/step`) | **`110.39 tok/s`** (`289.9 ms/step`) | **`209.46 tok/s`** (`152.8 ms/step`) | — |
| **Loaded Board Power (`tt-smi`)** | **`37.0 W`** (peak `37.0 W`, `55.9 °C`) | `37.0 W` (peak `37.0 W`, `57.1 °C`) | `36.0–37.0 W` (`55.4 °C`) | ~65–88 W host CPU package |
| **Energy Efficiency (`B=32`)** | **`0.332 J/tok`** (**`3.01 tok/s/W`**) | `0.335 J/tok` (`2.98 tok/s/W`) | **`0.172 J/tok`** (**`5.82 tok/s/W`**) | ~12–16 J/tok (CPU) |

---

## 2. Numerical Fidelity & Parity Verification

![Layer-by-Layer PCC and Behavioral Parity](diagrams/layer_pcc_and_parity.png)

### 2.1 Layer-by-Layer PCC vs PyTorch FP32 Reference (`GGUFReader` → `Qwen3PyTorchReference`)

Evaluated on a 63-token CLAR Round 6 diagnostic prompt (`bind: address already in use` → expected `PORT_ALREADY_BOUND`):

| Model & Profile | Embed PCC | Layer 0 PCC | Mid Layer PCC | Last Layer PCC | Mean Layer PCC | Final Norm PCC | Logits PCC | Logits MAE | Top-1 Match | Top-5 Overlap | Greedy Token Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| `qwen3:0.6b` (`bfp8`, 28L) | `0.999998` | `0.996056` | `0.999954` | `0.990999` | `0.998857` | `0.977915` | `0.983792` | `0.537` | **Yes** | `0.80` | `75%` (punctuation) |
| **`qwen3:4b-q4_K_M` (`bfp8`, 36L)** | **`0.999999`** | **`0.993437`** | **`0.999911`** | **`0.948806`** | **`0.995921`** | **`0.961843`** | **`0.963041`** | **`0.787`** | **Yes** | **`1.00`** | **`100%`** |
| `qwen3:4b-q4_K_M` (`bfp4_mlp`, 36L) | `0.999999` | `0.990964` | `0.997960` | `0.828836` | `0.989503` | `0.928536` | `0.932528` | `1.599` | **Yes** | `0.80` | `100%` |

**Key Finding:** Moving MLP weights from `bfloat8_b` (7-bit mantissa) to `bfloat4_b` (3-bit mantissa) doubles output logit MAE (`0.787 -> 1.599`) and drops last-layer PCC from `0.9488` to `0.8288` with **virtually zero speedup** (see Section 3). Therefore **`bfp8` is strongly recommended as the default profile**; `bfp4_mlp` is reserved for long-context batched workloads needing the extra `1.25 GB` of DRAM headroom.

### 2.2 Live Behavioral Parity vs CPU Ollama `qwen3:4b-q4_K_M` (`temperature=0.0, seed=42`, `/no_think`)

| Task ID | Category | Prompt Tokens (`e75` / Ollama) | Expected | Grayskull `e75` (`bfp8`) | Live Ollama (`CPU`) | Match? |
|---|---|---:|---|---|---|:---:|
| `r6_eaddrinuse` | CLAR-R6 systems diagnostic | `90 / 90` | `PORT_ALREADY_BOUND` | `PORT_ALREADY_BOUND` | `PORT_ALREADY_BOUND` | **100%** |
| `r6_oom_l1` | CLAR-R6 hardware diagnostic | `100 / 100` | `TILE_CHUNKING` | `TILE_CHUNKING` | `TILE_CHUNKING` | **100%** |
| `r6_sql_injection` | CLAR-R6 security classification | `79 / 79` | `PARAMETERIZED_QUERY` | `PARAMETERIZED_QUERY` | `PARAMETERIZED_QUERY` | **100%** |
| `r6_causal_confounder` | CLAR-R6 causal reasoning | `86 / 86` | `YES_CONDITION_ON_Z` | `YES_CONDITION_ON_Z` | `YES_CONDITION_ON_Z` | **100%** |
| `math_arithmetic` | Arithmetic (`17 * 23`) | `42 / 42` | `391` | `391` | `391` | **100%** |
| `python_complexity` | Algorithms (dict lookup) | `56 / 56` | `O(1)` | `O(1)` | `O(1)` | **100%** |

- **Behavioral Agreement Rate:** **`6 / 6 (100.0%)`**
- **Exact Prompt Token Accounting Match (`prompt_eval_count`):** **`6 / 6 (100.0%)`**

---

## 3. Throughput & Latency Scaling

![Throughput and Latency Scaling](diagrams/throughput_and_latency.png)

### 3.1 Prompt Prefill Throughput (Native Grayskull Causal GQA SDPA)

| Prompt Length | `qwen3:4b-q4_K_M` (`bfp8`) | `qwen3:4b-q4_K_M` (`bfp4_mlp`) | `qwen3:0.6b` (`bfp8`) | Speedup vs CPU Ollama (`30.1 tok/s`) |
|---|---:|---:|---:|---:|
| `S = 32` | `212.86 ms` (`150.3 tok/s`) | `212.23 ms` (`150.8 tok/s`) | `62.77 ms` (`509.8 tok/s`) | **5.0×** |
| `S = 128` | `254.04 ms` (`503.9 tok/s`) | `246.99 ms` (`518.3 tok/s`) | `90.81 ms` (`1,409.6 tok/s`) | **16.7×** |
| `S = 256` | `309.87 ms` (`826.2 tok/s`) | `309.55 ms` (`827.0 tok/s`) | `125.71 ms` (`2,036.4 tok/s`) | **27.4×** |

### 3.2 Decode Throughput Scaling (`B=1, 8, 16, 32`)

| Batch Size | `qwen3:4b-q4_K_M` (`bfp8`) Step / Per-User / Agg | `qwen3:4b-q4_K_M` (`bfp4_mlp`) Step / Per-User / Agg | `qwen3:0.6b` (`bfp8`) Step / Per-User / Agg | Speedup vs CPU Ollama (`5.37 tok/s`) |
|---|---:|---:|---:|---:|
| `B=1` (dedicated) | `225.3 ms` / `4.44` / `4.44 tok/s` | `220.1 ms` / `4.54` / `4.54 tok/s` | `91.2 ms` / `10.96` / `10.96 tok/s` | `0.83×` |
| `B=1` (batched engine) | `275.1 ms` / `3.64` / `3.64 tok/s` | `277.6 ms` / `3.60` / `3.60 tok/s` | `157.1 ms` / `6.37` / `6.37 tok/s` | `0.68×` |
| **`B=8`** | `280.8 ms` / `3.56` / **`28.49 tok/s`** | `280.8 ms` / `3.56` / `28.49 tok/s` | `151.9 ms` / `6.58` / `52.66 tok/s` | **5.3×** |
| **`B=16`** | `285.9 ms` / `3.50` / **`55.96 tok/s`** | `272.9 ms` / `3.66` / `58.64 tok/s` | `132.1 ms` / `7.57` / `121.15 tok/s` | **10.4×** |
| **`B=32`** | `287.5 ms` / `3.48` / **`111.31 tok/s`** | `289.9 ms` / `3.45` / `110.39 tok/s` | `152.8 ms` / `6.55` / **`209.46 tok/s`** | **20.7×** |

### Honest Architectural Bottleneck Analysis
1. **Why `B=1` is `4.44 tok/s` while `B=32` scales almost linearly to `111.31 tok/s`:**
   - Every tiled matmul on Grayskull operates on `32×32` tiles, so a single decode token (`[1, 1, 1, 2560]`) pads to `[1, 1, 32, 2560]` — doing the **exact same compute and DRAM weight reads** as `B=32` concurrent users!
   - Furthermore, Python-level `ttnn` dispatch across 36 layers (~540 kernel launches per step) contributes ~170–190 ms/step of host dispatch latency, which is why `bfp4_mlp` (halving MLP DRAM traffic) only moves `B=1` latency from `225.3 ms` to `220.1 ms` and leaves `B=32` nearly unchanged (`287.5 ms` vs `289.9 ms`).
   - **Implication:** For single-user interactive chat, `e75` is ~4.4 tok/s (comparable to 8-thread CPU Ollama at 5.4 tok/s while freeing 100% of host CPU cores). For **evaluation harnesses and batch sweeps (`/api/chat_batch` with `B=16..32`)**, `e75` delivers **10×–21× higher throughput** than CPU Ollama!

---

## 4. DRAM Allocation & Live Power / Energy Telemetry (`tt-smi`)

![Power and Energy Efficiency](diagrams/power_and_energy.png)

### 4.1 Exact Device DRAM Breakdown (8.0 GB Capacity)

| Configuration | Attention | MLP | LM Head (4×) | Norms + RoPE | BF16 KV Cache | Total DRAM | Free Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3:0.6b` (`bfp8`, `B=1, ctx=1024`) | 178.5 MB | 267.8 MB | 157.7 MB | 4.5 MB | 112.0 MB | **0.704 GB** | 7.296 GB |
| `qwen3:0.6b` (`bfp8`, `B=32, ctx=512`) | 178.5 MB | 267.8 MB | 157.7 MB | 4.3 MB | 1,792.0 MB | **2.344 GB** | 5.656 GB |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=1, ctx=1024`) | 956.3 MB | 2,725.3 MB | 394.1 MB | 12.5 MB | 144.0 MB | **4.133 GB** | 3.867 GB |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=32, ctx=512`) | 956.3 MB | 2,725.3 MB | 394.1 MB | 12.2 MB | 2,304.0 MB | **6.242 GB** | 1.758 GB |
| `qwen3:4b-q4_K_M` (`bfp4_mlp`, `B=32, ctx=512`) | 956.3 MB | 1,442.8 MB | 394.1 MB | 12.2 MB | 2,304.0 MB | **4.990 GB** | 3.010 GB |

### 4.2 Live `tt-smi` Power, Thermals & Energy Efficiency

- **Cold boot / deep idle (`250 MHz` AICLK):** `9.0–19.0 W`, `0.74 V`, `12–24 A`, `35.6–48.3 °C`.
- **Active sustained inference (`1000 MHz` AICLK, `0.76 V`, `47–48 A`):**
  - `qwen3:4b-q4_K_M` (`bfp8`, `B=1`): **`37.0 W`** mean/peak, `55.9 °C` ASIC → `8.336 J/tok`, `0.120 tok/s/W`.
  - `qwen3:4b-q4_K_M` (`bfp8`, **`B=32`**): **`37.0 W`** mean/peak, `55.9 °C` ASIC → **`0.332 J/tok`**, **`3.008 tok/s/W`** (**25× more energy-efficient** than `B=1` and ~40× lower J/tok than host CPU Ollama!).
  - `qwen3:0.6b` (`bfp8`, **`B=32`**): **`36.0–37.0 W`**, `55.4 °C` ASIC → **`0.172 J/tok`**, **`5.818 tok/s/W`**.
  - All runs remained **19 W below the 56 W TDP limit** and **~19 °C below the 75 °C thermal throttle threshold**.

---

## 5. Long-Context (`1K–40K`) Scaling, Tiered Host-RAM KV Offload & Live Needle-in-a-Haystack

All long-context numbers below are verbatim empirical outputs captured on live Grayskull `e75` (`device_id=1`, `qwen3:4b-q4_K_M`, `bfp8`, `chunk_size=256`, `hot_window=4096`, `page_size=512`, `host_avx512`) and persisted in [`results/e75_qwen3_long_context_benchmark.json`](results/e75_qwen3_long_context_benchmark.json). See [`LONG-CONTEXT-OFFLOAD.md`](LONG-CONTEXT-OFFLOAD.md) for architectural details.

![Long-Context Throughput and Backend Shootout](diagrams/long_context_scaling.png)

![Long-Context Memory Footprint and Live NIAH Grid](diagrams/long_context_memory_and_niah.png)

### 5.1 Mathematical Exactness & Parity Verification

| Verification Check | Setup | Logits / Output PCC | Max Abs Err | Top-1 / Greedy Parity |
|---|---|---:|---:|:---:|
| CPU Chunked Causal (`C=256`) vs Monolithic FP32 | `S=1,050`, `32Q/8KV` | **`1.000000`** | `1.79e-6` | Exact |
| CPU Hybrid BF16 Host-RAM (`3K` cold + `1K` hot) vs FP32 | `S=4,096`, `page=512` | **`0.999986`** | `5.56e-4` | Exact |
| Live `e75` `qwen3:0.6b` Chunked vs PyTorch FP32 | `S=422` (NIAH `748291`) | `0.954190` | — | `Top-1 = True`, exact `748291` |
| Live `e75` `qwen3:0.6b` `host_ram` vs `on_device` | `256` cold + `166` hot | **`0.999999`** | **`0.0`** | **`100%` match**, exact `748291` |
| Live `e75` `qwen3:4b` Chunked vs PyTorch FP32 | `S=422` (NIAH `583920`) | `0.921195` | — | `Top-1 = True`, exact `583920` |
| Live `e75` `qwen3:4b` `host_ram` vs `on_device` | `256` cold + `166` hot | **`0.999998`** | **`0.0`** | **`100%` match**, exact `583920` |

### 5.2 Cold-KV Attention Backend Shootout (`host_avx512` vs `pcie_stream`)

Evaluated on live `e75` (`qwen3:4b-q4_K_M`, `bfp8`, `hot_window=4096`, `page_size=512`):

| Total Context | Cold Host-RAM Tokens | Cold KV Size | `host_avx512` Decode | `pcie_stream` Decode | Speedup | Logits PCC | Top-1 Agree |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| `8,192` | `4,096` (`8` pages) | `0.56 GB` | **`1,280.3 ms/tok` (`0.78 tok/s`)** | `2,568.2 ms/tok` (`0.39 tok/s`) | **`2.01×`** | `0.996827` | **Yes** |
| **`32,768`** | **`28,672` (`56` pages)** | **`3.94 GB`** | **`1,903.4 ms/tok` (`0.53 tok/s`)** | `11,360.5 ms/tok` (`0.09 tok/s`) | **`5.97×`** | **`0.996861`** | **Yes** |

### 5.3 Context Scaling & Power Telemetry (`qwen3:4b-q4_K_M`, `bfp8`, `1K–40K` + `B=4 4K`)

| Context (`S_max`) | KV Mode | Prefill Latency / Speed | Decode Latency / Speed | `e75` DRAM (of `8.0 GB`) | Host RAM KV | Power Mean / Peak (`tt-smi`) | ASIC Temp |
|---:|---|---:|---:|---:|---:|---:|---:|
| `1,024` | `on_device` (`B=1`) | `953 ms` (**`1,049.0 tok/s`**) | `515 ms` (`1.94 tok/s`) | `4.18 GB` | `0.00 GB` | `38.6 W` / `46.0 W` | `58.1 °C` |
| `2,048` | `on_device` (`B=1`) | `1,954 ms` (**`1,036.0 tok/s`**) | `635 ms` (`1.57 tok/s`) | `4.32 GB` | `0.00 GB` | `39.3 W` / `48.0 W` | `58.3 °C` |
| `4,096` | `on_device` (`B=1`) | `4,208 ms` (**`967.7 tok/s`**) | `1,093 ms` (`0.92 tok/s`) | `4.60 GB` | `0.00 GB` | `39.8 W` / `49.0 W` | `58.7 °C` |
| `8,192` | `on_device` (`B=1`) | `9,679 ms` (**`843.9 tok/s`**) | `2,006 ms` (`0.50 tok/s`) | `5.16 GB` | `0.00 GB` | `40.6 W` / `50.0 W` | `59.7 °C` |
| `16,384` | `on_device` (`B=1`) | `24,547 ms` (**`666.5 tok/s`**) | `3,836 ms` (`0.26 tok/s`) | `6.29 GB` (`1.72 GB` free) | `0.00 GB` | `42.1 W` / `51.0 W` | `61.9 °C` |
| **`16,384`** | **`host_ram` (`4K` hot + `12K` cold)** | `37,143 ms` (`440.5 tok/s`) | **`1,487 ms` (`0.67 tok/s` — `2.58×` faster!)** | **`4.61 GB`** (`3.39 GB` free) | `1.69 GB` | `44.3 W` / `52.0 W` | `63.5 °C` |
| **`32,768`** | **`host_ram` (`4K` hot + `28K` cold)** | `96,028 ms` (`341.0 tok/s`) | **`1,898 ms` (`0.53 tok/s`)** | **`4.61 GB`** (`3.39 GB` free) | `3.94 GB` | `46.6 W` / `53.0 W` | `65.0 °C` |
| **`40,960`** | **`host_ram` (`4K` hot + `36K` cold)** | `133,075 ms` (`306.9 tok/s`) | **`2,116 ms` (`0.47 tok/s`)** | **`4.61 GB`** (`3.39 GB` free) | `5.06 GB` | `48.8 W` / `56.0 W` | `68.0 °C` |
| `4,096` (`B=4`) | `on_device` (batched) | `4,295 ms` (**`953.6 tok/s`**) | `1,428 ms/step` (**`2.80 agg tok/s`**) | `6.38 GB` (`1.62 GB` free) | `0.00 GB` | — | — |

### 5.4 Live Needle-in-a-Haystack (NIAH) Exact Passkey Retrieval (`qwen3:4b-q4_K_M`, `bfp8`)

| Context Length | KV Mode | Start (`10%` depth) | Middle (`50%` depth) | End (`90%` depth) | Score |
|---:|---|:---:|:---:|:---:|:---:|
| `2,048` | `on_device` | **PASS** | **PASS** | **PASS** | **`3 / 3`** |
| `4,096` | `on_device` | **PASS** | **PASS** | **PASS** | **`3 / 3`** |
| `8,192` | `on_device` | **PASS** | **PASS** | **PASS** | **`3 / 3`** |
| `16,384` | `on_device` | **PASS** | **PASS** | **PASS** | **`3 / 3`** |
| `32,768` | `host_ram` (`4K` hot + `28K` cold) | **PASS** *(cold RAM)* | **PASS** *(cold RAM)* | **PASS** *(hot `e75`)* | **`3 / 3`** |
| **`40,960`** | **`host_ram` (`4K` hot + `36K` cold)** | **PASS** *(`15%` depth, cold RAM, `914268`)* | — | — | **`1 / 1`** |
| **`4,096` (`B=4`)** | `on_device` (4 concurrent users) | — | — | — | **`4 / 4`** |
| **Total** | | | | | **`16 / 16` single + `4 / 4` batched (`100.0%`)** |
