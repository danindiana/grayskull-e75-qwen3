<p align="center">
  <img src="diagrams/logo.png" alt="grayskull-e75-qwen3 — Native ttnn Qwen3-4B Inference on Tenstorrent Grayskull e75" width="100%" />
</p>

# `grayskull-e75-qwen3` — Native `ttnn` Qwen3 Inference Engine for Tenstorrent Grayskull `e75`

[![Version](https://img.shields.io/badge/version-0.3.0-blue.svg)](VERSION)
[![Hardware](https://img.shields.io/badge/Tenstorrent-Grayskull%20e75%20(88%20cores)-orange.svg)](BENCHMARKS.md)
[![tt-metal](https://img.shields.io/badge/tt--metal-v0.55.0-brightgreen.svg)](TROUBLESHOOTING.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey.svg)](LICENSE)
[![Parity](https://img.shields.io/badge/Ollama%20Behavioral%20Parity-6%2F6%20(100%25)-success.svg)](BENCHMARKS.md)
[![NIAH](https://img.shields.io/badge/Live%20NIAH%202K--40K-16%2F16%20(100%25)-brightgreen.svg)](LONG-CONTEXT-OFFLOAD.md)

A self-contained, standalone native `ttnn` inference engine running **`qwen3:4b-q4_K_M`** (36 layers, 4.0B params) and **`qwen3:0.6b`** (28 layers) directly on a **Tenstorrent Grayskull `e75`** PCIe accelerator (`device_id=1`, `11×8 = 88` Tensix worker cores, `1000 MHz`, `8 GB` LPDDR4X-3200 DRAM, `56 W` TDP) using `tt-metal v0.55.0` — now supporting **`4K–16K` native on-device context** and **`32K–40K` full native Qwen3 context** via tiered Host-RAM ("system VRAM") paged KV-cache offloading.

**Standalone Native `ttnn` Serving (No Ollama Runtime Required):** `e75_server.py` runs as an independent, drop-in **OpenAI-compatible HTTP server (`POST /v1/chat/completions`, `GET /v1/models`)** on `127.0.0.1:11435`, with optional Ollama-compatible endpoints (`/api/chat`, `/api/chat_batch`, `/api/tags`) also exposed for legacy clients. Local GGUF v3 files (or HuggingFace `safetensors`/`bf16` weights converted cleanly on disk) are used strictly as an offline weight source — **the Ollama daemon does not need to be installed or running**.

> **Also in this repo — DeepSeek-R1-Distill-Qwen-7B (`deepseek-r1-7b/`):** See [`deepseek-r1-7b/README.md`](deepseek-r1-7b/README.md) for the companion native Grayskull `e75` engine running **`deepseek-r1:7b-qwen-distill-q8_0`** (`7.62B` params, `4.36 GiB` `bfp4_mlp` weights, `56 KiB/tok` KV cache, `16K–32K` native DRAM / `64K` Host-RAM offload, **`95.35 aggregate tok/s`** at `B=32` / `37.0 W`, standalone OpenAI + Ollama server on port `11436`).

---

## Headline Measured Results (`qwen3:4b-q4_K_M`, `bfp8`, Grayskull `e75`)

- **Fits comfortably in 8 GB DRAM with full `bfloat8_b` weights:** `4.13 GB` (`B=1, ctx=1024`, `3.87 GB` free) / `6.24 GB` (`B=32, ctx=512`, `1.76 GB` free).
- **100% Behavioral & Token-Accounting Parity vs Live CPU Ollama:** `6/6` exact diagnostic answers and `6/6` exact `prompt_eval_count` matches (`0` token discrepancy), with **`0.9959` mean layer PCC** across all 36 layers and **`1.000` Top-5 overlap** vs PyTorch FP32 reference.
- **27.4× Faster Prefill & 20.7× Faster Batched Decode vs 8-Thread CPU Ollama:**
  - **Prefill (`S=256`):** **`826.2 tok/s`** (`309.9 ms`) vs `30.1 tok/s` CPU Ollama.
  - **Batched Decode (`B=32`):** **`111.31 aggregate tok/s`** (`287.5 ms/step`, `3.48 tok/s/user`) vs `5.37 tok/s` CPU Ollama.
  - **`qwen3:0.6b` (`B=32`):** **`209.46 aggregate tok/s`** decode and **`2,036.4 tok/s`** prefill (`S=256`).
- **37.0 W Loaded Board Power (`tt-smi`):** `55.9 °C` ASIC temperature (`19 W` below 56 W TDP) → **`0.332 J/tok`** and **`3.01 tok/s/W`** at `B=32`.
- **Full Long-Context (`4K–16K` Native DRAM + `32K–40K` Host-RAM Paged KV Offload):**
  - **Chunked FlashAttention-2 Prefill (`C=256`, RoPE extended to `40,960` tokens):** Sustains **`967.7 tok/s` at `4K`**, **`843.9 tok/s` at `8K`**, **`666.5 tok/s` at `16K`** natively on `e75` (`6.29 GB / 8.0 GB` DRAM), and **`341.0 tok/s` at `32K`** / **`306.9 tok/s` at `40K`** via Host-RAM paged KV offloading (keeping `e75` DRAM flat at **`4.61 GB`** + `3.94–5.06 GB` Host DDR5 RAM).
  - **100% Live Needle-in-a-Haystack Retrieval:** **`15 / 15 (100.0%)`** exact 6-digit passkey retrieval across `2K, 4K, 8K, 16K, 32K × {start 10%, middle 50%, end 90%}` plus **`PASS` at `40K`** (`40,836` prompt tokens, needle in cold Host RAM) and **`4 / 4 (100%)`** concurrent batched retrieval at `B=4, ctx=4,096`.
  - **Exact Online-Softmax Hybrid Decode (`host_avx512` vs `pcie_stream`):** Keeping cold `bf16` KV pages in host DDR5 RAM (`~55–65 GB/s`) and fusing exact `(m, l, O)` LSE statistics with the `4,096`-token on-device hot window is **`5.97×` faster** than streaming cold pages over PCIe Gen3 x4 at `32K` (`1,903 ms/tok` vs `11,361 ms/tok`, `PCC = 0.9969`, `100%` greedy parity) — and **`2.58×` faster** than on-device `16K` decode (`1,487 ms/tok` vs `3,836 ms/tok`)! See [`LONG-CONTEXT-OFFLOAD.md`](LONG-CONTEXT-OFFLOAD.md).

---

## Companion Engine: DeepSeek-R1-Distill-Qwen-7B (`deepseek-r1-7b/`)

| Model Engine | Weights on `e75` | KV Footprint | Native `e75` Context | Host-RAM Offload | Prefill / `B=32` Decode | Default Port | Docs |
|---|---:|---:|---:|---:|---:|---:|---|
| **`qwen3:4b-q4_K_M`** (`bfp8`, root) | `3.98 GiB` | `144 KiB/tok` | `4K–16K` (`B=1`), `4K` (`B=4`) | **`32K–40K`** | `1,049` / **`111.31 tok/s`** | `11435` | [`LONG-CONTEXT-OFFLOAD.md`](LONG-CONTEXT-OFFLOAD.md) |
| **`qwen3:0.6b`** (`bfp8`, root) | `0.55 GiB` | `112 KiB/tok` | `4K–32K` (`B=1`) | `40K` | `2,036` / **`209.46 tok/s`** | `11435` | [`BENCHMARKS.md`](BENCHMARKS.md) |
| **`deepseek-r1:7b-qwen-distill-q8_0`** (`bfp4_mlp`, `deepseek-r1-7b/`) | `4.36 GiB` | **`56 KiB/tok`** (`2.57×` smaller) | **`16K–32K`** (`B=1`) | **`32K–64K`** | `670.6` / **`95.35 tok/s`** | `11436` | [`deepseek-r1-7b/README.md`](deepseek-r1-7b/README.md) |

---

## Architecture & DRAM Layout

![Grayskull e75 Qwen3 Architecture and DRAM Layout](diagrams/e75_qwen3_architecture.png)

### Native Grayskull `e75` Op Mapping (`tt-metal v0.55.0`)
Every dimension in Qwen3-0.6B (`1024`, `2048`, `3072`, `128`, `151936`) and Qwen3-4B (`2560`, `4096`, `9728`, `128`, `151936`) is an **exact multiple of 32** — zero tile-padding waste across all weight matrices!

| Qwen3 Component | Native `ttnn` Kernel on Grayskull `e75` | Weight / Cache Dtype | Verified Fidelity |
|---|---|---|---|
| Input Token Embedding | Host `bfloat16` lookup (saves `778 MB` e75 DRAM) | Host `bf16` → Device `bf16` | `PCC = 0.999999` |
| Pre-Attn & Post-Attn RMSNorm | `ttnn.rms_norm` | `bfloat16` | Native Grayskull |
| Fused QKV Projection | `ttnn.matmul` (`HiFi2` / `HiFi4`) + `nlp_create_qkv_heads` | `bfloat8_b` (`TILE_LAYOUT`) | `PCC = 1.000` head split |
| **Qwen3 Per-Head QK-Norm** | `ttnn.rms_norm` on `[1, n_q/n_kv, M, 128]` **before RoPE** | `bfloat16` | Native Grayskull |
| Rotary Position Embedding | `ttnn.experimental.rotary_embedding` (`theta=1e6`) | `bfloat16` | `PCC = 0.999999` |
| Persistent KV Cache | `ttnn.experimental.paged_fill_cache` + `ttnn.update_cache` + `HostColdPageStore` (`auto` offload `>16K`) | **`bfloat16`** (required by GS `#12931`) | `PCC = 0.999998` (`host_ram` vs `on_device`) |
| Prefill Attention (GQA 32Q/8KV) | `ttnn.transformer.chunked_scaled_dot_product_attention` (`C=256`, `exp_approx_mode=False`, FlashAttention-2) | `bfloat16` | `16/16` live NIAH (`2K–40K`) |
| Decode Attention (`B=1..32` & Paged) | `group_attn_matmul` (`B=2..32`), `matmul` (`B=1`), on-device online-softmax + AVX-512 Host-RAM LSE merge (`host_ram`) | `bfloat16` | `PCC = 0.999986` vs FP32 |
| Output Projection + Residual | `nlp_concat_heads` → `ttnn.matmul` → `ttnn.add` | `bfloat8_b` | Native Grayskull |
| SwiGLU MLP | `matmul(W_gate, activation="silu") * matmul(W_up)` → `matmul(W_down)` | `bfloat8_b` (or `bfloat4_b` via `bfp4_mlp`) | `PCC = 0.999291` |
| Final RMSNorm + LM Head | `ttnn.rms_norm` + **4-chunk `ttnn.matmul`** (`4 × 37,984 = 151,936`) | `bfloat8_b` | `1.000` Top-5 overlap |

---

## Quick Install

### One-Line Preflight & Install
```bash
curl -fsSL https://raw.githubusercontent.com/danindiana/grayskull-e75-qwen3/main/install.sh | bash
```

### Manual Setup (Inside Existing `tt-metal v0.55.0` Grayskull Environment)
```bash
git clone https://github.com/danindiana/grayskull-e75-qwen3.git
cd grayskull-e75-qwen3
bash install.sh --skip-clone

# Activate your Grayskull tt-metal v0.55.0 environment
source /path/to/tenstorrent-grayskull-build-env/env.sh
```

> **Hardware Prerequisites (Pinned — Do NOT Upgrade on Grayskull):**
> - Tenstorrent Grayskull `e75` (`/dev/tenstorrent/1`, `11×8 = 88` cores, `8 GB` DRAM)
> - `tt-kmd 1.33` (Grayskull support was dropped in `tt-kmd >= 2.2.0`)
> - Firmware bundle `fw_pack-80.17.0.0.fwbundle` (ARC `1.7.0.0`)
> - `tt-metal v0.55.0` built with `ARCH_NAME=grayskull`
> - At least `2× 1 GB` hugepages (`4× 1 GB` recommended for dual-card `e150 + e75` hosts)
> - Local GGUF v3 weights (e.g. from local cache/Ollama blobs or direct HuggingFace GGUF / `safetensors`→`bf16` weights — **no Ollama runtime daemon required**)

---

## Usage

### 1. Run Direct CLI Inference on Grayskull `e75`
```bash
source ../env.sh

# Fast 0.6B bring-up (~2.4 s warm load from disk tile cache)
python3 qwen3_e75_ttnn.py \
  --model qwen3:0.6b --profile bfp8 --batch-size 1 --max-seq-len 512 \
  --cache-dir .tt_weight_cache --no-think \
  --prompt "The capital of France is"

# Full Qwen3-4B (q4_K_M -> bfp8) on Grayskull e75 — 8K native DRAM context
python3 qwen3_e75_ttnn.py \
  --model qwen3:4b-q4_K_M --profile bfp8 --batch-size 1 --max-seq-len 8192 \
  --kv-offload auto --cache-dir .tt_weight_cache --no-think \
  --prompt "What is 2 + 2? Answer in one word."

# Full 32K–40K native Qwen3 context via Host-RAM ("system VRAM") paged KV offload
python3 qwen3_e75_ttnn.py \
  --model qwen3:4b-q4_K_M --profile bfp8 --batch-size 1 --max-seq-len 32768 \
  --kv-offload auto --cold-backend host_avx512 --hot-window 4096 \
  --cache-dir .tt_weight_cache --no-think \
  --prompt "Summarize the key findings..."
```

### 2. Start the Standalone Native `ttnn` HTTP Server (`127.0.0.1:11435`)
Exposes **first-class OpenAI-compatible endpoints** (`POST /v1/chat/completions`, `GET /v1/models`) plus optional Ollama-compatible endpoints (`/api/chat`, `/api/chat_batch`, `/api/tags`, `/health`) — zero Ollama runtime required. Defaults to `--max-seq-len 8192 --kv-offload auto` (pass `--max-seq-len 32768` for automatic Host-RAM paged KV offloading, or `--batch-size 32 --max-seq-len 512` for maximum `111.3 tok/s` batch throughput). Port `11435` is strictly separated from `11434`.
```bash
source ../env.sh

# Standalone long-context server (8K native DRAM, or pass --max-seq-len 32768 for Host-RAM offload)
python3 e75_server.py \
  --host 127.0.0.1 --port 11435 \
  --model qwen3:4b-q4_K_M --profile bfp8 \
  --batch-size 1 --max-seq-len 8192 --kv-offload auto \
  --cache-dir .tt_weight_cache
```

**First-Class OpenAI-Compatible Request (`POST /v1/chat/completions`):**
```bash
curl -s http://127.0.0.1:11435/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3:4b-q4_K_M",
  "temperature": 0.0,
  "max_tokens": 32,
  "messages": [
    {"role": "user", "content": "/no_think\nWhat is 17 * 23? Respond with ONLY the integer."}
  ]
}' | python3 -m json.tool
```

**Optional Ollama-Compatible Single Request (`/api/chat`):**
```bash
curl -s http://127.0.0.1:11435/api/chat -H "Content-Type: application/json" -d '{
  "model": "qwen3:4b-q4_K_M",
  "stream": false,
  "options": {"temperature": 0.0, "seed": 42, "num_predict": 32},
  "messages": [
    {"role": "user", "content": "/no_think\nWhat is 17 * 23? Respond with ONLY the integer."}
  ]
}' | python3 -m json.tool
```

**Batched Request (`/api/chat_batch` — exploits 32-user `group_attn_matmul` at `111.3 tok/s`):**
```bash
curl -s http://127.0.0.1:11435/api/chat_batch -H "Content-Type: application/json" -d '{
  "options": {"temperature": 0.0, "seed": 42, "num_predict": 24},
  "requests": [
    {"messages": [{"role": "user", "content": "/no_think\nWhat is 17 * 23?"}]},
    {"messages": [{"role": "user", "content": "/no_think\nAverage lookup complexity of a Python dict: O(1) or O(N)?"}]}
  ]
}' | python3 -m json.tool
```

### 3. Run Benchmarks, Regenerate Diagrams & Execute Tests
```bash
source ../env.sh

# Full parity + throughput + live tt-smi power benchmark -> results/e75_qwen3_benchmark.json
python3 benchmark_e75_qwen3.py

# Full long-context (1K-40K) + Host-RAM KV offload + live 2K-40K NIAH benchmark -> results/e75_qwen3_long_context_benchmark.json
python3 -u benchmark_long_context.py

# Regenerate all high-DPI (300 DPI) matplotlib diagrams -> diagrams/*.png
python3 generate_diagrams.py
python3 benchmark_long_context.py --plot-only

# Run full unit + HTTP + OpenAI + live Grayskull e75 pytest suite (17 tests)
pytest -v tests/
```

---

## Empirical Performance, Long-Context Offload, Parity & Power Diagrams

![Long-Context Architecture & Host-RAM KV Offload](diagrams/e75_long_context_offload.png)

| Throughput & Latency (`B=1..32` vs CPU Ollama) | Layer-by-Layer PCC & Behavioral Parity |
|---|---|
| ![Throughput and Latency](diagrams/throughput_and_latency.png) | ![Layer PCC and Parity](diagrams/layer_pcc_and_parity.png) |

| Long-Context Scaling (`1K–40K`) & Cold Backend Shootout | Memory Footprint & Live `2K–40K` NIAH (`16/16 = 100%`) |
|---|---|
| ![Long Context Scaling](diagrams/long_context_scaling.png) | ![Long Context Memory and NIAH](diagrams/long_context_memory_and_niah.png) |

![Power and Energy Telemetry](diagrams/power_and_energy.png)

### Key Numbers Summary
| Model / Profile | DRAM (`B=32, ctx=512`) | Logits PCC (36L/28L) | Prefill `S=256` | Decode `B=1` | Decode `B=32` (Agg) | Loaded Power | Energy (`B=32`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`qwen3:4b-q4_K_M` (`bfp8`)** | `6.24 GB` | **`0.9630`** (`100%` Top-5) | **`826.2 tok/s`** | `4.44 tok/s` | **`111.31 tok/s`** | `37.0 W` | **`0.332 J/tok`** |
| `qwen3:4b-q4_K_M` (`bfp4_mlp`) | `4.99 GB` | `0.9325` (`80%` Top-5) | `827.0 tok/s` | `4.54 tok/s` | `110.39 tok/s` | `37.0 W` | `0.335 J/tok` |
| `qwen3:0.6b` (`bfp8`) | `2.34 GB` | **`0.9838`** | **`2,036.4 tok/s`** | `10.96 tok/s` | **`209.46 tok/s`** | `36.0 W` | **`0.172 J/tok`** |
| CPU Ollama (`4b-q4_K_M`, 8T) | Host RAM | Reference | `30.1 tok/s` | `5.37 tok/s` | — | ~65–88 W | ~12–16 J/tok |

---

## Honest Hardware Limitations & Caveats

1. **`B=1` Decode Is Host-Dispatch-Bound (~4.4 tok/s):** Python-level `ttnn` op dispatch across 36 layers (~540 kernels/step) caps `B=1` latency at `~225 ms/tok`. Batching (`B=8..32`) amortizes both host dispatch and weight DRAM reads across up to 32 concurrent users, scaling nearly linearly to **`111.31 tok/s`** (`20.7×` CPU Ollama).
2. **`scaled_dot_product_attention_decode` Does Not Compile on Grayskull `v0.55.0`:** Fails JIT compilation due to a `TILE_HEIGHT` macro collision in `tt_llk_grayskull/common/inc/ckernel_defs.h`. Handled cleanly via native `group_attn_matmul` (batched) and `ttnn.matmul` (`B=1`).
3. **KV Cache Must Be `bfloat16` (`tt-metal #12931`), Solved for Long Context via Chunked Prefill & Host-RAM Offload:** Grayskull's `update_cache` kernel forbids non-`bfloat16` cache tensors. For `qwen3:4b-q4_K_M` (`bfp8`, `144 KiB/tok`), native on-device DRAM fits **`4K–16K` at `B=1`** (`4.60–6.29 GB`), **`4K` at `B=4`** (`6.38 GB`), **`2K` at `B=8`**, and **`512` at `B=32`** (`6.24 GB`). Beyond `16K`, `--kv-offload auto` (or `host_ram`) seamlessly overflows cold `bf16` KV pages to Host DDR5 RAM up to **`40,960` tokens** (`4.61 GB` `e75` DRAM + `5.06 GB` Host RAM) with mathematically exact online-softmax LSE merging (`0.47–0.67 tok/s` decode, `100%` live NIAH accuracy). See [`LONG-CONTEXT-OFFLOAD.md`](LONG-CONTEXT-OFFLOAD.md).
4. **Cold Tilization Time (~3 min first run):** First-time conversion from GGUF to `bfloat8_b` `TILE_LAYOUT` is single-threaded on CPU. Use `--cache-dir .tt_weight_cache` so subsequent startups load pre-tilized `.bin` weights in `10.5–15.4 s`.
5. **Dual-Card UMD Isolation:** In `tt-metal v0.55.0`, `TT_METAL_VISIBLE_DEVICES=1` does **not** re-index `device_id=0` to `e75`. Always pass `--device-id 1` explicitly and serialize separate `tt-metal` processes (or isolate `/dev/tenstorrent/1` per container).

---

## Repository Structure & Documentation

- [`gguf_loader.py`](gguf_loader.py) — Local GGUF v3 mmap parser (optional Ollama manifest resolver), vectorized `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`F16`/`BF16`/`F32` dequantizer, Qwen3 BPE tokenizer, and PyTorch FP32 reference.
- [`paged_kv_offload.py`](paged_kv_offload.py) — `max_safe_ctx_e75()` auto-sizer, tiered `HostColdPageStore`, exact online-softmax LSE merger, and AVX-512 Host-RAM cold-KV attention backend.
- [`qwen3_e75_ttnn.py`](qwen3_e75_ttnn.py) — Native Grayskull `e75` (`device_id=1`) `ttnn` inference engine with `C=256` chunked FlashAttention-2 prefill, `40K` RoPE, tiered Host-RAM KV offloading, and disk tile caching.
- [`e75_server.py`](e75_server.py) — Standalone native `ttnn` HTTP server (`127.0.0.1:11435`) with first-class OpenAI `/v1/chat/completions` & `/v1/models` plus optional Ollama `/api/chat` & `/api/chat_batch`.
- [`benchmark_e75_qwen3.py`](benchmark_e75_qwen3.py) — End-to-end PCC, behavioral parity, batched throughput (`B=1..32`), and live `tt-smi` power benchmark suite.
- [`benchmark_long_context.py`](benchmark_long_context.py) — End-to-end `1K–40K` scaling, cold-KV backend shootout (`host_avx512` vs `pcie_stream`), live `2K–40K` Needle-in-a-Haystack suite, and 300 DPI plot generator.
- [`generate_diagrams.py`](generate_diagrams.py) — Reproducible 300 DPI matplotlib diagram generator reading `results/e75_qwen3_benchmark.json`.
- [`tests/test_e75_qwen3.py`](tests/test_e75_qwen3.py) & [`tests/test_long_context.py`](tests/test_long_context.py) — Full CPU exactness, OpenAI/Ollama HTTP schema, and live `e75` hardware parity & NIAH test suites (`pytest -v tests/`).
- [`LONG-CONTEXT-OFFLOAD.md`](LONG-CONTEXT-OFFLOAD.md) — Complete engineering report on chunked prefill, Host-RAM ("system VRAM") paged KV offloading (`1K–40K`), and live `16/16` NIAH verification.
- [`KV-CACHE-MEMORY-MATH.md`](KV-CACHE-MEMORY-MATH.md) — Exact `e75` 8 GB DRAM + Host DDR5 RAM KV-cache math, `max_safe_ctx_e75()` auto-sizing, and PCIe vs DDR5 bandwidth derivation.
- [`BENCHMARKS.md`](BENCHMARKS.md) — Full measured parity, batched throughput, long-context `1K–40K` scaling, DRAM, and power/energy report.
- [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) — Deployment troubleshooting for hugepages, UMD contention, Grayskull `v0.55.0` kernel/aliasing pitfalls, DRAM budgets, and driver/firmware pinning.
- [`FUTURE-TESTING-METHODOLOGY.md`](FUTURE-TESTING-METHODOLOGY.md) — CLAR Round 7+ adoption protocol (mandatory parity gates, Class A/B/C precision boundaries, UMD isolation, 4× 1G hugepages).
- [`deepseek-r1-7b/`](deepseek-r1-7b/README.md) — Companion native Grayskull `e75` engine for **`deepseek-r1:7b-qwen-distill-q8_0`** (`95.35 agg tok/s`, `16K–32K` native / `64K` Host-RAM, port `11436`).
- [`install.sh`](install.sh) — Safe, idempotent quick-install and hardware preflight script.
- [`CHANGELOG.md`](CHANGELOG.md), [`VERSION`](VERSION), [`LICENSE`](LICENSE) — Release metadata (Apache-2.0).
