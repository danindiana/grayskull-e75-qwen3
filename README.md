<p align="center">
  <img src="diagrams/logo.png" alt="grayskull-e75-qwen3 — Native ttnn Qwen3-4B Inference on Tenstorrent Grayskull e75" width="100%" />
</p>

# `grayskull-e75-qwen3` — Native `ttnn` Qwen3 Inference Engine for Tenstorrent Grayskull `e75`

[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](VERSION)
[![Hardware](https://img.shields.io/badge/Tenstorrent-Grayskull%20e75%20(88%20cores)-orange.svg)](BENCHMARKS.md)
[![tt-metal](https://img.shields.io/badge/tt--metal-v0.55.0-brightgreen.svg)](TROUBLESHOOTING.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey.svg)](LICENSE)
[![Parity](https://img.shields.io/badge/Ollama%20Behavioral%20Parity-6%2F6%20(100%25)-success.svg)](BENCHMARKS.md)

A self-contained, zero-download native `ttnn` inference engine running **`qwen3:4b-q4_K_M`** (36 layers, 4.0B params) and **`qwen3:0.6b`** (28 layers) directly on a **Tenstorrent Grayskull `e75`** PCIe accelerator (`device_id=1`, `11×8 = 88` Tensix worker cores, `1000 MHz`, `8 GB` LPDDR4X-3200 DRAM, `56 W` TDP) using `tt-metal v0.55.0`.

Reads local Ollama GGUF v3 blobs directly from disk (no HuggingFace downloads, no external `gguf`/`transformers`/`tokenizers` dependencies), executes **100% of Qwen3's transformer layers natively on Grayskull Tensix cores**, and exposes a drop-in **Ollama-compatible HTTP server on `127.0.0.1:11435`** (`/api/chat` and high-throughput `/api/chat_batch`).

---

## Headline Measured Results (`qwen3:4b-q4_K_M`, `bfp8`, Grayskull `e75`)

- **Fits comfortably in 8 GB DRAM with full `bfloat8_b` weights:** `4.13 GB` (`B=1, ctx=1024`, `3.87 GB` free) / `6.24 GB` (`B=32, ctx=512`, `1.76 GB` free).
- **100% Behavioral & Token-Accounting Parity vs Live CPU Ollama:** `6/6` exact diagnostic answers and `6/6` exact `prompt_eval_count` matches (`0` token discrepancy), with **`0.9959` mean layer PCC** across all 36 layers and **`1.000` Top-5 overlap** vs PyTorch FP32 reference.
- **27.4× Faster Prefill & 20.7× Faster Batched Decode vs 8-Thread CPU Ollama:**
  - **Prefill (`S=256`):** **`826.2 tok/s`** (`309.9 ms`) vs `30.1 tok/s` CPU Ollama.
  - **Batched Decode (`B=32`):** **`111.31 aggregate tok/s`** (`287.5 ms/step`, `3.48 tok/s/user`) vs `5.37 tok/s` CPU Ollama.
  - **`qwen3:0.6b` (`B=32`):** **`209.46 aggregate tok/s`** decode and **`2,036.4 tok/s`** prefill (`S=256`).
- **37.0 W Loaded Board Power (`tt-smi`):** `55.9 °C` ASIC temperature (`19 W` below 56 W TDP) → **`0.332 J/tok`** and **`3.01 tok/s/W`** at `B=32`.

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
| Persistent KV Cache | `ttnn.fill_cache` / `ttnn.update_cache` | **`bfloat16`** (required by GS `#12931`) | Deterministic |
| Prefill Attention (GQA 32Q/8KV) | `ttnn.transformer.scaled_dot_product_attention(..., is_causal=True)` | `bfloat16` | `PCC = 0.999358` |
| Decode Attention (`B=1..32`) | `ttnn.experimental.group_attn_matmul` + `scale_mask_softmax_in_place` (`B=1`: `matmul`) | `bfloat16` | `PCC = 0.99903` |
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
> - Local Ollama GGUF models (`ollama pull qwen3:4b-q4_K_M` and/or `ollama pull qwen3:0.6b`)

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

# Full Qwen3-4B (q4_K_M -> bfp8) on Grayskull e75 (~10.5 s warm load)
python3 qwen3_e75_ttnn.py \
  --model qwen3:4b-q4_K_M --profile bfp8 --batch-size 1 --max-seq-len 1024 \
  --cache-dir .tt_weight_cache --no-think \
  --prompt "What is 2 + 2? Answer in one word."
```

### 2. Start the Ollama-Compatible Local Server (`127.0.0.1:11435`)
Port `11435` is strictly separated from host Ollama (`11434`, which `e75_server.py` refuses to bind).
```bash
source ../env.sh
python3 e75_server.py \
  --host 127.0.0.1 --port 11435 \
  --model qwen3:4b-q4_K_M --profile bfp8 \
  --batch-size 32 --max-seq-len 512 \
  --cache-dir .tt_weight_cache
```

**Single Request (`/api/chat` — exact Ollama schema):**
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

# Regenerate all 4 high-DPI (300 DPI) matplotlib diagrams -> diagrams/*.png
python3 generate_diagrams.py

# Run full unit + HTTP + live Grayskull e75 pytest suite (8 tests)
pytest -v tests/test_e75_qwen3.py
```

---

## Empirical Performance, Parity & Power Diagrams

| Throughput & Latency (`B=1..32` vs CPU Ollama) | Layer-by-Layer PCC & Behavioral Parity |
|---|---|
| ![Throughput and Latency](diagrams/throughput_and_latency.png) | ![Layer PCC and Parity](diagrams/layer_pcc_and_parity.png) |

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
3. **KV Cache Must Be `bfloat16` (`tt-metal #12931`):** Grayskull's `update_cache` kernel forbids non-`bfloat16` cache tensors due to non-deterministic datatype conversion. At `B=32`, this caps `bfp8` context length to `512` (`6.24 GB / 8.0 GB`); use `B=1` (`ctx=1024..2048`) or `bfp4_mlp` (`ctx=1024` at `B=32`, `7.24 GB`) for longer contexts.
4. **Cold Tilization Time (~3 min first run):** First-time conversion from GGUF to `bfloat8_b` `TILE_LAYOUT` is single-threaded on CPU. Use `--cache-dir .tt_weight_cache` so subsequent startups load pre-tilized `.bin` weights in `10.5–15.4 s`.
5. **Dual-Card UMD Isolation:** In `tt-metal v0.55.0`, `TT_METAL_VISIBLE_DEVICES=1` does **not** re-index `device_id=0` to `e75`. Always pass `--device-id 1` explicitly and serialize separate `tt-metal` processes (or isolate `/dev/tenstorrent/1` per container).

---

## Repository Structure & Documentation

- [`gguf_loader.py`](gguf_loader.py) — Local Ollama manifest resolver, mmap GGUF v3 parser, vectorized `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`F16`/`BF16`/`F32` dequantizer, Qwen3 BPE tokenizer, and PyTorch FP32 reference.
- [`qwen3_e75_ttnn.py`](qwen3_e75_ttnn.py) — Native Grayskull `e75` (`device_id=1`) `ttnn` inference engine with disk tile caching.
- [`e75_server.py`](e75_server.py) — Detachable Ollama-compatible HTTP server (`127.0.0.1:11435`) with `/api/chat` and `/api/chat_batch`.
- [`benchmark_e75_qwen3.py`](benchmark_e75_qwen3.py) — End-to-end PCC, Ollama behavioral parity, throughput, and live `tt-smi` power benchmark suite.
- [`generate_diagrams.py`](generate_diagrams.py) — Reproducible 300 DPI matplotlib diagram generator reading `results/e75_qwen3_benchmark.json`.
- [`tests/test_e75_qwen3.py`](tests/test_e75_qwen3.py) — Unit, HTTP schema, and live `e75` hardware parity tests (`pytest`).
- [`BENCHMARKS.md`](BENCHMARKS.md) — Full measured parity, throughput, DRAM, and power/energy report.
- [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) — Deployment troubleshooting for hugepages, UMD contention, Grayskull `v0.55.0` kernel limits, DRAM budgets, and driver/firmware pinning.
- [`FUTURE-TESTING-METHODOLOGY.md`](FUTURE-TESTING-METHODOLOGY.md) — CLAR Round 7+ adoption protocol (mandatory parity gates, Class A/B/C precision boundaries, UMD isolation, 4× 1G hugepages).
- [`install.sh`](install.sh) — Safe, idempotent quick-install and hardware preflight script.
- [`CHANGELOG.md`](CHANGELOG.md), [`VERSION`](VERSION), [`LICENSE`](LICENSE) — Release metadata (`v0.1.0`, Apache-2.0).
