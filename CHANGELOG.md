# Changelog

All notable changes to `grayskull-e75-qwen3` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-13

### Added
- **Long Working Context (`4K–16K` Native `e75` DRAM) & Tiered Host-RAM Paged KV Offloading (`32K–40K` Full Native Qwen3-4B Ceiling):**
  - New [`paged_kv_offload.py`](paged_kv_offload.py) implementing chunked FlashAttention-2 prefill (`C=256`), paged on-device hot KV ring (`hot_window_tokens=4096`), and cold Host-RAM ("system VRAM") paged KV store (`page_size=512`) with exact FP32 online-softmax LSE merge (`PCC = 0.999986` vs monolithic FP32).
  - Dual cold-attention backends (`host_avx512` default + `pcie_stream`): empirical shootout on live `e75` proved `host_avx512` is **`2.01×` faster at `8K`** and **`5.97×` faster at `32K`** (`0.53 tok/s` vs `0.09 tok/s`, `PCC = 0.996861`, `top1_agree = True`).
  - Automatic routing (`--kv-offload auto|on_device|host_ram`) based on exact `max_safe_ctx_e75()` memory math.
- **Live `e75` Verification & Needle-in-a-Haystack (`results/e75_qwen3_long_context_benchmark.json`):**
  - **`16 / 16 (100.0%)`** single-user exact passkey NIAH across `{2K, 4K, 8K, 16K, 32K} × {10%, 50%, 90%}` plus **`40K` (`40,836` tokens, `914268`)** + **`4 / 4 (100.0%)`** batched (`B=4, ctx=4,096`).
  - Native `e75` DRAM prefill: `1,049 tok/s` (`1K`), `968 tok/s` (`4K`), `844 tok/s` (`8K`), `667 tok/s` (`16K`, `6.29 GB / 8.0 GB` DRAM).
  - Tiered `host_ram` offload keeps `e75` DRAM flat at **`4.61 GB`** (`3.39 GB` free headroom): `16K` (`440.5 tok/s` prefill, **`0.67 tok/s` decode — `2.58×` faster decode than `16K on_device`!**), `32K` (`341.0 tok/s` prefill, `0.53 tok/s` decode, `3.94 GB` Host RAM), and `40K` (`306.9 tok/s` prefill, `0.47 tok/s` decode, `5.06 GB` Host RAM).
- **Standalone First-Class OpenAI-Compatible Serving (`e75_server.py`):**
  - Added `/v1/chat/completions` and `/v1/models` as first-class endpoints (no Ollama runtime required; Ollama `/api/chat` compatibility retained as optional shim), defaulting to `--max-seq-len 8192 --kv-offload auto`.
- **Comprehensive Docs, Diagrams & Tests:**
  - Added `LONG-CONTEXT-OFFLOAD.md`, `benchmark_long_context.py`, `tests/test_long_context.py` (`17/17` total `pytest` passing), and 3 new 300 DPI diagrams (`e75_long_context_offload.png`, `long_context_scaling.png`, `long_context_memory_and_niah.png`).
  - Updated `README.md`, `BENCHMARKS.md`, `KV-CACHE-MEMORY-MATH.md`, and `TROUBLESHOOTING.md`.

### Fixed
- Guarded `tt-metal v0.55.0` `ttnn.slice` full-shape zero-copy aliasing bug (`_safe_slice()`), `ttnn.fill_cache` 352-core limit (`paged_fill_cache`), `ttnn.max/sum(dim=0)` slowdown, `ttnn.div` width-broadcast failure, and SDPA approximation drift (`exp_approx_mode=False`).
- Padded multi-chunk final chunks to `c_pad=256` and added strict `max_seq_len` bounds guards in `generate()`.

## [0.2.0] - 2026-12-13

### Added
- **Native DeepSeek-R1-Distill-Qwen-7B (`deepseek-r1:7b-qwen-distill-q8_0`) under [`deepseek-r1-7b/`](deepseek-r1-7b/README.md):**
  - Full 28-layer native `ttnn` Qwen2 engine on Grayskull `e75` (`device_id=1`) with QKV-bias numeric-stable softmax / FP32 online-softmax LSE, chunked prefill, and Host-RAM paged KV offloading (`4K–64K` working windows at flat `4.45 GiB` `e75` DRAM).
  - Measured `670.62 tok/s` prefill (`19.3×` CPU), `3.30 tok/s` B=1 decode (`1.29×` CPU), and **`95.35 agg tok/s` B=32 decode (`37.2×` CPU)** at `37.0 W` (`0.388 J/tok`); `9/9` `pytest` passing and 5 empirical diagrams.

## [0.1.0] - 2026-12-13

### Added
- **Self-Contained Local GGUF v3 Loader (`gguf_loader.py`):**
  - Resolves local Ollama manifests and GGUF blobs (`/usr/share/ollama/.ollama/models/`) with zero internet downloads and zero external GGUF/tokenizer packages.
  - Vectorized NumPy dequantizers for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K`.
  - Pure-Python Qwen2/Qwen3 byte-level BPE tokenizer (`Qwen3GGUFTokenizer`) with exact special-token handling and Ollama-compatible chat template formatting.
  - Pure-PyTorch FP32 reference implementation (`Qwen3PyTorchReference`) with layer-by-layer trace hooks for PCC verification.
- **Native Tenstorrent Grayskull `e75` `ttnn` Engine (`qwen3_e75_ttnn.py`):**
  - 100% on-device Qwen3 transformer blocks on Grayskull `e75` (`device_id=1`, `11×8 = 88` worker cores, `1000 MHz`, `8 GB` DRAM) using `tt-metal v0.55.0`.
  - Full Qwen3 architecture: `ttnn.rms_norm`, fused contiguous QKV projection + `nlp_create_qkv_heads`, per-head **Qwen3 QK-Norm** before RoPE, `rotary_embedding`, persistent `bfloat16` KV cache (`fill_cache` / `update_cache`), native GQA causal SDPA prefill (`PCC = 0.9994`), native `group_attn_matmul` batched decode (`B=1..32`, `PCC = 0.9990`), SwiGLU MLP with fused `activation="silu"`, and 4-chunk LM head for 151,936 vocab.
  - Configurable weight precision profiles (`bfp8`, `bfp8_hifi4`, `bfp4_mlp`) and pre-tilized disk weight caching (`ttnn.dump_tensor` / `ttnn.load_tensor`, cutting `4B` warm load time from ~199 s to `10.5–15.4 s`).
  - Hardware safety guard verifying `11×8` (88-core) `e75` grid and clean deterministic device deallocation.
- **Verification, Parity & Telemetry Benchmark Suite (`benchmark_e75_qwen3.py`):**
  - Measured `qwen3:4b-q4_K_M` (`bfp8`) on `e75`: `0.9959` mean layer PCC across 36 layers, `0.9630` logits PCC, `1.000` top-5 overlap, **6/6 (100%) behavioral & prompt-token parity** vs live CPU Ollama, **`826.2 tok/s`** prefill (`S=256`), **`111.31 aggregate tok/s`** batched decode (`B=32`) at **`37.0 W`** (`0.332 J/tok`, `3.01 tok/s/W`).
  - Persists structured JSON to `results/e75_qwen3_benchmark.json`.
- **Ollama-Compatible HTTP Server (`e75_server.py`):**
  - Local HTTP bridge on `127.0.0.1:11435` (strictly refusing Ollama port `11434`) supporting `/api/chat`, `/api/chat_batch`, `/api/tags`, and `/health`.
- **Automated Test Suite (`tests/test_e75_qwen3.py`):**
  - 8 unit, dequantizer, tokenizer, HTTP schema, and live `e75` hardware parity/batching tests passing via `pytest`.
- **Publication Diagrams, Quick-Install & Documentation:**
  - `generate_diagrams.py` producing 4 high-DPI (300 DPI) empirical charts in `diagrams/`.
  - `install.sh` idempotent installer and preflight hardware verifier.
  - `README.md`, `BENCHMARKS.md`, `TROUBLESHOOTING.md`, `FUTURE-TESTING-METHODOLOGY.md`, `VERSION`, and `LICENSE` (Apache-2.0).
