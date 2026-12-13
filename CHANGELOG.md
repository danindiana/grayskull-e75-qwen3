# Changelog

All notable changes to `grayskull-e75-qwen3` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
