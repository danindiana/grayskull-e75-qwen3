# Future Testing Methodology — Adopting Grayskull `e75` Local Inference in CLAR Round 7+

This document establishes the concrete engineering and scientific protocol for adopting native Tenstorrent Grayskull `e75` (`device_id=1`) inference (`qwen3:4b-q4_K_M` via `e75_server.py` on `127.0.0.1:11435`) inside CLAR Round 7+ causal evaluation harnesses — without compromising numerical rigor, exact token accounting, or dual-card hardware isolation.

---

## 1. Precision Class Taxonomy (Class A / B / C Boundaries)

Following CLAR Round 6's behavioral numerical fidelity framework (`CLAR-R6-07` / `H-R6-08` / `MUT-R6-20`), every computational stage in a CLAR Round 7+ pipeline is assigned to one of three immutable precision classes:

| Precision Class | Allowed Compute Substrate | Preregistered Tolerance (Immutable, `MUT-R6-20`) | Role in CLAR Round 7+ |
|---|---|---|---|
| **Class A (Exact / Audit)** | Host CPU `FP64` / exact integer arithmetic | `0.0%` disagreement (exact) | Verifiers, causal information ledger accounting (`prompt_eval_count`, `eval_count`), seed guards, statistical tests, bootstrap CIs, exact hash deduplication. **Never offloaded to `bfloat8_b`/`bfloat4_b`.** |
| **Class B (Selective Mixed-Precision)** | Grayskull `e75` `bfp8` + CPU `FP32`/`FP64` tie-breaker | Mean decision regret `<= 0.003` | Margin-sensitive rerankers, recipient selection near decision boundaries (rerank on host whenever top-1 minus top-2 logit margin `< 0.12`), and calibration probes. |
| **Class C (Approximate Bulk Inference)** | Grayskull `e75` `bfp8` (`HiFi2`) — **default** | Mean regret `<= 0.015`, Top-1-in-Top-5 recall `>= 0.95`, speedup `>= 1.50×` (achieved via batched `B=8..32` decode!) | Frozen recipient LLM inference (`qwen3:4b-q4_K_M`) over `/api/chat` and `/api/chat_batch`, bulk counterfactual prompt sweeps, and multi-seed validation/test evaluations. |

### Why `bfp8` Is Mandatory (and When `bfp4_mlp` Is Disallowed)
- **`bfp8` (`bfloat8_b`, 7-bit mantissa + shared exponent per 16 elements):** Preserves high layer-by-layer PCC across all 36 layers of `qwen3:4b-q4_K_M` and matches CPU Ollama / PyTorch FP32 reference on deterministic (`temperature=0.0, seed=42`) prompts. Approved for Class C recipient inference after passing the behavioral parity gate below.
- **`bfp4_mlp` (`bfloat4_b` MLP weights, 3-bit mantissa):** Useful for long-context (`ctx=1024`) exploratory sweeps and bandwidth stress testing, **but NOT approved for confirmation/test splits** unless a split-specific preregistered parity audit passes all behavioral gates below.

---

## 2. Mandatory Behavioral Parity Gates (Pre-Flight Certification)

Before switching any CLAR Round 7+ recipient harness from `http://127.0.0.1:11434` (CPU Ollama) to `http://127.0.0.1:11435` (`e75_server.py`), run `benchmark_e75_qwen3.py` and verify **all 5 mandatory gates** on the frozen validation calibration slice (never touch confirmation/test seeds during calibration):

1. **Tokenizer & Ledger Exactness (`MUT-R6-06` / `MUT-R6-07` / `MUT-R6-17`):**
   - `prompt_eval_count` from `e75_server.py` MUST match CPU Ollama `prompt_eval_count` on **100%** of calibration prompts (`0` token discrepancy).
   - Observable `<think>...</think>` tokens MUST be preserved verbatim in `message.content` so downstream reasoning-token conservation checks (`reasoning_tokens + visible_output_tokens == completion_tokens`) pass identically.
2. **Numerical Layer & Logit Fidelity vs PyTorch FP32 Reference:**
   - Mean transformer-layer PCC across all 36 layers `>= 0.990` (measured `0.9959` on `qwen3:4b-q4_K_M` `bfp8`).
   - Final hidden-state (`final_norm`) and output logits PCC `>= 0.950` (measured `0.9618` / `0.9630` on `qwen3:4b-q4_K_M` `bfp8`; `bfp4_mlp` drops to `0.9285` / `0.9325` and fails this gate!).
   - Top-1-in-Top-5 recall `>= 0.95` (measured `1.000` top-5 overlap and `1.000` top-1 match on `bfp8`, matching `PREREGISTERED_TOLERANCES["class_c_min_top1_in_top5_recall"]`).
3. **Behavioral Agreement vs CPU Ollama (`temperature=0.0, seed=42`):**
   - On deterministic diagnostic / classification tasks, `e75` (`bfp8`) MUST achieve `>= 95%` behavioral agreement with CPU Ollama and `<= 0.015` mean external utility regret (no systematic accuracy degradation).
   - If any individual prompt exhibits a top-1 logit tie (margin `< 0.12`), log it as a Class B boundary item and cross-check on CPU FP32/Ollama.
4. **Determinism & Batch Invariance:**
   - Running identical prompts at `B=1` vs `B=8..32` (`generate_batch`) MUST produce identical greedy token IDs for equal-length batches (`0.0%` batch-induced drift).
   - For mixed-length batches in `/api/chat_batch`, group requests into similar-length buckets (or pad carefully and verify no RoPE position shift) before confirmation runs — **for confirmation splits, prefer equal-length buckets or unpadded `B=1` / length-grouped batches** so prompt RoPE indices start at exact position `0`.
5. **Hardware Integrity & Pinning:**
   - `e75_server.py` `/health` MUST report `device_id == 1`, `worker_grid == "11x8"`, `worker_cores == 88`, and `dram.headroom_gb > 0.5`.

---

## 3. Drop-In Harness Integration Protocol

CLAR Round 6's `ollama_client.py` posts standard JSON to `OLLAMA_CHAT_URL`. Adopting `e75_server.py` requires only:

1. **Start `e75_server.py` on port `11435`** (strictly distinct from Ollama `11434`):
   ```bash
   source env.sh
   python3 grayskull-e75-qwen3/e75_server.py \
     --host 127.0.0.1 --port 11435 \
     --model qwen3:4b-q4_K_M --profile bfp8 \
     --batch-size 32 --max-seq-len 512 \
     --cache-dir grayskull-e75-qwen3/.tt_weight_cache
   ```
2. **Single-URL switch** for drop-in serial compatibility:
   - Point `OLLAMA_CHAT_URL` to `http://127.0.0.1:11435/api/chat` and `OLLAMA_TAGS_URL` to `http://127.0.0.1:11435/api/tags`.
3. **High-throughput batched execution (recommended for Round 7+):**
   - Group independent evaluation items (e.g., 16–32 prompts across tasks or advisor candidates) into a single `POST http://127.0.0.1:11435/api/chat_batch` call.
   - Because Grayskull `e75` executes 32-row tiled matrix multiplies in nearly constant wall-clock time for `B=1..32`, batching unlocks **~20–30× higher aggregate decode throughput** (~5× faster than host CPU Ollama while drawing ~20–35 W vs full host CPU load!).
   - **Token accounting invariance:** Each item in `responses[]` still carries its own exact `prompt_eval_count` and `eval_count`, preserving 100% compatibility with the CLAR Causal Information Ledger.

---

## 4. Dual-Card Isolation (`e150` + `e75`), UMD Behavior & 4× 1G Hugepages

Running `e75` (`device_id=1`) alongside `e150` (`device_id=0`) on the same workstation requires explicit operational discipline due to `tt-metal v0.55.0` UMD behavior:

### 4.1 Empirical Finding on `TT_METAL_VISIBLE_DEVICES=1` in `tt-metal v0.55.0`
During hardware bring-up on this exact host, we empirically tested `TT_METAL_VISIBLE_DEVICES=1` with `ttnn.open_device(device_id=0)` and confirmed that **legacy Grayskull UMD in `v0.55.0` ignores `TT_METAL_VISIBLE_DEVICES=1` for device re-indexing** — it still opens PCI devices `[0, 1]` and binds `device_id=0` to `e150` (`12×9`, `1202 MHz`)!

Therefore, CLAR Round 7+ scripts MUST follow **all three rules**:
1. **Explicit Device ID + Grid Assertion:** Always pass `device_id=1` explicitly for `e75` (never rely on `TT_METAL_VISIBLE_DEVICES=1` alone to remap `device_id=0`) AND enforce `grid == (11, 8)` at startup.
2. **Process-Level UMD Serialization or Container Device Isolation:**
   - **Recommended (simplest & safest):** Schedule `e150` microbenchmarks (`behavioral_fidelity_r6.py`) and `e75` LLM inference (`e75_server.py`) in non-overlapping phases, OR run `e75_server.py` inside a Linux namespace/container with **only `/dev/tenstorrent/1` bind-mounted** (giving true kernel-level UMD isolation while `e150` runs independently on `/dev/tenstorrent/0`).
   - **Alternative (single-process dual-card):** Open both cards inside a single coordinator process via `ttnn.CreateDevices([0, 1])` so UMD shares one `SiliconDriver` instance across both PCIe devices.
3. **4× 1 GB Hugepage Provisioning for Dual-Card Workloads:**
   Each Grayskull card targets 2 host-memory DMA channels (`2 × 1 GB` hugepages/card). When operating both `e150` and `e75` (or running heavy batched transfers on `e75`), allocate **4× 1 GB hugepages** before launching:
   ```bash
   echo 4 | sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
   cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
   cat /sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages
   ```
   Verify `/dev/hugepages-1G/` is mounted (`mode=777`) and never delete active hugepage files while a Tenstorrent process is running.

---

## 5. Audit Trail & Reproducibility Checklist for Round 7+ Runs

Every CLAR Round 7+ result bundle that uses `e75_server.py` should record the following metadata in its run manifest:
- `engine_version`: contents of `grayskull-e75-qwen3/VERSION` (`0.1.0`)
- `gguf_sha256`: exact Ollama blob digest (e.g., `sha256:163553aea1b1de62de7c5eb2ef5afb756b4b3133308d9ae7e42e951d8d696ef5` for `qwen3:4b-q4_K_M`)
- `weight_profile`: `bfp8` (or `bfp8_hifi4`)
- `device_telemetry`: `device_id=1`, `worker_grid=11x8`, `firmware=80.17.0.0`, `tt_kmd=1.33`, `tt_metal=v0.55.0`
- `parity_certificate`: path & SHA-256 of the pre-run `results/e75_qwen3_benchmark.json` proving all 5 parity gates passed prior to confirmation evaluation.
