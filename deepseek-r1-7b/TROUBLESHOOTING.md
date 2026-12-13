# Troubleshooting — DeepSeek-R1-Distill-Qwen-7B on Tenstorrent Grayskull `e75`

This guide documents every hardware-verified failure mode, precision pitfall, DRAM/L1 limit, and deployment constraint encountered while bringing up **`deepseek-r1:7b-qwen-distill-q8_0`** (7.62B Qwen2) natively on **Tenstorrent Grayskull `e75`** (`device_id=1`, `11×8 = 88` cores, `1000 MHz`, `8.0 GiB` DRAM, `tt-metal v0.55.0`).

---

## 1. Gibberish / `<think><think>Kat...` Output on Decode (`scale_mask_softmax_in_place` Overflow)

### Symptom
Prefill predicts `<think>` accurately, but subsequent decode tokens collapse into repetitive gibberish (`<think><think>Kat<think>...`) even with full `bfloat8_b` weights.

### Root Cause (Hardware-Verified)
Unlike Qwen3 (which applies per-head QK-Norm keeping `Q, K ~ O(1)`), **Qwen2 / DeepSeek-R1-Distill-Qwen-7B has no QK-Norm and very large QKV biases** (`|blk.0.attn_k.bias| = 178.0`, `|blk.0.attn_q.bias| = 50.25`). Raw attention scores $Q K^T / \sqrt{128}$ reach **`+3,240.33`** in Layer 0 and **`+2,553.8`** in Layer 27.

On Grayskull `tt-metal v0.55.0`, `ttnn.scale_mask_softmax_in_place` overflows `exp(x)` on large scores (`PCC = 0.0498` even when `numeric_stable=True` is passed!).

### Fix (Built into `deepseek_r1_7b_e75_ttnn.py`)
1. **Never** call `ttnn.scale_mask_softmax_in_place` on Qwen2/DeepSeek-R1 models on Grayskull.
2. For on-device decode (`B=1..32`, `group_attn_matmul` / `matmul`), use `_safe_scale_mask_softmax`:
   ```python
   s = ttnn.mul(scores, scale)
   s = ttnn.add(s, mask)
   probs = ttnn.softmax(s, dim=-1, numeric_stable=True)
   ```
3. For maximum numerical accuracy in single-user reasoning & long-context retrieval (`B=1`), use `--attn-mode fp32_lse` (default in `e75_deepseek_server.py`), which computes exact FP32 online-softmax LSE over paged `bf16` KV blocks and eliminates `bfloat16` `QK^T` ULP=16 quantization at `+3,240` (`+0.05` to `+0.10` logits PCC gain).

---

## 2. Why `logits_pcc` Is Lower on DeepSeek-R1-7B (`0.75–0.80`) Than on Qwen3-4B (`0.96`)

### Honest Precision Analysis
Even with full `bfloat8_b` weights (`bfp8`, `7.04 GiB`, `B=1` ablation), DeepSeek-R1-7B achieves **`0.9948` mean layer PCC** across all 28 layers, **`0.938` final-norm PCC**, and **`0.801` logits PCC** (`0.750` in `bfp4_mlp`). Why is it lower than PyTorch `bfloat16` (`0.9986` logits PCC)?

1. **Extreme Massive Activations & Layer-27 Cancellation:** Between Layers 3 and 25, Qwen2-7B's residual stream develops massive activation spikes up to **`32,023.3`**. In Layer 27, the MLP output (`-1,044.4`) cancels the residual stream (`+796.6 + 171.4`) down to **`76.4`** — a **14× catastrophic cancellation** that amplifies small upstream rounding errors.
2. **Grayskull 19-Bit FPU Dest Register (No FP32 Dest Accum):** Grayskull Tensix FPUs accumulate in 19-bit / `bfloat16`-mantissa registers (FP32 Dest accumulation was introduced on Wormhole). Combined with `bfloat8_b`/`bfloat4_b` shared 16-element tile exponents, tiny `~0.5%` residual differences across 28 layers expand at Layer 27's cancellation.
3. **`BFP4_B` MLP Quantization Cost:** Switching the 5.70B MLP weights from `bfloat8_b` (`5.64 GiB`) to `bfloat4_b` (`2.99 GiB`) saves **`2.65 GiB` of `e75` DRAM** (enabling `B=32` batching and `16K–32K` native KV cache) at an incremental cost of only **`~0.05` logits PCC** (`0.801 → 0.750` with `fp32_lse`).

### Practical Recommendation
- Use `--profile bfp4_mlp --attn-mode fp32_lse` for single-user reasoning, math, and long-context retrieval (razor-sharp `<think>...</think>` traces).
- Use `--profile bfp4_mlp --batch-size 32 --max-seq-len 512 --attn-mode on_device` for maximum batched throughput (`95.3 tok/s`).
- For workloads requiring `> 0.96` logit fidelity on `e75`, prefer `qwen3:4b-q4_K_M` (`bfp8`, `0.9630` logits PCC, no massive `32,000` activations due to QK-Norm).

---

## 3. Out-of-Memory (DRAM or L1 SRAM) on Long Prompts

### Symptom A: `bfp8` Fails with `ValueError` or DRAM OOM
`weight_profile="bfp8"` requires **`7.00 GiB`** for DeepSeek-R1-7B's 7.62B weights alone on an `8.00 GiB` card, leaving room only for `B=1, ctx=512..1024`.
- **Fix:** Always use the default `--profile bfp4_mlp` (`4.35 GiB` weights), leaving **`~3.65 GiB`** free for KV cache and working buffers.

### Symptom B: Single-Shot Prefill L1 SRAM Overflow on `S >= 2048`
Materializing `[1, 28, S, S]` attention buffers in one shot overflows Grayskull's `1 MiB` per-core L1 SRAM.
- **Fix:** `DeepSeekR1E75Engine` automatically engages **chunked prefill (`C=256`, tile-aligned)** whenever `max_seq_len > 1024` (or `kv_offload="host_ram"`), keeping L1 footprint constant regardless of prompt length (`4K`, `8K`, `16K`, `32K`, `64K`).

### Symptom C: Context Exceeds `e75` DRAM (`> 32,768` Tokens at `B=1`)
- **Fix:** Keep `--kv-offload auto` (default) or explicitly pass `--kv-offload host_ram --on-device-kv-tokens 4096`. Completed `1024`-token KV pages are evicted to contiguous `bfloat16` Host-RAM pages (`56 MiB/page` out of `61.95 GB` host RAM) and merged via exact online-softmax LSE (`PCC = 1.0000` vs monolithic FP32).

---

## 4. Dual-Process Tenstorrent UMD Deadlock (`/dev/tenstorrent/0` & `/dev/tenstorrent/1`)

### Symptom
A second `ttnn` process hangs indefinitely during `Opening user mode device driver` / `Initializing Chip` while another `tt-metal` process is running (even if one targets `device_id=0` `e150` and the other targets `device_id=1` `e75`).

### Root Cause
In `tt-metal v0.55.0`, UMD opens and maps **all visible PCI devices `[0, 1]`** at driver initialization time. Two host processes opening `/dev/tenstorrent/*` simultaneously contend on driver locks and deadlock.

### Fix
1. Always serialize host `tt-metal` processes, or isolate `/dev/tenstorrent/1` per container.
2. Check for lingering processes before launching:
   ```bash
   fuser -v /dev/tenstorrent/0 /dev/tenstorrent/1
   ```
3. Verify card health after any interrupted run:
   ```bash
   ../../tools-venv/bin/tt-smi -s
   ```
   Confirm `e75` heartbeat is incrementing and temperature is nominal (`35–60 °C`).

---

## 5. Slow First Startup (~9 min Cold Tilization) vs Fast Warm Startup (~10 s)

### Symptom
The very first run of `deepseek-r1:7b-qwen-distill-q8_0` takes ~9 minutes to dequantize the `8.10 GB` `Q8_0` GGUF and tilize all 7.62B parameters into `bfloat8_b`/`bfloat4_b` `TILE_LAYOUT` on CPU.

### Fix
Always pass `--cache-dir .tt_weight_cache` (enabled by default in both CLI and `e75_deepseek_server.py`). Subsequent startups load pre-tilized `.bin` files directly to `e75` DRAM in **`~9.8 s`**.

---

## 6. Port Conflicts with Host Ollama (`11434`) and Qwen3 Server (`11435`)

- `e75_deepseek_server.py` defaults to **`127.0.0.1:11436`** and explicitly **refuses to bind port `11434`** (`ValueError`).
- Remember that host Ollama (`11434`) runs on CPU and does not conflict with `/dev/tenstorrent/1`, whereas running both `e75_server.py` (`11435`) and `e75_deepseek_server.py` (`11436`) simultaneously on the same single `e75` card is **not supported** (only one model owns `e75` DRAM at a time).

---

## 7. Tokenizer Special Tokens (`<｜begin▁of▁sentence｜>`, `<｜User｜>`, `<｜Assistant｜>`)

DeepSeek-R1-Distill-Qwen uses **Unicode fullwidth vertical bars** `｜` (`U+FF5C`) and lower-one-eighth block `▁` (`U+2581`), NOT ASCII `|` and `_`! Using ASCII `<|User|>` will NOT match token ID `151644` and will break prompt-token parity and `<think>` elicitation. `qwen2_gguf.DeepSeekR1Tokenizer` reads the exact vocabulary directly from GGUF metadata and matches live Ollama `prompt_eval_count` **100% (6/6)**.

---

## 8. Grayskull `v0.55.0` Hardware Constraints (Pinned — Do NOT Upgrade)

- **Driver:** `tt-kmd 1.33` (Grayskull support was removed in `tt-kmd >= 2.2.0`).
- **Firmware:** `fw_pack-80.17.0.0.fwbundle` (ARC `1.7.0.0`).
- **SDK:** `tt-metal v0.55.0` built with `ARCH_NAME=grayskull`.
- **KV Cache Dtype:** Must be `ttnn.bfloat16` (`tt-metal #12931`).
- **Decode Attention:** Do NOT use `ttnn.transformer.scaled_dot_product_attention_decode` (fails JIT compilation on Grayskull `v0.55.0` due to `TILE_HEIGHT` macro conflict).
- **Hugepages:** Ensure `>= 2× 1 GB` hugepages (`4× 1 GB` recommended on dual-card `e150 + e75` hosts).

---

## 9. `ttnn.fill_cache` 88-Core Limit on Grayskull `e75` (`tail_pad > 704`)

### Symptom
```
RuntimeError: TT_FATAL @ update_cache_op.cpp:57:
(num_blocks_of_work <= compute_with_storage_grid_size.x * compute_with_storage_grid_size.y)
```
Occurs when calling `ttnn.fill_cache` with a sequence length whose padded tile count exceeds `e75`'s 88 worker cores: for 4 KV heads, `4 × (S_pad / 32) <= 88` caps single `fill_cache` writes at **`S_pad <= 704` tokens** (`22` tiles).

### Fix (Built into `deepseek_r1_7b_e75_ttnn.py`)
In paged chunked prefill (`page_size = 1024`), any partial tail page with `tail_pad <= 512` uses `ttnn.fill_cache`, while `tail_pad > 512` pads directly to `1024` via `ttnn.concat([k_tail, zero_rem], dim=2)` — bypassing the 88-core `fill_cache` cap cleanly for any prompt length `1..65,536`.

