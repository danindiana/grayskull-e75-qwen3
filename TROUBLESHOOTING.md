# Troubleshooting Guide — Tenstorrent Grayskull e75 Qwen3 (`tt-metal v0.55.0`)

This document captures every real hardware, UMD, kernel-compiler, memory-layout, and quantization failure mode encountered and verified during the bring-up of `qwen3:0.6b` and `qwen3:4b-q4_K_M` on Tenstorrent Grayskull `e75` (`device_id=1`).

---

## 1. Hugepage Allocation & Host DMA Warnings

### Symptom
```text
WARNING | SiliconDriver - NumHostMemChannels: 1 used for device_id: 0xfaca less than target: 2.
Workload will fail if it exceeds NumHostMemChannels. Increase Number of Hugepages.
```
Or `Failed to allocate hugepage` when running `e75` concurrently with another Tenstorrent process on `e150`.

### Root Cause
Tenstorrent UMD maps 1 GB hugepages under `/dev/hugepages-1G/` (`tenstorrent` for device 0, `device_1_tenstorrent` for device 1). Each Grayskull card targets 2 host-memory channels (2× 1 GB hugepages per card). With only 2× 1 GB hugepages host-wide, each card gets 1 channel (sufficient for single-card inference, tight for dual-card DMA).

### Fix
```bash
# Inspect current 1 GB hugepages
cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
cat /sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages
ls -lh /dev/hugepages-1G/

# Allocate 4x 1 GB hugepages for dual-card (e150 + e75) multi-channel DMA:
echo 4 | sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
```
To persist across reboots, update `/opt/tenstorrent/bin/hugepages-setup.sh` or kernel cmdline `hugepagesz=1G hugepages=4`.

---

## 2. UMD Multi-Card Lock Contention & `TT_METAL_VISIBLE_DEVICES=1` Behavior

### Symptom
- Running an `e150` job (`device_id=0`) in Process A while starting an `e75` job (`device_id=1`) in Process B fails or hangs during UMD `SiliconDriver` initialization.
- Setting `TT_METAL_VISIBLE_DEVICES=1` and calling `ttnn.open_device(device_id=0)` **still opens `e150` (12×9, 1202 MHz)**!

### Root Cause (Empirically Verified on `tt-metal v0.55.0`)
In `tt-metal v0.55.0`, the legacy Grayskull UMD driver enumerates **all** PCIe devices (`[0, 1]`) regardless of `TT_METAL_VISIBLE_DEVICES=1`, and `device_id=0` always binds to PCI device 0 (`e150`). Because UMD opens PCI BAR0/hugepage locks for all detected chips on init, two independent `tt-metal` processes trying to open `e150` and `e75` concurrently can contend on UMD initialization unless isolated.

### Fixes & Guardrails
1. **Always pass `device_id=1` explicitly** for `e75`, and keep `verify_e75_grid=True` enabled in `Qwen3E75Engine` (which asserts the `11×8` = 88 worker core grid and immediately aborts if `12×9` = 108 core `e150` is accidentally opened).
2. **Never run two uncoordinated `tt-metal v0.55.0` processes simultaneously** on the same host unless either:
   - Both cards are opened in a single coordinator process via `ttnn.CreateDevices([0, 1])`, OR
   - Hardware runs are serialized (e.g., `e150` microbenchmarks run separately from `e75` LLM server), OR
   - Container / PCI device-node isolation exposes ONLY `/dev/tenstorrent/1` inside the `e75` service namespace.
3. Verify no stale process holds `/dev/tenstorrent/*`:
   ```bash
   fuser -v /dev/tenstorrent/*
   ```

---

## 3. Grayskull `v0.55.0` Kernel Limitations (Observed & Handled)

### 3.1 `scaled_dot_product_attention_decode` JIT Compile Failure
**Symptom:**
```text
BuildKernels | INFO | trisc2 compile failure
ckernel_defs.h:72:22: error: expected unqualified-id before numeric constant
#define TILE_HEIGHT (32)
constants.hpp:14:20: note: in expansion of macro 'TILE_HEIGHT'
```
**Root Cause:** In `tt-metal v0.55.0`, `sdpa_flash_decode` includes both `tt_llk_grayskull/common/inc/ckernel_defs.h` (`#define TILE_HEIGHT (32)`) and `tt-metalium/constants.hpp` (`constexpr uint32_t TILE_HEIGHT = 32;`), causing a C++ preprocessor collision on Grayskull.

**Workaround (Implemented in `qwen3_e75_ttnn.py`):**
- **Prefill:** Uses native `ttnn.transformer.scaled_dot_product_attention(..., is_causal=True)` (compiles cleanly on Grayskull, verified GQA `PCC = 0.999358`).
- **Decode (`B=1..32`):** Uses native `ttnn.experimental.group_attn_matmul` + `ttnn.scale_mask_softmax_in_place` (verified GQA `PCC = 0.99903`) for batched mode, and `ttnn.matmul` for `B=1` single-user mode.

### 3.2 KV Cache Must Be `bfloat16` (`tt-metal #12931`)
**Symptom:**
```text
TT_FATAL @ update_cache_op.cpp:76: cache_tensor.get_dtype() == DataType::BFLOAT16
#12931: Update Cache currently produces non-deterministic output on GS when converting data types for cache tensor
```
**Fix:** All persistent K/V caches in `qwen3_e75_ttnn.py` are allocated strictly in `ttnn.bfloat16` DRAM. Do not change KV cache dtype to `bfloat8_b` on Grayskull `v0.55.0`.

### 3.3 `group_attn_matmul` Batch Dimension Constraint
**Symptom:**
```text
TT_FATAL @ group_attn_matmul_device_operation.cpp:39: (ashape[2] == bshape[0])
Num of users must match!
```
**Root Cause:** Because `Q` is in `TILE_LAYOUT` (`[1, num_q_heads, 32, head_dim]`), its tile-padded height is always `32`. `group_attn_matmul` requires `K_cache.shape[0] == 32`.

**Fix:** `Qwen3E75Engine` automatically allocates `max_batch_size=1` (dedicated `B=1` matmul path saving 31× KV DRAM) or `max_batch_size=32` (batched `group_attn_matmul` path serving any `B ∈ [1, 32]`).

---

## 4. DRAM OOM & Tile Layout Errors

### Symptom
```text
TT_FATAL: Out of Memory: Not enough space to allocate ... B DRAM buffer
```
Or `Tensor layout must be Layout::TILE for bfloat8_b or bfloat4_b!`.

### Exact DRAM Budget on Grayskull `e75` (8.0 GB DRAM)
| Configuration | Weights (GB) | KV Cache (GB) | Total (GB) | Headroom (GB) | Fits e75? |
|---|---:|---:|---:|---:|---|
| `qwen3:0.6b` (`bfp8`, `B=1, ctx=512`) | 0.59 | 0.05 | 0.65 | 7.35 | Yes |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=1, ctx=1024`) | 3.99 | 0.14 | **4.13** | **3.87** | **Yes** |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=32, ctx=512`) | 3.99 | 2.25 | **6.24** | **1.76** | **Yes** |
| `qwen3:4b-q4_K_M` (`bfp4_mlp`, `B=32, ctx=512`) | 2.74 | 2.25 | **4.99** | **3.01** | **Yes** |
| `qwen3:4b-q4_K_M` (`bfp4_mlp`, `B=32, ctx=1024`) | 2.74 | 4.50 | **7.24** | **0.76** | Tight |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=32, ctx=1024`) | 3.99 | 4.50 | 8.49 | -0.49 | **NO (OOM)** |

### Fixes
- For long contexts (`ctx=1024..2048`), use `--batch-size 1` (KV cache is only 144–288 MB) or `--profile bfp4_mlp` (saves 1.25 GB of MLP weight DRAM).
- Keep the LM head chunked (`lm_head_chunks=4`, splitting 151,936 vocab into 4× 37,984 = 1,187 tiles) so output logits never exceed L1/DRAM scratch space.
- All intermediate activation tensors inside `prefill()` and `decode_step()` are explicitly `.deallocate(True)`d immediately after use to prevent DRAM fragmentation across long runs.

---

## 5. Precision Caveats: `bfp8` vs `bfp4_mlp`

- **`bfp8` (`bfloat8_b`, 7-bit mantissa + shared 8-bit exponent per 16 elements):** Recommended default. Preserves high layer-by-layer PCC across all 36 layers of `qwen3:4b-q4_K_M` and matches CPU Ollama / PyTorch FP32 reference on technical & CLAR Round 6 diagnostic prompts.
- **`bfp4_mlp` (`bfloat4_b` for MLP weights, 3-bit mantissa + shared exponent):** Cuts MLP DRAM footprint by ~47% (`2.73 GB -> 1.44 GB`) and boosts decode bandwidth, **but** 3-bit mantissa quantization introduces noticeable cumulative logit drift across 36 layers. Always validate task-specific behavioral parity before using `bfp4_mlp` in scientific evaluations (see [FUTURE-TESTING-METHODOLOGY.md](FUTURE-TESTING-METHODOLOGY.md)).

---

## 6. Cold Load Time vs Pre-Tilized Disk Cache

### Symptom
First startup of `qwen3:4b-q4_K_M` takes ~2.5–3.5 minutes on host CPU.

### Root Cause
`ttnn.from_torch(..., dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)` performs host-side block-float tilization single-threaded in `tt-metal v0.55.0`.

### Fix
Always pass `--cache-dir .tt_weight_cache` (enabled by default in `e75_server.py` and `benchmark_e75_qwen3.py`). The first run dumps pre-tilized `.bin` weight tensors via `ttnn.dump_tensor`; every subsequent startup loads straight into `e75` DRAM via `ttnn.load_tensor` in **~5–15 seconds** with minimal host CPU load.

---

## 7. Firmware & Kernel Driver Pinning (CRITICAL SAFETY)

Grayskull hardware is end-of-life in newer Tenstorrent software stacks. **Never upgrade** these pinned versions on a Grayskull host:

| Component | Required Pinned Version | Warning |
|---|---|---|
| **TT-KMD** | `1.33` | Do **not** upgrade to `tt-kmd >= 2.2.0` (Grayskull support removed). |
| **Firmware** | `fw_pack-80.17.0.0.fwbundle` (ARC `1.7.0.0`) | Do **not** flash `80.18.x` or `19.x` onto Grayskull cards. |
| **tt-metal** | `v0.55.0` (`ARCH_NAME=grayskull`) | Last stable Grayskull-verified `ttnn` release in this workspace. |
| **tt-smi / tt-flash** | `tt-smi 3.0.34` / `tt-flash 3.4.3` | Newer versions drop Grayskull ARC telemetry compatibility. |

If a card hangs after an aborted run (e.g., `SIGKILL` mid-kernel), perform a clean board reset with the pinned `tt-smi`:
```bash
source ../env.sh
tt-smi -r 1   # resets device 1 (e75) ONLY — leaves e150 untouched
```

---

## 8. Port & Ollama Conflicts

- Host Ollama listens on **`127.0.0.1:11434`**.
- `e75_server.py` defaults to **`127.0.0.1:11435`** and explicitly refuses `--port 11434`.
- If `11435` is in use, pass `--port 11436` or inspect existing sockets with `ss -tlnp | grep 11435`.
- Local Ollama GGUF blobs under `/usr/share/ollama/.ollama/models/blobs/` are opened strictly read-only (`mmap.ACCESS_READ`), so `e75_server.py` and host Ollama can safely read the same model file simultaneously.
