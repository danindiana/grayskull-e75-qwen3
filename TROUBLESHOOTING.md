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

**Fix:** `Qwen3E75Engine` supports arbitrary `max_batch_size ∈ [1, 32]` (allocating exact `B` slots for `B=4 ctx=4K`, `B=8 ctx=2K`, `B=16 ctx=1K`, `B=32 ctx=512`), padding `Q` to 32 only inside `group_attn_matmul` when `B > 1` and using dedicated paged/matmul attention when `B = 1`.

### 3.4 `ttnn.slice` Full-Shape Zero-Copy Aliasing Corruption (CRITICAL `v0.55.0` Pitfall)
**Symptom:** After processing a prompt whose length makes the final KV tail chunk exactly full (`tail_pad == 256`), every subsequent prompt on the same engine emits permanent garbage tokens (e.g., `!!!!!` or unrelated text) without throwing an error.

**Root Cause:** In `tt-metal v0.55.0`, calling `ttnn.slice(tensor, starts=(0,0,0,0), ends=tensor.shape)` when `ends` equals the full tensor shape returns a **zero-copy alias** pointing to the exact same DRAM buffer rather than allocating a new tensor. Calling `.deallocate(True)` on the slice return value frees the persistent KV cache buffer in-place!

**Fix (Implemented in `qwen3_e75_ttnn.py`):** Every persistent-cache slice passes through `_safe_slice()`, which detects full-shape slices and returns `(tensor, owns_buffer=False)` so persistent DRAM buffers are never deallocated.

### 3.5 `ttnn.fill_cache` Core-Count Limit (`<= 352` Tokens)
**Symptom:**
```text
TT_FATAL @ update_cache_op.cpp:57: num_blocks <= num_cores
```
**Root Cause:** Interleaved `ttnn.fill_cache` maps one core per `(kv_head, 32-token tile)`, asserting `n_kv * (S_pad / 32) <= 88` on Grayskull `e75`. For Qwen3 (`n_kv = 8`), this hard-caps single-shot `fill_cache` at `S_pad <= 352` tokens.

**Fix (Implemented in `qwen3_e75_ttnn.py`):** Chunked prefill (`C = 256`) writes KV blocks via `ttnn.experimental.paged_fill_cache` into `[num_blocks, n_kv, 256, 128]` paged KV blocks and executes causal attention via `ttnn.transformer.chunked_scaled_dot_product_attention`, scaling cleanly up to `40,960` tokens.

### 3.6 `ttnn.max` / `ttnn.sum` Along `dim=0` (`1,060×` Slowdown)
**Symptom:** Evaluating paged decode attention across multiple KV blocks by reducing `[num_blocks, n_q, 32, 256]` along `dim=0` (`ttnn.max(..., dim=0)` / `ttnn.sum(..., dim=0)`) takes `> 13,500 ms` per batch on Grayskull `v0.55.0`.

**Root Cause:** Reducing along `dim=0` triggers a slow host/device transpose + `reduce_h` fallback path in `v0.55.0`.

**Fix (Implemented in `qwen3_e75_ttnn.py`):** `_compute_kv_batch_stats_on_device()` concatenates up to `8` paged KV blocks (`2,048` tokens) along `dim=2` into `[1, n_kv, 2048, 128]` so softmax reductions occur purely along the fast width dimension (`dim=3`), cutting per-2,048-token batch time from `> 13,500 ms` to **`12.71 ms`** (`> 1,060×` speedup).

### 3.7 `ttnn.div` Width-Broadcast Failure, SDPA `exp_approx_mode`, & Non-256 Tail Chunk Recompilation
- **`ttnn.div` broadcast failure:** `ttnn.div(num_acc, l_acc)` fails with `BinaryOpType cannot be mapped to BcastOpMath` on `[1, 32, 32, 128] / [1, 32, 32, 1]`. Fixed via `ttnn.mul(num_acc, ttnn.reciprocal(l_acc))`.
- **SDPA default approximation drift:** `SDPAProgramConfig` defaults to `exp_approx_mode=True` and `math_approx_mode=True`, dropping chunked prefill PCC by `~0.02–0.05`. Fixed by explicitly setting `exp_approx_mode=False` and `compute_kernel_config=self.attn_compute_cfg` (`math_approx_mode=False`).
- **Final-chunk `32×32` SDPA slowdown/hang at `32K`:** Passing a short final chunk (`< 128` tokens) on a `32K` prompt triggers a separate `q_chunk_size=32, k_chunk_size=32` FlashAttention kernel. Fixed by padding the final chunk of any multi-chunk prompt (`num_chunks > 1`) to full `c_pad = 256` (masked causally with zero leakage), reusing the single cached `128×128` program on every chunk, plus adding a strict `ValueError` guard in `generate()` when `len(prompt_ids) >= self.max_seq_len`.

### 3.8 Host CPU AVX-512 / MKL Thread Oversubscription (AMD Zen4)
**Symptom:** Forcing `OMP_NUM_THREADS=16` or `MKL_ENABLE_INSTRUCTIONS=AVX512` makes small BF16 `torch.bmm` cold-KV attention calls `24×` slower (`7.4 s–50 s` vs `~310 ms`) on an 8-core / 16-thread AMD Ryzen 7 7700.

**Fix:** Leave default physical-core threading (`8` threads) untouched when running `--cold-backend host_avx512`.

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
| `qwen3:4b-q4_K_M` (`bfp8`, `B=1, ctx=1024`) | 3.99 | 0.14 | **4.18** | **3.82** | **Yes** |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=1, ctx=8192`) | 3.99 | 1.13 | **5.16** | **2.84** | **Yes** (server default) |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=1, ctx=16384`) | 3.99 | 2.25 | **6.29** | **1.71** | **Yes** (`on_device`) |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=1, ctx=32768`, `host_ram`) | 3.99 | 0.56 `e75` + 3.94 Host | **4.61** (`e75`) | **3.39** (`e75`) | **Yes** (`--kv-offload auto`) |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=1, ctx=40960`, `host_ram`) | 3.99 | 0.56 `e75` + 5.06 Host | **4.61** (`e75`) | **3.39** (`e75`) | **Yes** (`--kv-offload auto`) |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=4, ctx=4096`) | 3.99 | 2.25 | **6.38** | **1.62** | **Yes** (`on_device`) |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=32, ctx=512`) | 3.99 | 2.25 | **6.24** | **1.76** | **Yes** |
| `qwen3:4b-q4_K_M` (`bfp4_mlp`, `B=32, ctx=512`) | 2.74 | 2.25 | **4.99** | **3.01** | **Yes** |
| `qwen3:4b-q4_K_M` (`bfp4_mlp`, `B=32, ctx=1024`) | 2.74 | 4.50 | **7.24** | **0.76** | Tight |
| `qwen3:4b-q4_K_M` (`bfp8`, `B=32, ctx=1024`) | 3.99 | 4.50 | 8.49 | -0.49 | **NO (OOM)** |

### Fixes
- For long contexts (`4K–16K`), use `--batch-size 1 --kv-offload auto` (or `--batch-size 4 --max-seq-len 4096`). For `32K–40K` contexts, `--kv-offload auto` (or `host_ram`) automatically offloads cold KV pages to Host DDR5 RAM while keeping `e75` DRAM flat at `4.61 GB`. See [`LONG-CONTEXT-OFFLOAD.md`](LONG-CONTEXT-OFFLOAD.md).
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

## 8. Port & Runtime Separation

- `e75_server.py` is a **standalone native `ttnn` server** (OpenAI `/v1/chat/completions` + optional Ollama `/api/chat`) — the Ollama daemon does **not** need to be running.
- Host Ollama (if installed) listens on **`127.0.0.1:11434`**.
- `e75_server.py` defaults to **`127.0.0.1:11435`** and explicitly refuses `--port 11434` (the companion `deepseek-r1-7b/` server defaults to **`127.0.0.1:11436`**).
- If `11435` is in use, pass `--port 11437` or inspect existing sockets with `ss -tlnp | grep 11435`.
- Local GGUF files (including Ollama blobs under `/usr/share/ollama/.ollama/models/blobs/` if used) are opened strictly read-only (`mmap.ACCESS_READ`), so `e75_server.py` can safely share disk weights without locking conflicts.
