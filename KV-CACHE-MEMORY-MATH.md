# Exact KV-Cache & 8 GB DRAM Memory Math on Tenstorrent Grayskull `e75`

This reference derives the exact on-device DRAM budget, per-token KV-cache footprint, maximum feasible context window (`ctx`), and L1 SRAM prefill constraints for running Qwen3 and DeepSeek-R1-Distill (Qwen2) models natively on a **Tenstorrent Grayskull `e75`** (`device_id=1`, `11×8 = 88` Tensix worker cores, `1000 MHz`, **`8.00 GiB` LPDDR4X-3200 DRAM**).

---

## 1. Fundamental Formulas

### 1.1 Per-Token KV-Cache Footprint (Single Sequence)

For a Grouped-Query Attention (GQA) Transformer with $L$ layers, $n_{\mathrm{kv}}$ key/value heads per layer, head dimension $d_{\mathrm{head}}$, and KV element size $b_{\mathrm{kv}}$ bytes:

$$\text{KV}_{\mathrm{per\_tok}} = L \times 2\ (\text{K and V}) \times n_{\mathrm{kv}} \times d_{\mathrm{head}} \times b_{\mathrm{kv}}$$

> **Grayskull `tt-metal v0.55.0` Hardware Constraint (`tt-metal #12931`):**
> Native `ttnn.update_cache` and `ttnn.fill_cache` on Grayskull require **`ttnn.bfloat16`** (`b_kv = 2` bytes) for the persistent KV cache (unlike Wormhole, Grayskull cannot natively update `bfloat8_b` KV caches in-place via `update_cache`).

For batch size $B$ and maximum pre-allocated sequence length $S_{\max}$ (rounded up to a multiple of the 32-element Grayskull tile height):

$$\text{KV}_{\mathrm{total}}(B, S_{\max}) = B \times S_{\max} \times \text{KV}_{\mathrm{per\_tok}}$$

### 1.2 Weight Storage in Native Tenstorrent Block Floating Point (`TILE_LAYOUT`)

Each `32×32` tile (`1,024` elements) carries shared 8-bit exponents (1 exponent byte per 16-element face row = `64` exponent bytes per tile):

| Format | Mantissa Bytes / Tile | Exponent Bytes / Tile | Total Bytes / Tile (`1,024` elems) | Effective Bytes / Param |
|---|---:|---:|---:|---:|
| **`ttnn.bfloat16`** | `2,048` | `0` | `2,048` | **`2.0000`** |
| **`ttnn.bfloat8_b`** | `1,024` | `64` | `1,088` | **`1.0625`** |
| **`ttnn.bfloat4_b`** | `512` | `64` | `576` | **`0.5625`** |

Because input token embeddings are kept on host in `bfloat16` (saving `311–778 MiB` of device DRAM with `PCC = 0.999999`), total resident device DRAM is:

$$\text{DRAM}_{\mathrm{total}} = \text{Weights}_{\mathrm{device}} + \text{KV}_{\mathrm{total}}(B, S_{\max}) + \text{Activations}_{\mathrm{scratch}} + \text{Runtime}_{\mathrm{overhead}}$$

Empirically on `e75` (`8.00 GiB` physical DRAM), reserving `~1.0–1.5 GiB` for activation intermediates, RoPE tables, chunked LM-head buffers, and UMD/runtime overhead leaves **`~6.5–7.0 GiB`** safely allocatable for weights + persistent KV cache.

---

## 2. Exact Per-Model Breakdown on Grayskull `e75`

| Model | Arch | Layers $L$ | $n_q / n_{\mathrm{kv}}$ | $d_{\mathrm{head}}$ | $\text{KV}_{\mathrm{per\_tok}}$ (`bf16`) | Resident Weights on `e75` | Free DRAM for KV + Scratch |
|---|---|---:|---:|---:|---:|---:|---:|
| **`qwen3:0.6b`** (`bfp8`) | Qwen3 | `28` | `16 / 8` | `128` | **`112 KiB/tok`** (`114,688 B`) | `~0.55 GiB` | **`~7.45 GiB`** |
| **`qwen3:4b-q4_K_M`** (`bfp8`) | Qwen3 | `36` | `32 / 8` | `128` | **`144 KiB/tok`** (`147,456 B`) | **`3.98 GiB`** | **`~4.02 GiB`** |
| **`qwen3:4b-q4_K_M`** (`bfp4_mlp`) | Qwen3 | `36` | `32 / 8` | `128` | **`144 KiB/tok`** (`147,456 B`) | **`2.73 GiB`** | **`~5.27 GiB`** |
| **`deepseek-r1:7b-qwen-distill`** (`bfp4_mlp` + `bfp8_attn`) | Qwen2 | `28` | `28 / 4` | `128` | **`56 KiB/tok`** (`57,344 B`) | **`~4.66 GiB`** | **`~3.34 GiB`** |

> **Key Architectural Insight:** Even though `deepseek-r1:7b` has `1.9×` more parameters than `qwen3:4b`, its GQA ratio (`28Q / 4KV` across 28 layers vs `32Q / 8KV` across 36 layers) makes its KV cache **`2.57×` smaller per token** (`56 KiB/tok` vs `144 KiB/tok`) — enabling long reasoning traces (`<think>...</think>`) inside `e75`'s `8.0 GiB` DRAM!

---

## 3. Context-Window vs Batch-Size Feasibility Matrix

### 3.1 `qwen3:4b-q4_K_M` (`bfp8` default, `3.98 GiB` weights, `144 KiB/tok`)

| Batch Size $B$ | Context $S_{\max}$ | KV Cache (`bf16`) | Weights + KV | Remaining Headroom (of `8.00 GiB`) | Status on `e75` |
|---:|---:|---:|---:|---:|---|
| `1` | `1,024` *(v0.1.0 default)* | `0.14 GiB` | `4.13 GiB` | `3.87 GiB` | **Verified** (`4.18 GB` measured) |
| `1` | **`4,096`** | `0.56 GiB` | `4.54 GiB` | `3.46 GiB` | **Verified** (`4.60 GB`, `967.7 tok/s`, `3/3` NIAH) |
| `1` | **`8,192`** *(server default)* | `1.13 GiB` | `5.11 GiB` | `2.89 GiB` | **Verified** (`5.16 GB`, `843.9 tok/s`, `3/3` NIAH) |
| `1` | **`16,384`** | `2.25 GiB` | `6.23 GiB` | `1.77 GiB` | **Verified** (`6.29 GB`, `666.5 tok/s`, `3/3` NIAH) |
| `1` | **`32,768`** | `4.50 GiB` | `4.61 GiB` `e75` + `3.94 GiB` Host | `3.39 GiB` `e75` | **Verified via `host_ram`** (`341 tok/s`, `3/3` NIAH) |
| `1` | **`40,960`** *(Qwen3 native max)* | `5.63 GiB` | `4.61 GiB` `e75` + `5.06 GiB` Host | `3.39 GiB` `e75` | **Verified via `host_ram`** (`307 tok/s`, `40K` NIAH PASS) |
| `4` | **`4,096`** | `2.25 GiB` | `6.23 GiB` | `1.77 GiB` | **Verified** (`6.38 GB`, `953.6` prefill / `2.80` agg decode, `4/4` NIAH) |
| `8` | **`2,048`** | `2.25 GiB` | `6.23 GiB` | `1.77 GiB` | Supported (`max_safe_ctx_e75 = 2,048`) |
| `16` | **`1,024`** | `2.25 GiB` | `6.23 GiB` | `1.77 GiB` | Supported (`max_safe_ctx_e75 = 1,024`) |
| `32` | `512` *(v0.1.0 batched)* | `2.25 GiB` | `6.24 GiB` | `1.76 GiB` | **Verified** (`6.24 GB`, `111.31 tok/s`) |

### 3.2 `qwen3:0.6b` (`bfp8`, `0.55 GiB` weights, `112 KiB/tok`)

| Batch Size $B$ | Context $S_{\max}$ | KV Cache (`bf16`) | Weights + KV | Remaining Headroom |
|---:|---:|---:|---:|---:|
| `1` | **`32,768`** | `3.50 GiB` | `4.05 GiB` | `3.95 GiB` |
| `4` | **`8,192`** | `3.50 GiB` | `4.05 GiB` | `3.95 GiB` |
| `8` | **`4,096`** | `3.50 GiB` | `4.05 GiB` | `3.95 GiB` |
| `16` | **`2,048`** | `3.50 GiB` | `4.05 GiB` | `3.95 GiB` |
| `32` | **`1,024`** | `3.50 GiB` | `4.05 GiB` | `3.95 GiB` |

### 3.3 `deepseek-r1:7b-qwen-distill` (`bfp4_mlp` + `bfp8_attn`, `~4.66 GiB` weights, `56 KiB/tok`)

| Batch Size $B$ | Context $S_{\max}$ | KV Cache (`bf16`) | Weights + KV | Remaining Headroom |
|---:|---:|---:|---:|---:|
| `1` | **`8,192`** | `0.44 GiB` | `5.10 GiB` | `2.90 GiB` |
| `1` | **`16,384`** | `0.88 GiB` | `5.54 GiB` | `2.46 GiB` |
| `1` | **`32,768`** | `1.75 GiB` | `6.41 GiB` | `1.59 GiB` |
| `4` | **`8,192`** | `1.75 GiB` | `6.41 GiB` | `1.59 GiB` |
| `8` | **`4,096`** | `1.75 GiB` | `6.41 GiB` | `1.59 GiB` |
| `16` | **`2,048`** | `1.75 GiB` | `6.41 GiB` | `1.59 GiB` |
| `32` | **`1,024`** | `1.75 GiB` | `6.41 GiB` | `1.59 GiB` |

---

## 4. Why `v0.1.0` Used `512–1024` & How Chunked Prefill Unlocks `8K–32K`

DRAM capacity is **not** the only constraint on Grayskull `e75` — **per-core L1 SRAM (`1 MiB / Tensix core`)** governs maximum single-shot prefill sequence length:

1. **Single-Shot Prefill Bottleneck ($O(S^2)$):** Calling `ttnn.transformer.scaled_dot_product_attention` or materializing `[1, n_q, S, S]` attention buffers in a single shot for `S >= 2048` overflows Grayskull's `1 MiB` per-core L1 circular buffers or causes excessive DRAM spill/latency.
2. **Chunked Prefill Solution ($O(S \cdot C)$):** Process incoming prompts in fixed tile-aligned chunks of size $C \in \{128, 256, 512\}$:
   - Run RMSNorm → QKV → QK-Norm (Qwen3) → RoPE (at offset `pos..pos+C`) → SwiGLU MLP on the compact `[1, 1, C, D]` chunk (`C` tokens stay tiny in L1!).
   - Write the chunk's K/V tiles directly into the persistent DRAM KV cache at `[pos : pos + C]`.
   - Compute exact causal attention for queries `Q[pos : pos + C]` against **all cached keys/values `K[0 : pos + C], V[0 : pos + C]`** using Flash-style tiled online softmax (`chunked_sdpa` / blockwise Q×Kᵀ accumulation), never materializing a full `S × S` matrix!
3. **RoPE Table Extension:** Precompute `cos` and `sin` caches up to `S_max` (e.g., `16,384` or `32,768` using Qwen3's `rope_theta = 1,000,000` or Qwen2's `rope_theta = 10,000`) — costing only `2 × 16,384 × 128 × 2 B = 8 MiB` of DRAM!
4. **Decode Attention Scaling at Long Context:** During decode at position $t$, `K_cache[:, :, :t_padded, :]` is read from DRAM (`~102 GB/s` theoretical on `e75` LPDDR4X-3200). At `B=1, t=8192`, reading `1.13 GiB` of KV cache adds `~15–25 ms/token` on top of weight reads — keeping `8K–16K` context genuinely practical on `e75`.

---

## 5. Quick Auto-Sizing Rule for `e75` Deployments

Given target `DRAM_budget_gib = 6.5` (leaving `1.5 GiB` safety margin on the `8.0 GiB` card):

```python
def max_safe_ctx_e75(
    weights_gib: float,
    kv_kib_per_tok: float,
    batch_size: int,
    dram_budget_gib: float = 6.5,
) -> int:
    avail_kib = max(0.0, (dram_budget_gib - weights_gib) * 1024.0 * 1024.0)
    raw_ctx = int(avail_kib // (batch_size * kv_kib_per_tok))
    # Round down to a multiple of 256 (tile-aligned for chunked prefill)
    return max(256, (raw_ctx // 256) * 256)
```

Example outputs:
- `max_safe_ctx_e75(3.98, 144.0, B=1)` → **`18,176`** (cleanly supports **`16,384`**)
- `max_safe_ctx_e75(3.98, 144.0, B=4)` → **`4,352`** (cleanly supports **`4,096`**)
- `max_safe_ctx_e75(3.98, 144.0, B=8)` → **`2,048`**
- `max_safe_ctx_e75(4.66,  56.0, B=1)` → **`34,304`** (cleanly supports **`32,768`**)
- `max_safe_ctx_e75(4.66,  56.0, B=8)` → **`4,096`**

This exact function is implemented in [`paged_kv_offload.py`](paged_kv_offload.py) and invoked automatically when `--kv-offload auto` is selected.

---

## 6. Empirical Verification & Tiered Host-RAM ("System VRAM") Paged Offloading

When `max_seq_len` exceeds `max_safe_ctx_e75(...)` (for `qwen3:4b-q4_K_M bfp8`, `> 18,176` tokens at `B=1`), `select_kv_strategy()` in [`paged_kv_offload.py`](paged_kv_offload.py) switches seamlessly from `on_device` to tiered `host_ram` offloading:

1. **Flat On-Device DRAM Footprint (`4.61 GB / 8.00 GB`):** All `3.98 GiB` of `bfp8` weights remain **100% resident on `e75`**, alongside a fixed `4,096`-token hot `bf16` KV window (`0.56 GiB`) and a single-layer shared `128–160 MiB` prefill scratch buffer (reused sequentially across all 36 layers during layer-outer prefill).
2. **Cold Paged KV Store in Host DDR5 RAM (`61.95 GB` available):** Every older `512`-token KV page (`72 MiB` across 36 layers for `qwen3:4b`) is stored in `HostColdPageStore` (`bf16`), costing `1.69 GB` at `16K` (`12K` cold), `3.94 GB` at `32K` (`28K` cold), and **`5.06 GB` at `40K`** (`36K` cold).
3. **Why Host AVX-512 Cold Attention Beats PCIe Streaming by `5.97×`:**
   - Reading `3.94 GB` of cold `bf16` KV pages (`28,672` tokens at `32K`) over `e75`'s **PCIe Gen3 ×4 link (`~3.2 GB/s` effective)** takes a physical floor of `3.94 GB / 3.2 GB/s ≈ 1.23 s` raw DMA plus `56 × 36 = 2,016` host→device tile uploads (`11,360.5 ms/tok` measured!).
   - Evaluating exact GQA cold-page attention directly in **Host DDR5 RAM (`~55–65 GB/s`, AMD Ryzen 7 7700 AVX-512 BF16)** and merging exact online-softmax statistics `(m_hot, l_hot, O_hot) ⊕ (m_cold, l_cold, O_cold)` on CPU (`PCC = 0.999986` vs FP32 monolithic) takes only **`1,903.4 ms/tok`** at `32K` (**`5.97×` faster**, zero PCIe KV traffic!).
   - At `16K`, `host_ram` (`4K` hot + `12K` cold) is even **`2.58×` faster at decode** than `16K on_device` (`1,487 ms/tok` vs `3,836 ms/tok`) while freeing `1.68 GB` of `e75` DRAM.

See [`LONG-CONTEXT-OFFLOAD.md`](LONG-CONTEXT-OFFLOAD.md) and [`results/e75_qwen3_long_context_benchmark.json`](results/e75_qwen3_long_context_benchmark.json) for complete empirical tables, diagrams, and live `16/16` Needle-in-a-Haystack verification.
