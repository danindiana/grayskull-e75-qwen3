"""Tiered Host-RAM ("System VRAM") Paged KV-Cache Offloading & Online-Softmax Attention
for Tenstorrent Grayskull `e75` (`8.0 GiB` LPDDR4X DRAM + `61.95 GiB` Host DDR5 RAM).

Implements:
  1. `max_safe_ctx_e75()` & `select_kv_strategy()` — exact `e75` 8 GiB DRAM budget
     auto-sizing across models (`qwen3:4b-q4_K_M`, `qwen3:0.6b`), weight profiles
     (`bfp8`, `bfp8_hifi4`, `bfp4_mlp`), and batch sizes (`B = 1, 4, 8, 16, 32`).
  2. Exact FP32 Log-Sum-Exp Online-Softmax Attention Merge Algebra:
       `(O_cold, m_cold, l_cold) (+) (O_hot, m_hot, l_hot)`
     combining cold Host-RAM KV pages (`[0, cold_len)`) and hot on-device `e75`
     KV pages (`[cold_len, cur_pos]`) with mathematical exactness (`PCC >= 0.9999`
     vs monolithic FP32 attention).
  3. `HostColdPageStore` — per-layer paged `bfloat16` KV cache in Host DDR5 RAM
     (`page_size = 512` or `1024` tokens, tile- and chunk-aligned), supporting both:
       - `host_avx512`: vectorized GQA online-softmax directly in Host DDR5 RAM
         (`0.58 MiB/tok` PCIe traffic for `Q`/`O` only vs `3.94 GiB/tok` streaming!)
       - `pcie_stream`: page iterator for streaming cold pages across PCIe Gen3 x4
         onto `e75` for direct hardware-vs-host empirical comparison.

Zero `ttnn` / device dependency — all math and paging logic can be unit-tested on CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch

CHUNK_ALIGN_DEFAULT = 256
TILE_SIZE = 32
E75_DRAM_CAPACITY_GIB = 8.0
E75_SAFE_DRAM_BUDGET_GIB = 6.5


# ---------------------------------------------------------------------------
# 1. Exact e75 DRAM Budget & Auto-Sizing Profile Selector
# ---------------------------------------------------------------------------

def kv_kib_per_token(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
) -> float:
    """Per-token KV cache footprint in KiB for a single sequence (K + V)."""
    total_bytes = num_layers * 2 * num_kv_heads * head_dim * bytes_per_elem
    return total_bytes / 1024.0


def estimate_weights_gib(
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    vocab_size: int,
    weight_profile: str = "bfp8",
) -> float:
    """Estimate resident on-device `e75` weight DRAM in GiB (excluding host embeddings)."""
    attn_bpe = 1088.0 / 1024.0  # bfloat8_b
    mlp_bpe = (576.0 / 1024.0) if weight_profile == "bfp4_mlp" else (1088.0 / 1024.0)

    qkv_elems = hidden_size * ((num_q_heads + 2 * num_kv_heads) * head_dim)
    o_elems = (num_q_heads * head_dim) * hidden_size
    mlp_elems = 3 * hidden_size * intermediate_size
    lm_head_elems = hidden_size * vocab_size
    norms_bytes = (num_layers * (2 * hidden_size + 2 * head_dim) + hidden_size) * 2.0

    total_bytes = (
        num_layers * ((qkv_elems + o_elems) * attn_bpe + mlp_elems * mlp_bpe)
        + lm_head_elems * attn_bpe
        + norms_bytes
    )
    return total_bytes / (1024.0 ** 3)


def max_safe_ctx_e75(
    weights_gib: float,
    kv_kib_per_tok: float,
    batch_size: int = 1,
    dram_budget_gib: float = E75_SAFE_DRAM_BUDGET_GIB,
    chunk_align: int = CHUNK_ALIGN_DEFAULT,
) -> int:
    """Maximum tile/chunk-aligned context length fitting natively in `e75` 8 GiB DRAM.

    Matches `KV-CACHE-MEMORY-MATH.md`:
      - `max_safe_ctx_e75(3.98, 144.0, B=1)`  -> `18,176` (cleanly supports `16,384`)
      - `max_safe_ctx_e75(3.98, 144.0, B=4)`  ->  `4,352` (cleanly supports  `4,096`)
      - `max_safe_ctx_e75(3.98, 144.0, B=8)`  ->  `2,048`
      - `max_safe_ctx_e75(3.98, 144.0, B=16)` ->  `1,024`
      - `max_safe_ctx_e75(3.98, 144.0, B=32)` ->    `512`
      - `max_safe_ctx_e75(0.55, 112.0, B=1)`  -> `55,552` (cleanly supports `40,960`)
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if kv_kib_per_tok <= 0:
        raise ValueError(f"kv_kib_per_tok must be > 0, got {kv_kib_per_tok}")
    avail_kib = max(0.0, (dram_budget_gib - weights_gib) * 1024.0 * 1024.0)
    raw_ctx = int(avail_kib // (batch_size * kv_kib_per_tok))
    return max(chunk_align, (raw_ctx // chunk_align) * chunk_align)


@dataclass(frozen=True)
class KVStrategy:
    """Resolved KV-cache placement and chunking strategy for `Qwen3E75Engine`."""

    requested_mode: str         # "auto" | "on_device" | "host_ram"
    active_mode: str            # "on_device" | "host_ram"
    cold_attn_backend: str      # "none" | "host_avx512" | "pcie_stream"
    max_seq_len: int            # Total logical context window (e.g., 8192, 16384, 32768, 40960)
    batch_size: int
    chunk_size: int             # Prefill chunk size (tile-aligned, default 256)
    page_size: int              # Host cold page size (multiple of chunk_size, e.g. 512 or 1024)
    hot_window_tokens: int      # Tokens resident in e75 DRAM (== max_seq_len if on_device)
    cold_capacity_tokens: int   # Max tokens offloaded to Host DDR5 RAM (0 if on_device)
    safe_on_device_ctx: int     # Auto-sized native e75 DRAM context ceiling
    estimated_weights_gib: float
    estimated_device_kv_gib: float
    estimated_host_kv_gib: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "requested_mode": self.requested_mode,
            "active_mode": self.active_mode,
            "cold_attn_backend": self.cold_attn_backend,
            "max_seq_len": self.max_seq_len,
            "batch_size": self.batch_size,
            "chunk_size": self.chunk_size,
            "page_size": self.page_size,
            "hot_window_tokens": self.hot_window_tokens,
            "cold_capacity_tokens": self.cold_capacity_tokens,
            "safe_on_device_ctx": self.safe_on_device_ctx,
            "estimated_weights_gib": round(self.estimated_weights_gib, 3),
            "estimated_device_kv_gib": round(self.estimated_device_kv_gib, 3),
            "estimated_host_kv_gib": round(self.estimated_host_kv_gib, 3),
        }


def select_kv_strategy(
    *,
    weights_gib: float,
    kv_kib_per_tok: float,
    max_seq_len: int,
    batch_size: int = 1,
    kv_offload: str = "auto",
    cold_attn_backend: str = "host_avx512",
    chunk_size: int = 256,
    page_size: int = 512,
    hot_window_tokens: int = 4096,
    dram_budget_gib: float = E75_SAFE_DRAM_BUDGET_GIB,
) -> KVStrategy:
    """Resolve whether KV cache stays 100% on-device or tiers across e75 DRAM + Host RAM."""
    if kv_offload not in ("auto", "on_device", "host_ram"):
        raise ValueError(f"Unsupported kv_offload={kv_offload!r}; expected 'auto', 'on_device', or 'host_ram'")
    if cold_attn_backend not in ("host_avx512", "pcie_stream"):
        raise ValueError(
            f"Unsupported cold_attn_backend={cold_attn_backend!r}; expected 'host_avx512' or 'pcie_stream'"
        )
    if chunk_size % TILE_SIZE != 0 or chunk_size < TILE_SIZE:
        raise ValueError(f"chunk_size={chunk_size} must be a positive multiple of {TILE_SIZE}")
    if page_size % chunk_size != 0 or page_size < chunk_size:
        raise ValueError(f"page_size={page_size} must be a positive multiple of chunk_size={chunk_size}")

    safe_ctx = max_safe_ctx_e75(
        weights_gib=weights_gib,
        kv_kib_per_tok=kv_kib_per_tok,
        batch_size=batch_size,
        dram_budget_gib=dram_budget_gib,
        chunk_align=chunk_size,
    )

    if kv_offload == "on_device":
        est_kv_gib = (batch_size * max_seq_len * kv_kib_per_tok) / (1024.0 * 1024.0)
        if weights_gib + est_kv_gib > E75_DRAM_CAPACITY_GIB - 0.35:
            raise ValueError(
                f"kv_offload='on_device' cannot fit max_seq_len={max_seq_len}, B={batch_size} on e75 "
                f"(weights={weights_gib:.2f} GiB + KV={est_kv_gib:.2f} GiB > 7.65 GiB). "
                f"Safe on-device ceiling is {safe_ctx} tokens; use kv_offload='auto' or 'host_ram'."
            )
        active_mode = "on_device"
    elif kv_offload == "host_ram":
        active_mode = "host_ram"
    else:
        active_mode = "on_device" if max_seq_len <= safe_ctx else "host_ram"

    if active_mode == "on_device":
        dev_kv_gib = (batch_size * max_seq_len * kv_kib_per_tok) / (1024.0 * 1024.0)
        return KVStrategy(
            requested_mode=kv_offload,
            active_mode="on_device",
            cold_attn_backend="none",
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            chunk_size=chunk_size,
            page_size=page_size,
            hot_window_tokens=max_seq_len,
            cold_capacity_tokens=0,
            safe_on_device_ctx=safe_ctx,
            estimated_weights_gib=weights_gib,
            estimated_device_kv_gib=dev_kv_gib,
            estimated_host_kv_gib=0.0,
        )

    if batch_size != 1:
        raise ValueError(
            f"Tiered Host-RAM KV offloading currently targets single-user long-context (batch_size=1), "
            f"got batch_size={batch_size}. For batched B={batch_size}, safe on-device ctx is {safe_ctx}."
        )

    # Cap hot window so it stays comfortably below safe_ctx and aligned to page_size
    eff_hot = min(hot_window_tokens, max(page_size, (safe_ctx // page_size) * page_size))
    eff_hot = max(page_size, (eff_hot // page_size) * page_size)
    if eff_hot >= max_seq_len:
        # Even if user explicitly requested host_ram for a shorter test context (e.g. 2K/4K test),
        # keep at least 1 page hot and leave room to exercise cold offloading!
        eff_hot = min(eff_hot, max(page_size, (max_seq_len // 2 // page_size) * page_size))
        eff_hot = max(chunk_size, eff_hot)

    cold_cap = max(0, max_seq_len - eff_hot)
    dev_kv_gib = (eff_hot * kv_kib_per_tok) / (1024.0 * 1024.0)
    host_kv_gib = (cold_cap * kv_kib_per_tok) / (1024.0 * 1024.0)
    return KVStrategy(
        requested_mode=kv_offload,
        active_mode="host_ram",
        cold_attn_backend=cold_attn_backend,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        chunk_size=chunk_size,
        page_size=page_size,
        hot_window_tokens=eff_hot,
        cold_capacity_tokens=cold_cap,
        safe_on_device_ctx=safe_ctx,
        estimated_weights_gib=weights_gib,
        estimated_device_kv_gib=dev_kv_gib,
        estimated_host_kv_gib=host_kv_gib,
    )


# ---------------------------------------------------------------------------
# 2. Exact FP32 Log-Sum-Exp Online-Softmax Attention Algebra
# ---------------------------------------------------------------------------

def merge_online_softmax(
    o1: torch.Tensor,
    m1: torch.Tensor,
    l1: torch.Tensor,
    o2: torch.Tensor,
    m2: torch.Tensor,
    l2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mathematically exact log-sum-exp online-softmax merge of two disjoint KV partitions.

    Inputs:
      - `o1, o2`: normalized attention outputs of shape `(..., D)`
      - `m1, m2`: row-wise max attention logits of shape `(..., 1)` (may be `-inf` if empty)
      - `l1, l2`: row-wise exp-sums `sum(exp(s - m))` of shape `(..., 1)` (may be `0.0` if empty)

    Returns `(o_merged, m_merged, l_merged)` in float32, exact to floating-point precision:
      `m = max(m1, m2)`
      `a1 = l1 * exp(m1 - m)`, `a2 = l2 * exp(m2 - m)`
      `l = a1 + a2`
      `o = (a1 * o1 + a2 * o2) / l`
    """
    o1_f, m1_f, l1_f = o1.float(), m1.float(), l1.float()
    o2_f, m2_f, l2_f = o2.float(), m2.float(), l2.float()

    m = torch.maximum(m1_f, m2_f)
    # Guard against (-inf) - (-inf) = NaN when both partitions are empty on a padded row
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    a1 = torch.where(l1_f > 0.0, l1_f * torch.exp(m1_f - safe_m), torch.zeros_like(l1_f))
    a2 = torch.where(l2_f > 0.0, l2_f * torch.exp(m2_f - safe_m), torch.zeros_like(l2_f))
    l = a1 + a2
    safe_l = torch.where(l > 0.0, l, torch.ones_like(l))
    o = (a1 * o1_f + a2 * o2_f) / safe_l
    return o, m, l


def online_softmax_merge_unnormalized(
    num1: torch.Tensor,
    m1: torch.Tensor,
    l1: torch.Tensor,
    num2: torch.Tensor,
    m2: torch.Tensor,
    l2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Online-softmax merge keeping unnormalized numerators `num = sum(exp(s - m) * V)`."""
    n1_f, m1_f, l1_f = num1.float(), m1.float(), l1.float()
    n2_f, m2_f, l2_f = num2.float(), m2.float(), l2.float()

    m = torch.maximum(m1_f, m2_f)
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    s1 = torch.where(l1_f > 0.0, torch.exp(m1_f - safe_m), torch.zeros_like(l1_f))
    s2 = torch.where(l2_f > 0.0, torch.exp(m2_f - safe_m), torch.zeros_like(l2_f))
    l = l1_f * s1 + l2_f * s2
    num = n1_f * s1 + n2_f * s2
    return num, m, l


def gqa_block_attention_stats(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    causal_offset: Optional[int] = None,
    valid_kv_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact `(O, m, l)` for a single GQA KV block on CPU (FP32 stats).

    Shapes:
      - `q`: `(n_q, S_q, D)`
      - `k`: `(n_kv, S_k, D)`
      - `v`: `(n_kv, S_k, D)`
    If `causal_offset` is not None, query index `i` (absolute pos `causal_offset + i`)
    attends only to key index `j <= causal_offset + i` (within this block, `j` is assumed
    at absolute position `block_start + j`, so pass `causal_offset = q_start - k_start`).
    """
    n_q, s_q, d = q.shape
    n_kv, s_k, _ = k.shape
    groups = n_q // n_kv

    if valid_kv_len is not None and valid_kv_len < s_k:
        k = k[:, :valid_kv_len, :]
        v = v[:, :valid_kv_len, :]
        s_k = valid_kv_len

    if s_k == 0:
        o = torch.zeros((n_q, s_q, d), dtype=torch.float32)
        m = torch.full((n_q, s_q, 1), float("-inf"), dtype=torch.float32)
        l = torch.zeros((n_q, s_q, 1), dtype=torch.float32)
        return o, m, l

    # Fold GQA groups into batch-matmul M dimension: [n_kv, groups * S_q, D]
    q_b = q.to(k.dtype).reshape(n_kv, groups * s_q, d)
    scores = torch.bmm(q_b, k.transpose(1, 2)).float() * scale  # [n_kv, groups*S_q, S_k]
    scores = scores.view(n_q, s_q, s_k)

    if causal_offset is not None:
        q_pos = torch.arange(s_q, dtype=torch.long).unsqueeze(1) + causal_offset
        k_pos = torch.arange(s_k, dtype=torch.long).unsqueeze(0)
        mask = k_pos > q_pos  # True where masked out
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))

    m = scores.max(dim=-1, keepdim=True).values  # [n_q, S_q, 1]
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.where(torch.isfinite(scores), torch.exp(scores - safe_m), torch.zeros_like(scores))
    l = p.sum(dim=-1, keepdim=True)  # [n_q, S_q, 1]

    p_b = p.to(v.dtype).reshape(n_kv, groups * s_q, s_k)
    num = torch.bmm(p_b, v).float().view(n_q, s_q, d)
    safe_l = torch.where(l > 0.0, l, torch.ones_like(l))
    o = num / safe_l
    return o, m, l


def chunked_causal_attention_pt(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Exact blockwise FlashAttention-2 reference over `(n_q, S, D)` / `(n_kv, S, D)`."""
    n_q, seq_len, d = q.shape
    outputs: List[torch.Tensor] = []

    for q_start in range(0, seq_len, chunk_size):
        q_end = min(seq_len, q_start + chunk_size)
        q_c = q[:, q_start:q_end, :]
        s_q = q_end - q_start

        o_acc = torch.zeros((n_q, s_q, d), dtype=torch.float32)
        m_acc = torch.full((n_q, s_q, 1), float("-inf"), dtype=torch.float32)
        l_acc = torch.zeros((n_q, s_q, 1), dtype=torch.float32)

        for k_start in range(0, q_end, chunk_size):
            k_end = min(q_end, k_start + chunk_size)
            k_c = k[:, k_start:k_end, :]
            v_c = v[:, k_start:k_end, :]
            # Strictly prior blocks are non-causal; diagonal block uses causal_offset = q_start - k_start
            c_off = None if k_end <= q_start else (q_start - k_start)
            o_b, m_b, l_b = gqa_block_attention_stats(q_c, k_c, v_c, scale=scale, causal_offset=c_off)
            o_acc, m_acc, l_acc = merge_online_softmax(o_acc, m_acc, l_acc, o_b, m_b, l_b)

        outputs.append(o_acc)
    return torch.cat(outputs, dim=1)


# ---------------------------------------------------------------------------
# 3. Tiered Host-RAM ("System VRAM") Cold Paged KV-Cache Store
# ---------------------------------------------------------------------------

class HostColdPageStore:
    """Per-layer paged `bfloat16` KV store residing in Host DDR5 RAM.

    Each layer holds an ordered list of contiguous `bfloat16` pages:
      - `k_pages[layer][p]`: shape `(n_kv, page_tokens, head_dim)`
      - `v_pages[layer][p]`: shape `(n_kv, page_tokens, head_dim)`

    Because cold pages ALWAYS hold strictly older tokens (`[0, cold_len)`) than
    the hot on-device window (`[cold_len, cur_pos]`), attention over cold pages is
    100% non-causal for both chunked prefill and decode!
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = 512,
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.k_pages: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
        self.v_pages: List[List[torch.Tensor]] = [[] for _ in range(num_layers)]
        self._cold_tokens: List[int] = [0 for _ in range(num_layers)]
        self._total_bytes: int = 0

    def reset(self) -> None:
        """Clear all cold pages for a new conversation/prompt."""
        for idx in range(self.num_layers):
            self.k_pages[idx].clear()
            self.v_pages[idx].clear()
            self._cold_tokens[idx] = 0
        self._total_bytes = 0

    def num_cold_tokens(self, layer_idx: int = 0) -> int:
        return self._cold_tokens[layer_idx]

    def num_cold_pages(self, layer_idx: int = 0) -> int:
        return len(self.k_pages[layer_idx])

    def host_ram_bytes(self) -> int:
        return self._total_bytes

    def host_ram_gb(self) -> float:
        return self._total_bytes / (1024.0 ** 3)

    def append_cold_page(
        self,
        layer_idx: int,
        k_page: torch.Tensor,
        v_page: torch.Tensor,
    ) -> None:
        """Append one cold KV page `(n_kv, page_tokens, head_dim)` in Host DDR5 `bfloat16`."""
        kp = k_page.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        vp = v_page.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        if kp.ndim != 3 or vp.ndim != 3 or kp.shape != vp.shape:
            raise ValueError(f"Expected 3D matching (n_kv, P, hd) tensors, got {kp.shape} and {vp.shape}")
        if kp.shape[0] != self.num_kv_heads or kp.shape[2] != self.head_dim:
            raise ValueError(
                f"Expected n_kv={self.num_kv_heads}, hd={self.head_dim}, got {kp.shape}"
            )
        self.k_pages[layer_idx].append(kp)
        self.v_pages[layer_idx].append(vp)
        self._cold_tokens[layer_idx] += int(kp.shape[1])
        self._total_bytes += (kp.numel() + vp.numel()) * 2

    def append_cold_sequence(
        self,
        layer_idx: int,
        k_seq: torch.Tensor,
        v_seq: torch.Tensor,
    ) -> int:
        """Slice a cold prefix `(n_kv, S_cold, head_dim)` into `page_size` host-RAM pages."""
        seq_len = int(k_seq.shape[1])
        added = 0
        for start in range(0, seq_len, self.page_size):
            end = min(seq_len, start + self.page_size)
            self.append_cold_page(layer_idx, k_seq[:, start:end, :], v_seq[:, start:end, :])
            added += 1
        return added

    def iter_cold_pages(self, layer_idx: int) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Yield `(k_page, v_page)` pairs for streaming (`pcie_stream`) or inspection."""
        yield from zip(self.k_pages[layer_idx], self.v_pages[layer_idx])

    @torch.no_grad()
    def attend_host_avx512(
        self,
        layer_idx: int,
        q: torch.Tensor,
        scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact vectorized Host-RAM paged GQA online-softmax attention over all cold pages.

        Args:
          - `q`: query tensor of shape `(n_q, S_q, head_dim)` (for decode `S_q = 1`).
          - `scale`: `1 / sqrt(head_dim)`.

        Returns:
          - `(o_cold, m_cold, l_cold)` in FP32 with shapes `(n_q, S_q, head_dim)`,
            `(n_q, S_q, 1)`, `(n_q, S_q, 1)`. If no cold pages exist for `layer_idx`,
            returns `(zeros, -inf, zeros)` which is the exact identity element for
            `merge_online_softmax`.
        """
        n_q, s_q, d = q.shape
        if self._cold_tokens[layer_idx] == 0:
            return (
                torch.zeros((n_q, s_q, d), dtype=torch.float32),
                torch.full((n_q, s_q, 1), float("-inf"), dtype=torch.float32),
                torch.zeros((n_q, s_q, 1), dtype=torch.float32),
            )

        n_kv = self.num_kv_heads
        groups = n_q // n_kv
        q_bf16 = q.detach().to(device="cpu", dtype=torch.bfloat16).reshape(n_kv, groups * s_q, d).contiguous()

        m_acc = torch.full((n_kv, groups * s_q, 1), float("-inf"), dtype=torch.float32)
        l_acc = torch.zeros((n_kv, groups * s_q, 1), dtype=torch.float32)
        num_acc = torch.zeros((n_kv, groups * s_q, d), dtype=torch.float32)

        for kp, vp in zip(self.k_pages[layer_idx], self.v_pages[layer_idx]):
            # Fast AVX-512 BF16 batched GEMM: [n_kv, groups*S_q, D] @ [n_kv, D, P] -> [n_kv, groups*S_q, P]
            scores = torch.bmm(q_bf16, kp.transpose(1, 2)).float() * scale
            m_page = scores.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_acc, m_page)

            alpha_old = torch.where(
                torch.isfinite(m_acc), torch.exp(m_acc - m_new), torch.zeros_like(m_acc)
            )
            probs = torch.exp(scores - m_new)
            l_acc = l_acc * alpha_old + probs.sum(dim=-1, keepdim=True)
            num_acc = num_acc * alpha_old + torch.bmm(probs.to(torch.bfloat16), vp).float()
            m_acc = m_new

        safe_l = torch.where(l_acc > 0.0, l_acc, torch.ones_like(l_acc))
        o_cold = (num_acc / safe_l).view(n_q, s_q, d)
        return o_cold, m_acc.view(n_q, s_q, 1), l_acc.view(n_q, s_q, 1)

    def summary(self) -> Dict[str, object]:
        return {
            "num_layers": self.num_layers,
            "page_size": self.page_size,
            "cold_tokens_per_layer": self._cold_tokens[0] if self._cold_tokens else 0,
            "cold_pages_per_layer": len(self.k_pages[0]) if self.k_pages else 0,
            "host_ram_mb": round(self._total_bytes / (1024.0 * 1024.0), 2),
            "host_ram_gb": round(self.host_ram_gb(), 3),
        }
