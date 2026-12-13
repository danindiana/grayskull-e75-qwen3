"""Native Tenstorrent Grayskull e75 (`device_id=1`) `ttnn` Inference Engine for
DeepSeek-R1-Distill-Qwen-7B (`deepseek-r1:7b-qwen-distill-q8_0`, Qwen2 architecture).

Built for `tt-metal v0.55.0` on Grayskull e75 (`11x8 = 88` worker cores, `1000 MHz`, `8.0 GiB` DRAM):
  - Architecture: Qwen2 (`28` layers, `hidden=3584`, `intermediate=18944`, `28Q/4KV` GQA,
    `head_dim=128`, `vocab=152,064`, `rope_theta=10000.0`, `rms_norm_eps=1e-6`, untied `output.weight`).
  - Exact Qwen2 hardware adaptations:
      * Fused QKV linear + Qwen2 QKV projection biases (`attn_q/k/v.bias`) via `ttnn.linear`.
      * NO per-head QK-Norm; RoPE (`theta=10,000`) applied directly to Q and K.
      * Numeric-stable softmax (`ttnn.mul + ttnn.add + ttnn.softmax(..., numeric_stable=True)`)
        instead of `ttnn.scale_mask_softmax_in_place` — critical because Qwen2's giant QKV
        biases (`|b_k|=178, |b_q|=50`) push `Q·K^T / sqrt(128)` to `+3,240`, overflowing
        non-stable `exp(x)` on Grayskull (`PCC = 0.05` -> NaN/gibberish without this fix!).
      * Untied 4-chunk LM head (`4 x 38,016 = 152,064`, exact tile multiple of 32).
  - Exact KV-Cache Memory Math (`56 KiB/tok` in `bfloat16` — `2.57x` smaller than Qwen3-4B!):
      * `28 layers x 2 (K,V) x 4 KV heads x 128 head_dim x 2 B = 57,344 B/tok = 56 KiB/tok`.
      * With `bfp4_mlp` weights (`~4.35 GiB` resident on `e75`), native on-device `e75` DRAM
        comfortably holds:
          - `B=1, ctx=8,192`  : `0.44 GiB` KV -> `~4.79 GiB / 8.00 GiB` (`3.21 GiB` free)
          - `B=1, ctx=16,384` : `0.88 GiB` KV -> `~5.23 GiB / 8.00 GiB` (`2.77 GiB` free)
          - `B=1, ctx=32,768` : `1.75 GiB` KV -> `~6.10 GiB / 8.00 GiB` (`1.90 GiB` free)
          - `B=32, ctx=512`   : `0.88 GiB` KV -> `~5.23 GiB / 8.00 GiB` (`2.77 GiB` free)
          - `B=32, ctx=1,024` : `1.75 GiB` KV -> `~6.10 GiB / 8.00 GiB` (`1.90 GiB` free)
  - Long Working Context + Host-RAM ("System VRAM") Paged KV-Cache Offloading:
      * Chunked prefill (`C=256`, tile-aligned) + extended RoPE tables up to `65,536` tokens,
        never overflowing Grayskull's `1 MiB` per-core L1 SRAM.
      * Paged KV storage (`kv_page_size=1024` tokens/page, `56 MiB/page` across 28 layers) with
        `kv_offload in ("auto", "on_device", "host_ram")`:
          - Keeps 100% of 7.62B model weights resident on `e75` DRAM.
          - Keeps hot KV pages on `e75` DRAM (up to `on_device_kv_tokens`), evicting older
            completed pages to contiguous `bfloat16` Host-RAM pages (`61.95 GB` host RAM).
          - Merges hot on-device KV blocks and cold Host-RAM KV pages via mathematically exact
            online-softmax Log-Sum-Exp (LSE) reduction (`PCC >= 0.9999` vs monolithic FP32).
  - Hardware safety guards:
      * Strictly pins `device_id=1` and verifies Grayskull `e75` `11x8` (`88` cores) grid.
      * Persistent `bfloat16` KV cache (required by Grayskull `tt-metal #12931`).
      * Uses `group_attn_matmul` (batched `B=1..32`) and `matmul` / blockwise LSE (`B=1`),
        avoiding `scaled_dot_product_attention_decode` (fails JIT on Grayskull `v0.55.0`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import ttnn

from qwen2_gguf import (
    DEFAULT_DEEPSEEK_MODEL,
    DeepSeekR1Tokenizer,
    GGUFReader,
    Qwen2Config,
    get_qwen2_config,
    parse_deepseek_response,
    precompute_rope_cos_sin,
)

TILE_SIZE = 32
LM_HEAD_NUM_CHUNKS = 4  # 152064 / 4 = 38016 = 1188 * 32 (exact tile multiple!)
DEFAULT_PREFILL_CHUNK = 256
DEFAULT_KV_PAGE_SIZE = 1024
DEFAULT_SAFE_DRAM_BUDGET_GIB = 6.5
KV_BYTES_PER_TOK_DEEPSEEK_7B = 28 * 2 * 4 * 128 * 2  # 57,344 B = 56 KiB/tok


def _round_up(n: int, mult: int) -> int:
    return ((n + mult - 1) // mult) * mult


def _round_up_tile(n: int) -> int:
    return _round_up(n, TILE_SIZE)


def _bytes_per_elem(dtype: ttnn.DataType) -> float:
    if dtype == ttnn.bfloat16:
        return 2.0
    if dtype == ttnn.bfloat8_b:
        return 1088.0 / 1024.0
    if dtype == ttnn.bfloat4_b:
        return 576.0 / 1024.0
    if dtype == ttnn.float32:
        return 4.0
    return 2.0


def max_safe_on_device_kv_tokens(
    weights_gib: float,
    kv_bytes_per_tok: int,
    batch_size: int = 1,
    dram_budget_gib: float = DEFAULT_SAFE_DRAM_BUDGET_GIB,
    align: int = DEFAULT_KV_PAGE_SIZE,
) -> int:
    """Compute maximum tile/page-aligned on-device KV tokens fitting under `dram_budget_gib`."""
    avail_bytes = max(0.0, (dram_budget_gib - weights_gib) * (1024.0 ** 3))
    per_step_bytes = float(max(1, batch_size) * kv_bytes_per_tok)
    raw = int(avail_bytes // per_step_bytes)
    aligned = (raw // align) * align
    return max(align, aligned)


# ---------------------------------------------------------------------------
# Exact Online-Softmax LSE Attention Primitives (Mathematically Exact Merge)
# ---------------------------------------------------------------------------

def online_lse_merge(
    state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    m_b: torch.Tensor,
    l_b: torch.Tensor,
    o_b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mathematically exact online-softmax LSE merge of `(m, l, O)` across disjoint KV blocks.

    All tensors are float32:
      - `m_b`: `(B, H, Q, 1)` block row-wise max score
      - `l_b`: `(B, H, Q, 1)` block row-wise `sum(exp(score - m_b))`
      - `o_b`: `(B, H, Q, D)` block unnormalized numerator `exp(score - m_b) @ V_b`
    """
    if state is None:
        return (m_b, l_b, o_b)
    m, l, o = state
    m_new = torch.maximum(m, m_b)
    alpha = torch.exp(m - m_new)
    beta = torch.exp(m_b - m_new)
    l_new = alpha * l + beta * l_b
    o_new = alpha * o + beta * o_b
    return (m_new, l_new, o_new)


@torch.no_grad()
def cpu_block_lse_attention(
    q_f32: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    *,
    scale: float,
    num_kv_groups: int,
    causal_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP32 `(m_b, l_b, O_b)` for query `(1, H_q, Q, D)` against a KV page `(H_kv, K, D)`.

    Uses contiguous 3D `torch.bmm` over `(H_kv, G*Q, D) @ (H_kv, D, K)` to avoid 5D broadcast overhead.
    """
    bsz, n_q, q_len, hd = q_f32.shape
    n_kv = n_q // num_kv_groups
    k_len = k_bf16.shape[1]

    q_flat = q_f32.reshape(n_kv, num_kv_groups * q_len, hd)
    k_f = k_bf16.float()  # (H_kv, K, D)
    v_f = v_bf16.float()  # (H_kv, K, D)

    scores = torch.bmm(q_flat, k_f.transpose(1, 2)) * scale  # (H_kv, G*Q, K)
    scores = scores.view(bsz, n_q, q_len, k_len)
    if causal_mask is not None:
        scores = scores + causal_mask
    m_b = scores.max(dim=-1, keepdim=True).values
    ex = torch.exp(scores - m_b)
    l_b = ex.sum(dim=-1, keepdim=True)
    o_b = torch.bmm(ex.view(n_kv, num_kv_groups * q_len, k_len), v_f).view(bsz, n_q, q_len, hd)
    return m_b, l_b, o_b


@dataclass
class Qwen2LayerWeightsTT:
    attn_norm: ttnn.Tensor
    w_qkv: ttnn.Tensor
    b_qkv: Optional[ttnn.Tensor]
    w_o: ttnn.Tensor
    ffn_norm: ttnn.Tensor
    w_gate: ttnn.Tensor
    w_up: ttnn.Tensor
    w_down: ttnn.Tensor


@dataclass
class GenerationResult:
    prompt_tokens: int
    completion_tokens: int
    generated_ids: List[int]
    text: str
    thinking: str
    answer: str
    prefill_ms: float
    decode_ms: float
    total_ms: float
    decode_tok_s: float
    prefill_tok_s: float


class DeepSeekR1E75Engine:
    """Native Tenstorrent Grayskull e75 `ttnn` inference engine for DeepSeek-R1-Distill-Qwen-7B."""

    VALID_PROFILES = ("bfp4_mlp", "bfp4_mlp_hifi4", "bfp4_all", "bfp8")
    VALID_KV_OFFLOAD = ("auto", "on_device", "host_ram")
    VALID_ATTN_MODES = ("on_device", "fp32_lse")

    def __init__(
        self,
        model_name: str = DEFAULT_DEEPSEEK_MODEL,
        *,
        device_id: int = 1,
        weight_profile: str = "bfp4_mlp",
        max_batch_size: int = 1,
        max_seq_len: int = 16384,
        kv_offload: str = "auto",
        on_device_kv_tokens: Optional[int] = None,
        prefill_chunk_size: int = DEFAULT_PREFILL_CHUNK,
        kv_page_size: int = DEFAULT_KV_PAGE_SIZE,
        attn_mode: str = "on_device",
        lm_head_chunks: int = LM_HEAD_NUM_CHUNKS,
        verify_e75_grid: bool = True,
        device: Optional[Any] = None,
        cache_dir: Optional[str | Path] = None,
    ):
        if weight_profile not in self.VALID_PROFILES:
            raise ValueError(
                f"Unsupported weight_profile={weight_profile!r}; expected one of {self.VALID_PROFILES}"
            )
        if kv_offload not in self.VALID_KV_OFFLOAD:
            raise ValueError(
                f"Unsupported kv_offload={kv_offload!r}; expected one of {self.VALID_KV_OFFLOAD}"
            )
        if attn_mode not in self.VALID_ATTN_MODES:
            raise ValueError(
                f"Unsupported attn_mode={attn_mode!r}; expected one of {self.VALID_ATTN_MODES}"
            )
        if device_id != 1 and verify_e75_grid:
            raise RuntimeError(
                f"Safety guard: DeepSeekR1E75Engine is pinned to Grayskull e75 (device_id=1); got device_id={device_id}."
            )
        if max_batch_size not in (1, 32):
            max_batch_size = 32 if max_batch_size > 1 else 1
        if prefill_chunk_size % TILE_SIZE != 0 or prefill_chunk_size < TILE_SIZE:
            raise ValueError(f"prefill_chunk_size={prefill_chunk_size} must be a positive multiple of {TILE_SIZE}")
        if kv_page_size % prefill_chunk_size != 0:
            raise ValueError(
                f"kv_page_size={kv_page_size} must be a multiple of prefill_chunk_size={prefill_chunk_size}"
            )
        if max_seq_len % TILE_SIZE != 0:
            max_seq_len = _round_up_tile(max_seq_len)

        if weight_profile == "bfp8" and max_batch_size > 1:
            raise ValueError(
                "weight_profile='bfp8' uses ~7.00 GiB for 7.6B weights on 8.0 GiB e75 DRAM and only "
                "supports max_batch_size=1. Use weight_profile='bfp4_mlp' (~4.35 GiB weights) for batched decode."
            )
        if max_batch_size > 1 and kv_offload == "host_ram":
            raise ValueError("Host-RAM paged KV offloading is supported for single-user long-context (max_batch_size=1).")

        self.model_name = model_name
        self.device_id = device_id
        self.weight_profile = weight_profile
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.kv_offload_requested = kv_offload
        self.prefill_chunk_size = prefill_chunk_size
        self.kv_page_size = kv_page_size
        self.attn_mode = attn_mode
        self.lm_head_chunks = lm_head_chunks
        self._owns_device = device is None
        self.device = device
        self._closed = False

        # Shared per-dtype disk cache so attention/norm/embed are reused across profiles
        self.cache_root: Optional[Path] = None
        self.safe_model = model_name.replace(":", "_").replace("/", "_")
        if cache_dir is not None:
            self.cache_root = Path(cache_dir) / self.safe_model
            self.cache_root.mkdir(parents=True, exist_ok=True)

        self.dram_bytes: Dict[str, int] = {
            "attention_weights": 0,
            "mlp_weights": 0,
            "norm_bias_and_rope": 0,
            "lm_head_weights": 0,
            "kv_cache": 0,
        }

        t0 = time.perf_counter()
        if self.device is None:
            self.device = ttnn.open_device(device_id=self.device_id)

        grid = self.device.compute_with_storage_grid_size()
        self.grid_coord = grid
        self.core_grid = ttnn.CoreGrid(y=grid.y, x=grid.x)
        if verify_e75_grid:
            if not (grid.x == 11 and grid.y == 8):
                self.close()
                raise RuntimeError(
                    f"Safety guard tripped: expected Grayskull e75 11x8 (88 cores) on device_id={device_id}, "
                    f"but got {grid.x}x{grid.y} ({grid.x * grid.y} cores)."
                )
        self.device.enable_program_cache()

        # Select per-component dtypes & compute configs
        self.attn_weight_dtype = ttnn.bfloat8_b
        self.mlp_weight_dtype = (
            ttnn.bfloat8_b if weight_profile == "bfp8" else ttnn.bfloat4_b
        )
        self.lm_head_dtype = (
            ttnn.bfloat4_b if weight_profile == "bfp4_all" else ttnn.bfloat8_b
        )

        attn_fid = (
            ttnn.MathFidelity.HiFi4
            if weight_profile == "bfp4_mlp_hifi4"
            else ttnn.MathFidelity.HiFi2
        )
        self.attn_compute_cfg = ttnn.GrayskullComputeKernelConfig(
            math_fidelity=attn_fid,
            math_approx_mode=False,
        )
        self.attn_hifi4_cfg = ttnn.GrayskullComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
        )
        self.mlp_compute_cfg = ttnn.GrayskullComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
        )
        self.lm_head_compute_cfg = ttnn.GrayskullComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
        )

        # Load GGUF weights layer-by-layer directly onto Grayskull e75 DRAM
        with GGUFReader(model_name) as reader:
            self.gguf_path: Path = reader.path
            self.cfg: Qwen2Config = get_qwen2_config(reader)
            self.tokenizer: DeepSeekR1Tokenizer = DeepSeekR1Tokenizer.from_gguf_metadata(
                reader.metadata
            )
            self.gguf_tensor_types = reader.tensor_type_summary()

            # Host bfloat16 input token embedding (saves ~1.09 GiB e75 DRAM!)
            embed_cache = (self.cache_root / "embed_tokens_bf16.pt") if self.cache_root else None
            if embed_cache is not None and embed_cache.is_file():
                self.embed_tokens_host = torch.load(embed_cache, map_location="cpu")
            else:
                embed_f32 = reader.read_tensor_torch("token_embd.weight", dtype=torch.float32)
                self.embed_tokens_host = embed_f32.to(torch.bfloat16).contiguous()
                del embed_f32
                if embed_cache is not None:
                    torch.save(self.embed_tokens_host, embed_cache)

            self._upload_lm_head(reader)

            self.final_norm_w = self._load_or_cache(
                "output_norm",
                lambda: reader.read_tensor_torch("output_norm.weight", dtype=torch.float32).view(1, 1, 1, -1),
                ttnn.bfloat16,
                "norm_bias_and_rope",
            )

            # Extended RoPE tables on device: (1, 1, max_seq_len, head_dim)
            # Even at 65,536 tokens, cos+sin only takes 2 * 65536 * 128 * 2 B = 32 MiB!
            cos_pt, sin_pt = precompute_rope_cos_sin(
                self.cfg.head_dim, self.max_seq_len, self.cfg.rope_theta
            )
            self.cos_pt = cos_pt
            self.sin_pt = sin_pt
            self.cos_tt = self._to_dev(cos_pt[None, None, :, :], ttnn.bfloat16, "norm_bias_and_rope")
            self.sin_tt = self._to_dev(sin_pt[None, None, :, :], ttnn.bfloat16, "norm_bias_and_rope")

            self.layers: List[Qwen2LayerWeightsTT] = []
            for idx in range(self.cfg.num_layers):
                p = f"blk.{idx}"
                attn_norm = self._load_or_cache(
                    f"L{idx}_attn_norm",
                    lambda p=p: reader.read_tensor_torch(f"{p}.attn_norm.weight").view(1, 1, 1, -1),
                    ttnn.bfloat16,
                    "norm_bias_and_rope",
                )
                ffn_norm = self._load_or_cache(
                    f"L{idx}_ffn_norm",
                    lambda p=p: reader.read_tensor_torch(f"{p}.ffn_norm.weight").view(1, 1, 1, -1),
                    ttnn.bfloat16,
                    "norm_bias_and_rope",
                )

                def _make_qkv(p: str = p) -> torch.Tensor:
                    wq = reader.read_tensor_torch(f"{p}.attn_q.weight")
                    wk = reader.read_tensor_torch(f"{p}.attn_k.weight")
                    wv = reader.read_tensor_torch(f"{p}.attn_v.weight")
                    out = torch.cat([wq, wk, wv], dim=0).T.contiguous()[None, None, :, :]
                    del wq, wk, wv
                    return out

                w_qkv = self._load_or_cache(
                    f"L{idx}_w_qkv", _make_qkv, self.attn_weight_dtype, "attention_weights"
                )

                b_qkv: Optional[ttnn.Tensor] = None
                if self.cfg.has_qkv_bias:
                    def _make_b_qkv(p: str = p) -> torch.Tensor:
                        bq = reader.read_tensor_torch(f"{p}.attn_q.bias")
                        bk = reader.read_tensor_torch(f"{p}.attn_k.bias")
                        bv = reader.read_tensor_torch(f"{p}.attn_v.bias")
                        out = torch.cat([bq, bk, bv], dim=0).contiguous().view(1, 1, 1, -1)
                        del bq, bk, bv
                        return out

                    b_qkv = self._load_or_cache(
                        f"L{idx}_b_qkv", _make_b_qkv, ttnn.bfloat16, "norm_bias_and_rope"
                    )

                w_o = self._load_or_cache(
                    f"L{idx}_w_o",
                    lambda p=p: reader.read_tensor_torch(f"{p}.attn_output.weight").T.contiguous()[None, None, :, :],
                    self.attn_weight_dtype,
                    "attention_weights",
                )
                w_gate = self._load_or_cache(
                    f"L{idx}_w_gate",
                    lambda p=p: reader.read_tensor_torch(f"{p}.ffn_gate.weight").T.contiguous()[None, None, :, :],
                    self.mlp_weight_dtype,
                    "mlp_weights",
                )
                w_up = self._load_or_cache(
                    f"L{idx}_w_up",
                    lambda p=p: reader.read_tensor_torch(f"{p}.ffn_up.weight").T.contiguous()[None, None, :, :],
                    self.mlp_weight_dtype,
                    "mlp_weights",
                )
                w_down = self._load_or_cache(
                    f"L{idx}_w_down",
                    lambda p=p: reader.read_tensor_torch(f"{p}.ffn_down.weight").T.contiguous()[None, None, :, :],
                    self.mlp_weight_dtype,
                    "mlp_weights",
                )

                self.layers.append(
                    Qwen2LayerWeightsTT(
                        attn_norm=attn_norm,
                        w_qkv=w_qkv,
                        b_qkv=b_qkv,
                        w_o=w_o,
                        ffn_norm=ffn_norm,
                        w_gate=w_gate,
                        w_up=w_up,
                        w_down=w_down,
                    )
                )

        # Resolve KV-cache storage policy (monolithic batched vs paged long-context + optional host offload)
        self.kv_bytes_per_tok = self.cfg.num_layers * 2 * self.cfg.num_kv_heads * self.cfg.head_dim * 2
        weights_gib = sum(self.dram_bytes.values()) / (1024.0 ** 3)
        safe_dev_tokens = max_safe_on_device_kv_tokens(
            weights_gib,
            self.kv_bytes_per_tok,
            batch_size=self.max_batch_size,
            dram_budget_gib=DEFAULT_SAFE_DRAM_BUDGET_GIB,
            align=self.kv_page_size if self.max_batch_size == 1 else TILE_SIZE,
        )

        # Monolithic batched path (B=32) vs paged single-user long-context path (B=1)
        self._use_paged_kv = self.max_batch_size == 1 and (
            self.max_seq_len > self.kv_page_size
            or kv_offload == "host_ram"
            or on_device_kv_tokens is not None
        )

        if not self._use_paged_kv:
            # Classic monolithic on-device bfloat16 KV cache (B=32 batched or short B=1 <= 1024)
            req_kv_gib = (self.max_batch_size * self.max_seq_len * self.kv_bytes_per_tok) / (1024.0 ** 3)
            if weights_gib + req_kv_gib > 7.45:
                self.close()
                raise ValueError(
                    f"Requested KV cache ({req_kv_gib:.2f} GiB) + weights ({weights_gib:.2f} GiB) "
                    f"exceeds Grayskull e75 safe DRAM ceiling (7.45 / 8.00 GiB)."
                )
            self.kv_offload_active = "on_device"
            self.on_device_kv_tokens = self.max_seq_len
            self.k_caches: List[ttnn.Tensor] = []
            self.v_caches: List[ttnn.Tensor] = []
            self._allocate_monolithic_kv_caches()
            self.dev_sealed_pages: List[List[Tuple[ttnn.Tensor, ttnn.Tensor]]] = []
            self.host_kv_pages: List[List[Tuple[torch.Tensor, torch.Tensor]]] = []
            self.dev_tail_k: List[ttnn.Tensor] = []
            self.dev_tail_v: List[ttnn.Tensor] = []
            self.dev_tail_len: int = 0
            self.total_cached_tokens: int = 0
        else:
            # Paged B=1 KV cache (page_size = 1024 tokens) with optional Host-RAM cold pages
            if kv_offload == "on_device":
                req_kv_gib = (self.max_seq_len * self.kv_bytes_per_tok) / (1024.0 ** 3)
                if weights_gib + req_kv_gib > 7.45:
                    self.close()
                    raise ValueError(
                        f"kv_offload='on_device' cannot fit max_seq_len={self.max_seq_len} "
                        f"({req_kv_gib:.2f} GiB KV + {weights_gib:.2f} GiB weights > 7.45 GiB). "
                        f"Use kv_offload='auto' or 'host_ram'."
                    )
                self.on_device_kv_tokens = _round_up(self.max_seq_len, self.kv_page_size)
                self.kv_offload_active = "on_device"
            elif kv_offload == "host_ram":
                if on_device_kv_tokens is not None:
                    hot = max(self.kv_page_size, _round_up(on_device_kv_tokens, self.kv_page_size))
                else:
                    # Default compact hot window on e75 (e.g., 4096 tokens = 224 MiB) + rest in Host RAM
                    hot = min(4096, safe_dev_tokens, _round_up(self.max_seq_len, self.kv_page_size))
                self.on_device_kv_tokens = max(self.kv_page_size, min(hot, safe_dev_tokens))
                self.kv_offload_active = "host_ram"
            else:  # "auto"
                if on_device_kv_tokens is not None:
                    hot = max(self.kv_page_size, _round_up(on_device_kv_tokens, self.kv_page_size))
                    self.on_device_kv_tokens = min(hot, safe_dev_tokens)
                    self.kv_offload_active = (
                        "host_ram" if self.max_seq_len > self.on_device_kv_tokens else "on_device"
                    )
                elif self.max_seq_len <= safe_dev_tokens:
                    self.on_device_kv_tokens = _round_up(self.max_seq_len, self.kv_page_size)
                    self.kv_offload_active = "on_device"
                else:
                    # Auto-engage Host-RAM offloading with 16K hot window (or safe cap) on e75!
                    self.on_device_kv_tokens = min(16384, safe_dev_tokens)
                    self.kv_offload_active = "host_ram"

            self.max_dev_pages = max(1, self.on_device_kv_tokens // self.kv_page_size)
            self.k_caches = []
            self.v_caches = []
            self.dev_sealed_pages = [[] for _ in range(self.cfg.num_layers)]
            self.host_kv_pages = [[] for _ in range(self.cfg.num_layers)]
            self.dev_tail_k = []
            self.dev_tail_v = []
            self._allocate_paged_tail_buffers()
            self.dev_tail_len = 0
            self.total_cached_tokens = 0
            # Optional host-RAM mirror of hot tail/pages for fast fp32_lse mode
            self._host_hot_mirror_k: List[List[torch.Tensor]] = [[] for _ in range(self.cfg.num_layers)]
            self._host_hot_mirror_v: List[List[torch.Tensor]] = [[] for _ in range(self.cfg.num_layers)]
            self._host_tail_k: List[Optional[torch.Tensor]] = [None] * self.cfg.num_layers
            self._host_tail_v: List[Optional[torch.Tensor]] = [None] * self.cfg.num_layers

        self.attn_scale = 1.0 / math.sqrt(self.cfg.head_dim)
        self.load_time_s = time.perf_counter() - t0
        self._decode_mask_cache: Dict[Tuple[int, Tuple[Any, ...]], ttnn.Tensor] = {}
        self._causal_mask_cache: Dict[int, ttnn.Tensor] = {}

    @staticmethod
    def _dtype_tag(dtype: ttnn.DataType) -> str:
        if dtype == ttnn.bfloat16:
            return "bf16"
        if dtype == ttnn.bfloat8_b:
            return "bfp8"
        if dtype == ttnn.bfloat4_b:
            return "bfp4"
        return str(dtype).split(".")[-1].lower()

    def _account_dram(self, tt_t: ttnn.Tensor, dtype: ttnn.DataType, bucket: str) -> None:
        shape = list(tt_t.shape.with_tile_padding())
        elems = 1
        for d in shape:
            elems *= int(d)
        self.dram_bytes[bucket] += int(math.ceil(elems * _bytes_per_elem(dtype)))

    def _to_dev(
        self,
        t: torch.Tensor,
        dtype: ttnn.DataType,
        bucket: str,
    ) -> ttnn.Tensor:
        src = t.to(torch.bfloat16) if dtype == ttnn.bfloat16 else t
        tt_t = ttnn.from_torch(
            src,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._account_dram(tt_t, dtype, bucket)
        return tt_t

    def _load_or_cache(
        self,
        name: str,
        builder: Any,
        dtype: ttnn.DataType,
        bucket: str,
    ) -> ttnn.Tensor:
        if self.cache_root is not None:
            tag = self._dtype_tag(dtype)
            cache_file = self.cache_root / f"{name}_{tag}.bin"
            if cache_file.is_file():
                tt_t = ttnn.load_tensor(str(cache_file), device=self.device)
                self._account_dram(tt_t, dtype, bucket)
                return tt_t
            t = builder()
            src = t.to(torch.bfloat16) if dtype == ttnn.bfloat16 else t
            tt_host = ttnn.from_torch(src, dtype=dtype, layout=ttnn.TILE_LAYOUT)
            ttnn.dump_tensor(str(cache_file), tt_host)
            tt_t = tt_host.to(self.device, ttnn.DRAM_MEMORY_CONFIG)
            self._account_dram(tt_t, dtype, bucket)
            return tt_t
        t = builder()
        return self._to_dev(t, dtype, bucket)

    def _upload_lm_head(self, reader: GGUFReader) -> None:
        vocab = self.cfg.vocab_size
        chunks = self.lm_head_chunks
        if vocab % chunks != 0:
            raise ValueError(f"vocab_size={vocab} not divisible by lm_head_chunks={chunks}")
        chunk_size = vocab // chunks
        if chunk_size % TILE_SIZE != 0:
            raise ValueError(f"LM head chunk_size={chunk_size} must be a multiple of {TILE_SIZE}")
        self.lm_head_chunk_size = chunk_size
        self.lm_head_weights: List[ttnn.Tensor] = []

        tag = self._dtype_tag(self.lm_head_dtype)
        all_cached = self.cache_root is not None and all(
            (self.cache_root / f"lm_head_c{c}_{tag}.bin").is_file() for c in range(chunks)
        )
        lm_w_f32: Optional[torch.Tensor] = None
        if not all_cached:
            tname = "token_embd.weight" if self.cfg.tie_word_embeddings else "output.weight"
            lm_w_f32 = reader.read_tensor_torch(tname, dtype=torch.float32)

        for c in range(chunks):
            def _make_chunk(c: int = c) -> torch.Tensor:
                assert lm_w_f32 is not None
                return lm_w_f32[c * chunk_size : (c + 1) * chunk_size, :].T.contiguous()[None, None, :, :]

            self.lm_head_weights.append(
                self._load_or_cache(f"lm_head_c{c}", _make_chunk, self.lm_head_dtype, "lm_head_weights")
            )
        if lm_w_f32 is not None:
            del lm_w_f32

    def _allocate_monolithic_kv_caches(self) -> None:
        kv_shape = (
            self.max_batch_size,
            self.cfg.num_kv_heads,
            self.max_seq_len,
            self.cfg.head_dim,
        )
        zeros = torch.zeros(kv_shape, dtype=torch.bfloat16)
        for _ in range(self.cfg.num_layers):
            self.k_caches.append(self._to_dev(zeros, ttnn.bfloat16, "kv_cache"))
            self.v_caches.append(self._to_dev(zeros, ttnn.bfloat16, "kv_cache"))

    def _allocate_paged_tail_buffers(self) -> None:
        tail_shape = (1, self.cfg.num_kv_heads, self.kv_page_size, self.cfg.head_dim)
        zeros = torch.zeros(tail_shape, dtype=torch.bfloat16)
        for _ in range(self.cfg.num_layers):
            self.dev_tail_k.append(self._to_dev(zeros, ttnn.bfloat16, "kv_cache"))
            self.dev_tail_v.append(self._to_dev(zeros, ttnn.bfloat16, "kv_cache"))

    def reset_kv_cache(self) -> None:
        """Free dynamic sealed on-device KV pages and Host-RAM cold KV pages for a new sequence."""
        if not self._use_paged_kv:
            return
        for idx in range(self.cfg.num_layers):
            for kt, vt in self.dev_sealed_pages[idx]:
                try:
                    kt.deallocate(True)
                    vt.deallocate(True)
                except Exception:
                    pass
            self.dev_sealed_pages[idx].clear()
            self.host_kv_pages[idx].clear()
            self._host_hot_mirror_k[idx].clear()
            self._host_hot_mirror_v[idx].clear()
            self._host_tail_k[idx] = None
            self._host_tail_v[idx] = None
        self.dev_tail_len = 0
        self.total_cached_tokens = 0

    def _active_kv_bytes(self) -> Tuple[int, int]:
        """Return `(active_device_kv_bytes, active_host_ram_kv_bytes)`."""
        if not self._use_paged_kv:
            return self.dram_bytes["kv_cache"], 0
        n_dev_sealed = len(self.dev_sealed_pages[0]) if self.dev_sealed_pages else 0
        n_host_pages = len(self.host_kv_pages[0]) if self.host_kv_pages else 0
        # 1 active tail page per layer + sealed on-device pages
        dev_kv = (n_dev_sealed + 1) * self.kv_page_size * self.kv_bytes_per_tok
        host_kv = n_host_pages * self.kv_page_size * self.kv_bytes_per_tok
        return dev_kv, host_kv

    def dram_report(self) -> Dict[str, Any]:
        static_weights_b = (
            self.dram_bytes["attention_weights"]
            + self.dram_bytes["mlp_weights"]
            + self.dram_bytes["norm_bias_and_rope"]
            + self.dram_bytes["lm_head_weights"]
        )
        active_dev_kv_b, active_host_kv_b = self._active_kv_bytes()
        max_dev_kv_b = (
            self.dram_bytes["kv_cache"]
            if not self._use_paged_kv
            else self.on_device_kv_tokens * self.kv_bytes_per_tok
        )
        total_active_b = static_weights_b + active_dev_kv_b
        total_peak_b = static_weights_b + max_dev_kv_b
        breakdown_mb = {
            "attention_weights": round(self.dram_bytes["attention_weights"] / (1024 * 1024), 2),
            "mlp_weights": round(self.dram_bytes["mlp_weights"] / (1024 * 1024), 2),
            "norm_bias_and_rope": round(self.dram_bytes["norm_bias_and_rope"] / (1024 * 1024), 2),
            "lm_head_weights": round(self.dram_bytes["lm_head_weights"] / (1024 * 1024), 2),
            "kv_cache": round(max_dev_kv_b / (1024 * 1024), 2),
            "kv_cache_active_dev": round(active_dev_kv_b / (1024 * 1024), 2),
            "kv_cache_host_ram": round(active_host_kv_b / (1024 * 1024), 2),
        }
        return {
            "device_id": self.device_id,
            "worker_grid": f"{self.grid_coord.x}x{self.grid_coord.y}",
            "worker_cores": int(self.grid_coord.x * self.grid_coord.y),
            "weight_profile": self.weight_profile,
            "attn_dtype": self._dtype_tag(self.attn_weight_dtype),
            "mlp_dtype": self._dtype_tag(self.mlp_weight_dtype),
            "lm_head_dtype": self._dtype_tag(self.lm_head_dtype),
            "attn_mode": self.attn_mode,
            "kv_offload": self.kv_offload_active,
            "kv_kib_per_token": round(self.kv_bytes_per_tok / 1024.0, 2),
            "max_batch_size": self.max_batch_size,
            "max_seq_len": self.max_seq_len,
            "on_device_kv_tokens": self.on_device_kv_tokens,
            "prefill_chunk_size": self.prefill_chunk_size,
            "kv_page_size": self.kv_page_size,
            "active_dev_pages_per_layer": (len(self.dev_sealed_pages[0]) + 1) if self._use_paged_kv else 0,
            "active_host_pages_per_layer": len(self.host_kv_pages[0]) if self._use_paged_kv else 0,
            "breakdown_mb": breakdown_mb,
            "total_allocated_mb": round(total_peak_b / (1024 * 1024), 2),
            "total_allocated_gb": round(total_peak_b / (1024 ** 3), 3),
            "active_allocated_gb": round(total_active_b / (1024 ** 3), 3),
            "host_ram_kv_mb": round(active_host_kv_b / (1024 * 1024), 2),
            "device_dram_capacity_gb": 8.0,
            "headroom_gb": round(8.0 - total_peak_b / (1024 ** 3), 3),
            "load_time_s": round(self.load_time_s, 2),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if getattr(self, "_use_paged_kv", False):
            self.reset_kv_cache()
        for cache_dict in (
            getattr(self, "_decode_mask_cache", {}),
            getattr(self, "_causal_mask_cache", {}),
        ):
            for t in cache_dict.values():
                try:
                    t.deallocate(True)
                except Exception:
                    pass
            cache_dict.clear()
        for lst in (
            getattr(self, "k_caches", []),
            getattr(self, "v_caches", []),
            getattr(self, "dev_tail_k", []),
            getattr(self, "dev_tail_v", []),
            getattr(self, "lm_head_weights", []),
        ):
            for t in lst:
                try:
                    t.deallocate(True)
                except Exception:
                    pass
            lst.clear()
        for lw in getattr(self, "layers", []):
            for attr in ("attn_norm", "w_qkv", "b_qkv", "w_o", "ffn_norm", "w_gate", "w_up", "w_down"):
                t = getattr(lw, attr, None)
                if t is not None:
                    try:
                        t.deallocate(True)
                    except Exception:
                        pass
        if hasattr(self, "layers"):
            self.layers.clear()
        for attr in ("final_norm_w", "cos_tt", "sin_tt"):
            t = getattr(self, attr, None)
            if t is not None:
                try:
                    t.deallocate(True)
                except Exception:
                    pass
                setattr(self, attr, None)
        if self.device is not None and self._owns_device:
            ttnn.close_device(self.device)
            self.device = None

    def __enter__(self) -> "DeepSeekR1E75Engine":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal Transformer & Exact Softmax / Blockwise LSE Ops
    # ------------------------------------------------------------------

    def _safe_scale_mask_softmax(
        self,
        scores: ttnn.Tensor,
        *,
        scale: float,
        mask: Optional[ttnn.Tensor] = None,
    ) -> ttnn.Tensor:
        """Numeric-stable softmax avoiding Grayskull's broken `scale_mask_softmax_in_place`
        on Qwen2's large (+3,240) unnormalized QK scores."""
        s = ttnn.mul(scores, scale, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        scores.deallocate(True)
        if mask is not None:
            s2 = ttnn.add(s, mask, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            s.deallocate(True)
        else:
            s2 = s
        probs = ttnn.softmax(s2, dim=-1, numeric_stable=True, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        s2.deallocate(True)
        return probs

    def _get_causal_mask(self, chunk_size: int) -> ttnn.Tensor:
        cached = self._causal_mask_cache.get(chunk_size)
        if cached is not None:
            return cached
        pos = torch.arange(chunk_size)
        cmask = torch.where(pos[None, :] <= pos[:, None], 0.0, -1e9).to(torch.bfloat16)[None, None]
        t = ttnn.from_torch(
            cmask,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._causal_mask_cache[chunk_size] = t
        return t

    def _get_decode_mask(
        self,
        kv_pad: int,
        valid_lens: Sequence[int],
        left_pads: Optional[Sequence[int]] = None,
    ) -> ttnn.Tensor:
        if left_pads is None:
            key: Tuple[int, Tuple[Any, ...]] = (kv_pad, tuple(int(v) for v in valid_lens))
        else:
            key = (kv_pad, tuple((int(lp), int(vl)) for lp, vl in zip(left_pads, valid_lens)))

        cached = self._decode_mask_cache.get(key)
        if cached is not None:
            return cached

        if len(self._decode_mask_cache) >= 64:
            old_k, old_v = next(iter(self._decode_mask_cache.items()))
            old_v.deallocate(True)
            del self._decode_mask_cache[old_k]

        mask = torch.full((1, 1, TILE_SIZE, kv_pad), -1e9, dtype=torch.bfloat16)
        for row_idx, vl in enumerate(valid_lens):
            lp = int(left_pads[row_idx]) if left_pads is not None else 0
            if vl > lp:
                mask[0, 0, row_idx, lp:vl] = 0.0
        for row_idx in range(len(valid_lens), TILE_SIZE):
            mask[0, 0, row_idx, 0] = 0.0

        mask_tt = ttnn.from_torch(
            mask,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._decode_mask_cache[key] = mask_tt
        return mask_tt

    def _on_device_block_lse(
        self,
        q_tt: ttnn.Tensor,
        k_tt: ttnn.Tensor,
        v_tt: ttnn.Tensor,
        *,
        q_rows: int,
        mask_tt: Optional[ttnn.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one KV block's `Q @ K^T -> max/sub/exp/sum -> P @ V` natively on Grayskull e75
        and return `(m_b, l_b, O_b)` in float32 for exact online-softmax LSE merge."""
        g = self.cfg.num_kv_groups
        hd = self.cfg.head_dim
        k_rep = ttnn.repeat_interleave(k_tt, g, dim=1)
        sc = ttnn.matmul(
            q_tt,
            k_rep,
            transpose_b=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.attn_hifi4_cfg,
        )
        k_rep.deallocate(True)

        sc_s = ttnn.mul(sc, self.attn_scale, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        sc.deallocate(True)
        if mask_tt is not None:
            sc_m = ttnn.add(sc_s, mask_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            sc_s.deallocate(True)
        else:
            sc_m = sc_s

        mx = ttnn.max(sc_m, dim=-1, keepdim=True)
        sub = ttnn.sub(sc_m, mx, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        sc_m.deallocate(True)
        ex = ttnn.exp(sub, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        sub.deallocate(True)
        sm = ttnn.sum(ex, dim=-1, keepdim=True)

        v_rep = ttnn.repeat_interleave(v_tt, g, dim=1)
        ob = ttnn.matmul(
            ex,
            v_rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.attn_hifi4_cfg,
        )
        ex.deallocate(True)
        v_rep.deallocate(True)

        m_b = ttnn.to_torch(mx)[:, :, :q_rows, :1].float()
        l_b = ttnn.to_torch(sm)[:, :, :q_rows, :1].float()
        o_b = ttnn.to_torch(ob)[:, :, :q_rows, :hd].float()
        mx.deallocate(True)
        sm.deallocate(True)
        ob.deallocate(True)
        return m_b, l_b, o_b

    def _run_lm_head(self, x_norm: ttnn.Tensor, num_rows: int) -> torch.Tensor:
        out_chunks: List[torch.Tensor] = []
        for w_chunk in self.lm_head_weights:
            c_tt = ttnn.matmul(
                x_norm,
                w_chunk,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                core_grid=self.core_grid,
                compute_kernel_config=self.lm_head_compute_cfg,
            )
            c_pt = ttnn.to_torch(c_tt)[0, 0, :num_rows, :].float()
            c_tt.deallocate(True)
            out_chunks.append(c_pt)
        return torch.cat(out_chunks, dim=-1)

    def _qkv_proj(self, x_norm: ttnn.Tensor, lw: Qwen2LayerWeightsTT) -> ttnn.Tensor:
        if lw.b_qkv is not None:
            return ttnn.linear(
                x_norm,
                lw.w_qkv,
                bias=lw.b_qkv,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                core_grid=self.core_grid,
                compute_kernel_config=self.attn_compute_cfg,
            )
        return ttnn.matmul(
            x_norm,
            lw.w_qkv,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            core_grid=self.core_grid,
            compute_kernel_config=self.attn_compute_cfg,
        )

    def _run_mlp(self, x: ttnn.Tensor, lw: Qwen2LayerWeightsTT) -> ttnn.Tensor:
        x_mlp = ttnn.rms_norm(
            x,
            weight=lw.ffn_norm,
            epsilon=self.cfg.rms_norm_eps,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        gate = ttnn.matmul(
            x_mlp,
            lw.w_gate,
            activation="silu",
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            core_grid=self.core_grid,
            compute_kernel_config=self.mlp_compute_cfg,
        )
        up = ttnn.matmul(
            x_mlp,
            lw.w_up,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            core_grid=self.core_grid,
            compute_kernel_config=self.mlp_compute_cfg,
        )
        x_mlp.deallocate(True)
        mid = ttnn.mul(gate, up, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gate.deallocate(True)
        up.deallocate(True)

        mlp_out = ttnn.matmul(
            mid,
            lw.w_down,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            core_grid=self.core_grid,
            compute_kernel_config=self.mlp_compute_cfg,
        )
        mid.deallocate(True)

        out = ttnn.add(x, mlp_out, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        mlp_out.deallocate(True)
        x.deallocate(True)
        return out

    # ------------------------------------------------------------------
    # Paged KV Eviction & Tail Promotion Helpers (B=1 Long-Context)
    # ------------------------------------------------------------------

    def _evict_oldest_dev_page_if_needed(self, layer_idx: int) -> None:
        """If sealed on-device pages + 1 active tail exceed `max_dev_pages`, offload oldest page to Host RAM."""
        max_sealed = max(0, self.max_dev_pages - 1)
        while len(self.dev_sealed_pages[layer_idx]) > max_sealed:
            old_k_tt, old_v_tt = self.dev_sealed_pages[layer_idx].pop(0)
            if self.attn_mode == "fp32_lse" and self._host_hot_mirror_k[layer_idx]:
                old_k_h = self._host_hot_mirror_k[layer_idx].pop(0)
                old_v_h = self._host_hot_mirror_v[layer_idx].pop(0)
            else:
                old_k_h = ttnn.to_torch(old_k_tt)[0, :, : self.kv_page_size, :].to(torch.bfloat16).contiguous()
                old_v_h = ttnn.to_torch(old_v_tt)[0, :, : self.kv_page_size, :].to(torch.bfloat16).contiguous()
            old_k_tt.deallocate(True)
            old_v_tt.deallocate(True)
            self.host_kv_pages[layer_idx].append((old_k_h, old_v_h))

    def _append_sealed_page_from_chunks(
        self,
        layer_idx: int,
        k_chunks_tt: List[ttnn.Tensor],
        v_chunks_tt: List[ttnn.Tensor],
        k_chunks_host: Optional[List[torch.Tensor]] = None,
        v_chunks_host: Optional[List[torch.Tensor]] = None,
    ) -> None:
        """Coalesce 4 x 256-token chunks into one 1024-token page (on e75 or offloaded to Host RAM)."""
        max_sealed = max(0, self.max_dev_pages - 1)
        if max_sealed == 0:
            # Hot window is 1 page (tail only): offload directly to Host RAM without extra device concat
            if k_chunks_host is not None and v_chunks_host is not None:
                k_h = torch.cat(k_chunks_host, dim=1).contiguous()
                v_h = torch.cat(v_chunks_host, dim=1).contiguous()
            else:
                k_h = torch.cat(
                    [ttnn.to_torch(t)[0, :, : self.prefill_chunk_size, :].to(torch.bfloat16) for t in k_chunks_tt],
                    dim=1,
                ).contiguous()
                v_h = torch.cat(
                    [ttnn.to_torch(t)[0, :, : self.prefill_chunk_size, :].to(torch.bfloat16) for t in v_chunks_tt],
                    dim=1,
                ).contiguous()
            for t in k_chunks_tt:
                t.deallocate(True)
            for t in v_chunks_tt:
                t.deallocate(True)
            self.host_kv_pages[layer_idx].append((k_h, v_h))
            return

        k_page_tt = (
            k_chunks_tt[0]
            if len(k_chunks_tt) == 1
            else ttnn.concat(k_chunks_tt, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        )
        v_page_tt = (
            v_chunks_tt[0]
            if len(v_chunks_tt) == 1
            else ttnn.concat(v_chunks_tt, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        )
        if len(k_chunks_tt) > 1:
            for t in k_chunks_tt:
                t.deallocate(True)
            for t in v_chunks_tt:
                t.deallocate(True)
        self.dev_sealed_pages[layer_idx].append((k_page_tt, v_page_tt))
        if self.attn_mode == "fp32_lse" and k_chunks_host is not None and v_chunks_host is not None:
            self._host_hot_mirror_k[layer_idx].append(torch.cat(k_chunks_host, dim=1).contiguous())
            self._host_hot_mirror_v[layer_idx].append(torch.cat(v_chunks_host, dim=1).contiguous())
        self._evict_oldest_dev_page_if_needed(layer_idx)

    # ------------------------------------------------------------------
    # Prefill (Monolithic Short + Chunked Long-Context with Paged KV)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def prefill(
        self,
        token_ids: Sequence[int],
        *,
        user_id: int = 0,
        return_layer_outputs: bool = False,
        return_all_logits: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Prefill prompt into KV cache (automatically chunked at C=256 for long context)."""
        seq_len = len(token_ids)
        if seq_len == 0:
            raise ValueError("Prompt must contain at least 1 token")
        if seq_len > self.max_seq_len:
            raise ValueError(f"Prompt length {seq_len} exceeds engine max_seq_len={self.max_seq_len}")
        if user_id < 0 or user_id >= self.max_batch_size:
            raise ValueError(f"user_id={user_id} out of range [0, {self.max_batch_size})")

        if self._use_paged_kv:
            return self._prefill_paged_chunked(
                token_ids,
                return_layer_outputs=return_layer_outputs,
                return_all_logits=return_all_logits,
            )
        return self._prefill_monolithic(
            token_ids,
            user_id=user_id,
            return_layer_outputs=return_layer_outputs,
            return_all_logits=return_all_logits,
        )

    def _prefill_monolithic(
        self,
        token_ids: Sequence[int],
        *,
        user_id: int = 0,
        return_layer_outputs: bool = False,
        return_all_logits: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        seq_len = len(token_ids)
        s_pad = _round_up_tile(seq_len)
        if s_pad > self.max_seq_len:
            raise ValueError(
                f"Prompt length {seq_len} (padded {s_pad}) exceeds engine max_seq_len={self.max_seq_len}"
            )

        emb = torch.zeros((1, 1, s_pad, self.cfg.hidden_size), dtype=torch.bfloat16)
        idx_t = torch.tensor(list(token_ids), dtype=torch.long)
        emb[0, 0, :seq_len, :] = self.embed_tokens_host[idx_t]

        traces: Dict[str, torch.Tensor] = {}
        if return_layer_outputs:
            traces["embed"] = emb[0, 0, :seq_len, :].float().unsqueeze(0)

        x = ttnn.from_torch(
            emb,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        cos_sl = ttnn.slice(
            self.cos_tt,
            starts=(0, 0, 0, 0),
            ends=(1, 1, s_pad, self.cfg.head_dim),
            steps=(1, 1, 1, 1),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        sin_sl = ttnn.slice(
            self.sin_tt,
            starts=(0, 0, 0, 0),
            ends=(1, 1, s_pad, self.cfg.head_dim),
            steps=(1, 1, 1, 1),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        pos_a = torch.arange(seq_len)
        cmask_fp32 = torch.where(pos_a[None, :] <= pos_a[:, None], 0.0, float("-inf"))[None, None]

        for idx, lw in enumerate(self.layers):
            x_norm = ttnn.rms_norm(
                x,
                weight=lw.attn_norm,
                epsilon=self.cfg.rms_norm_eps,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            qkv = self._qkv_proj(x_norm, lw)
            x_norm.deallocate(True)

            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv,
                num_heads=self.cfg.num_attention_heads,
                num_kv_heads=self.cfg.num_kv_heads,
                transpose_k_heads=False,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            qkv.deallocate(True)

            q_r = ttnn.experimental.rotary_embedding(
                q, cos_sl, sin_sl, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            q.deallocate(True)
            k_r = ttnn.experimental.rotary_embedding(
                k, cos_sl, sin_sl, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            k.deallocate(True)

            ttnn.fill_cache(self.k_caches[idx], k_r, user_id)
            ttnn.fill_cache(self.v_caches[idx], v, user_id)

            if self.attn_mode == "fp32_lse":
                qf = ttnn.to_torch(q_r)[:, :, :seq_len, :].float()
                kf = ttnn.to_torch(k_r)[0, :, :seq_len, :].to(torch.bfloat16)
                vf = ttnn.to_torch(v)[0, :, :seq_len, :].to(torch.bfloat16)
                q_r.deallocate(True)
                k_r.deallocate(True)
                v.deallocate(True)
                _, l_b, o_b = cpu_block_lse_attention(
                    qf, kf, vf,
                    scale=self.attn_scale,
                    num_kv_groups=self.cfg.num_kv_groups,
                    causal_mask=cmask_fp32,
                )
                ao = (o_b / l_b).transpose(1, 2).contiguous().view(1, 1, seq_len, self.cfg.hidden_size)
                ao_pad = torch.zeros((1, 1, s_pad, self.cfg.hidden_size), dtype=torch.bfloat16)
                ao_pad[0, 0, :seq_len, :] = ao[0, 0].to(torch.bfloat16)
                attn_cat = ttnn.from_torch(
                    ao_pad,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            else:
                attn = ttnn.transformer.scaled_dot_product_attention(
                    q_r,
                    k_r,
                    v,
                    is_causal=True,
                    scale=self.attn_scale,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                q_r.deallocate(True)
                k_r.deallocate(True)
                v.deallocate(True)
                attn_cat = ttnn.experimental.nlp_concat_heads(
                    attn, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                attn.deallocate(True)

            attn_proj = ttnn.matmul(
                attn_cat,
                lw.w_o,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                core_grid=self.core_grid,
                compute_kernel_config=self.attn_compute_cfg,
            )
            attn_cat.deallocate(True)

            x_res = ttnn.add(x, attn_proj, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            attn_proj.deallocate(True)
            x.deallocate(True)

            x = self._run_mlp(x_res, lw)

            if return_layer_outputs:
                traces[f"layer_{idx}"] = ttnn.to_torch(x)[0, 0, :seq_len, :].float().unsqueeze(0)

        cos_sl.deallocate(True)
        sin_sl.deallocate(True)

        x_final = ttnn.rms_norm(
            x,
            weight=self.final_norm_w,
            epsilon=self.cfg.rms_norm_eps,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x.deallocate(True)

        if return_layer_outputs:
            traces["final_norm"] = ttnn.to_torch(x_final)[0, 0, :seq_len, :].float().unsqueeze(0)

        if return_all_logits:
            logits = self._run_lm_head(x_final, seq_len)
            x_final.deallocate(True)
            return logits, traces

        last_idx = seq_len - 1
        tile_start = (last_idx // TILE_SIZE) * TILE_SIZE
        offset_in_tile = last_idx - tile_start
        if s_pad > TILE_SIZE:
            x_last_tile = ttnn.slice(
                x_final,
                starts=(0, 0, tile_start, 0),
                ends=(1, 1, tile_start + TILE_SIZE, self.cfg.hidden_size),
                steps=(1, 1, 1, 1),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            x_final.deallocate(True)
        else:
            x_last_tile = x_final

        tile_logits = self._run_lm_head(x_last_tile, offset_in_tile + 1)
        x_last_tile.deallocate(True)
        return tile_logits[offset_in_tile : offset_in_tile + 1, :], traces

    def _prefill_paged_chunked(
        self,
        token_ids: Sequence[int],
        *,
        return_layer_outputs: bool = False,
        return_all_logits: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Chunked prefill (`C=256`, tile-aligned) over arbitrarily long prompts (`up to 65,536` tokens)
        with paged on-device (`e75`) + cold Host-RAM KV cache and exact online-softmax LSE."""
        self.reset_kv_cache()
        seq_len = len(token_ids)
        c_max = self.prefill_chunk_size
        page_sz = self.kv_page_size
        chunks_per_page = page_sz // c_max

        # Per-layer staging lists for chunks belonging to the currently filling 1024-token page
        staged_k_tt: List[List[ttnn.Tensor]] = [[] for _ in range(self.cfg.num_layers)]
        staged_v_tt: List[List[ttnn.Tensor]] = [[] for _ in range(self.cfg.num_layers)]
        staged_k_host: List[List[torch.Tensor]] = [[] for _ in range(self.cfg.num_layers)]
        staged_v_host: List[List[torch.Tensor]] = [[] for _ in range(self.cfg.num_layers)]

        trace_chunks: Dict[str, List[torch.Tensor]] = {}
        all_logits_chunks: List[torch.Tensor] = []
        last_logits: Optional[torch.Tensor] = None

        for chunk_start in range(0, seq_len, c_max):
            chunk_end = min(seq_len, chunk_start + c_max)
            c_len = chunk_end - chunk_start
            c_pad = _round_up_tile(c_len)
            is_last_chunk = chunk_end == seq_len

            emb = torch.zeros((1, 1, c_pad, self.cfg.hidden_size), dtype=torch.bfloat16)
            idx_t = torch.tensor(list(token_ids[chunk_start:chunk_end]), dtype=torch.long)
            emb[0, 0, :c_len, :] = self.embed_tokens_host[idx_t]

            if return_layer_outputs:
                trace_chunks.setdefault("embed", []).append(emb[0, 0, :c_len, :].float().unsqueeze(0))

            x = ttnn.from_torch(
                emb,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

            cos_sl = ttnn.slice(
                self.cos_tt,
                starts=(0, 0, chunk_start, 0),
                ends=(1, 1, chunk_start + c_pad, self.cfg.head_dim),
                steps=(1, 1, 1, 1),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            sin_sl = ttnn.slice(
                self.sin_tt,
                starts=(0, 0, chunk_start, 0),
                ends=(1, 1, chunk_start + c_pad, self.cfg.head_dim),
                steps=(1, 1, 1, 1),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

            pos_c = torch.arange(c_len)
            cmask_fp32 = torch.where(pos_c[None, :] <= pos_c[:, None], 0.0, float("-inf"))[None, None]
            cmask_tt = self._get_causal_mask(c_pad)

            for idx, lw in enumerate(self.layers):
                x_norm = ttnn.rms_norm(
                    x,
                    weight=lw.attn_norm,
                    epsilon=self.cfg.rms_norm_eps,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                qkv = self._qkv_proj(x_norm, lw)
                x_norm.deallocate(True)

                q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                    qkv,
                    num_heads=self.cfg.num_attention_heads,
                    num_kv_heads=self.cfg.num_kv_heads,
                    transpose_k_heads=False,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                qkv.deallocate(True)

                q_r = ttnn.experimental.rotary_embedding(
                    q, cos_sl, sin_sl, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                q.deallocate(True)
                k_r = ttnn.experimental.rotary_embedding(
                    k, cos_sl, sin_sl, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                k.deallocate(True)

                has_past = bool(
                    self.host_kv_pages[idx]
                    or self.dev_sealed_pages[idx]
                    or staged_k_tt[idx]
                )

                # Compute exact blockwise causal attention across:
                #   1. Cold Host-RAM pages (exact FP32 block LSE)
                #   2. Hot on-device sealed 1024-token pages (e75 block LSE or fp32_lse)
                #   3. Earlier 256-token chunks in the current open page
                #   4. Current chunk (causal diagonal)
                if not has_past and self.attn_mode == "on_device":
                    # Fast path for first chunk (`chunk_start == 0`) in native on_device mode
                    attn = ttnn.transformer.scaled_dot_product_attention(
                        q_r,
                        k_r,
                        v,
                        is_causal=True,
                        scale=self.attn_scale,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    q_r.deallocate(True)
                    attn_cat = ttnn.experimental.nlp_concat_heads(
                        attn, memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                    attn.deallocate(True)
                    k_h_cur = None
                    v_h_cur = None
                else:
                    lse_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
                    need_q_host = (self.attn_mode == "fp32_lse") or bool(self.host_kv_pages[idx])
                    q_f32 = ttnn.to_torch(q_r)[:, :, :c_len, :].float() if need_q_host else None

                    # 1. Cold Host-RAM paged KV blocks (exact FP32 LSE, zero PCIe transfer!)
                    if self.host_kv_pages[idx]:
                        assert q_f32 is not None
                        for hk_page, hv_page in self.host_kv_pages[idx]:
                            m_b, l_b, o_b = cpu_block_lse_attention(
                                q_f32, hk_page, hv_page,
                                scale=self.attn_scale,
                                num_kv_groups=self.cfg.num_kv_groups,
                            )
                            lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)

                    # 2 & 3 & 4. Hot on-device pages + staged chunks + current causal diagonal
                    if self.attn_mode == "fp32_lse":
                        assert q_f32 is not None
                        k_h_cur = ttnn.to_torch(k_r)[0, :, :c_len, :].to(torch.bfloat16).contiguous()
                        v_h_cur = ttnn.to_torch(v)[0, :, :c_len, :].to(torch.bfloat16).contiguous()
                        q_r.deallocate(True)
                        for mk, mv in zip(self._host_hot_mirror_k[idx], self._host_hot_mirror_v[idx]):
                            m_b, l_b, o_b = cpu_block_lse_attention(
                                q_f32, mk, mv,
                                scale=self.attn_scale,
                                num_kv_groups=self.cfg.num_kv_groups,
                            )
                            lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)
                        for sk, sv in zip(staged_k_host[idx], staged_v_host[idx]):
                            m_b, l_b, o_b = cpu_block_lse_attention(
                                q_f32, sk, sv,
                                scale=self.attn_scale,
                                num_kv_groups=self.cfg.num_kv_groups,
                            )
                            lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)
                        m_b, l_b, o_b = cpu_block_lse_attention(
                            q_f32, k_h_cur, v_h_cur,
                            scale=self.attn_scale,
                            num_kv_groups=self.cfg.num_kv_groups,
                            causal_mask=cmask_fp32,
                        )
                        lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)
                    else:
                        k_h_cur = None
                        v_h_cur = None
                        for dk, dv in self.dev_sealed_pages[idx]:
                            m_b, l_b, o_b = self._on_device_block_lse(q_r, dk, dv, q_rows=c_len)
                            lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)
                        for sk_tt, sv_tt in zip(staged_k_tt[idx], staged_v_tt[idx]):
                            m_b, l_b, o_b = self._on_device_block_lse(q_r, sk_tt, sv_tt, q_rows=c_len)
                            lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)
                        m_b, l_b, o_b = self._on_device_block_lse(
                            q_r, k_r, v, q_rows=c_len, mask_tt=cmask_tt
                        )
                        lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)
                        q_r.deallocate(True)

                    assert lse_state is not None
                    ao = (lse_state[2] / lse_state[1]).transpose(1, 2).contiguous().view(
                        1, 1, c_len, self.cfg.hidden_size
                    )
                    ao_pad = torch.zeros((1, 1, c_pad, self.cfg.hidden_size), dtype=torch.bfloat16)
                    ao_pad[0, 0, :c_len, :] = ao[0, 0].to(torch.bfloat16)
                    attn_cat = ttnn.from_torch(
                        ao_pad,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )

                # Stage k_r, v into current 1024-token page; seal & evict when page reaches 1024 tokens
                staged_k_tt[idx].append(k_r)
                staged_v_tt[idx].append(v)
                if self.attn_mode == "fp32_lse":
                    assert k_h_cur is not None and v_h_cur is not None
                    staged_k_host[idx].append(k_h_cur)
                    staged_v_host[idx].append(v_h_cur)

                if len(staged_k_tt[idx]) == chunks_per_page and c_len == c_max:
                    self._append_sealed_page_from_chunks(
                        idx,
                        staged_k_tt[idx],
                        staged_v_tt[idx],
                        staged_k_host[idx] if self.attn_mode == "fp32_lse" else None,
                        staged_v_host[idx] if self.attn_mode == "fp32_lse" else None,
                    )
                    staged_k_tt[idx].clear()
                    staged_v_tt[idx].clear()
                    staged_k_host[idx].clear()
                    staged_v_host[idx].clear()

                attn_proj = ttnn.matmul(
                    attn_cat,
                    lw.w_o,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                    core_grid=self.core_grid,
                    compute_kernel_config=self.attn_compute_cfg,
                )
                attn_cat.deallocate(True)

                x_res = ttnn.add(x, attn_proj, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                attn_proj.deallocate(True)
                x.deallocate(True)

                x = self._run_mlp(x_res, lw)

                if return_layer_outputs:
                    trace_chunks.setdefault(f"layer_{idx}", []).append(
                        ttnn.to_torch(x)[0, 0, :c_len, :].float().unsqueeze(0)
                    )

            cos_sl.deallocate(True)
            sin_sl.deallocate(True)

            if return_all_logits or is_last_chunk or return_layer_outputs:
                x_final = ttnn.rms_norm(
                    x,
                    weight=self.final_norm_w,
                    epsilon=self.cfg.rms_norm_eps,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                x.deallocate(True)
                if return_layer_outputs:
                    trace_chunks.setdefault("final_norm", []).append(
                        ttnn.to_torch(x_final)[0, 0, :c_len, :].float().unsqueeze(0)
                    )
                if return_all_logits:
                    all_logits_chunks.append(self._run_lm_head(x_final, c_len))
                    x_final.deallocate(True)
                elif is_last_chunk:
                    last_idx = c_len - 1
                    tile_start = (last_idx // TILE_SIZE) * TILE_SIZE
                    offset_in_tile = last_idx - tile_start
                    if c_pad > TILE_SIZE:
                        x_last_tile = ttnn.slice(
                            x_final,
                            starts=(0, 0, tile_start, 0),
                            ends=(1, 1, tile_start + TILE_SIZE, self.cfg.hidden_size),
                            steps=(1, 1, 1, 1),
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        x_final.deallocate(True)
                    else:
                        x_last_tile = x_final
                    tile_logits = self._run_lm_head(x_last_tile, offset_in_tile + 1)
                    x_last_tile.deallocate(True)
                    last_logits = tile_logits[offset_in_tile : offset_in_tile + 1, :]
                else:
                    x_final.deallocate(True)
            else:
                x.deallocate(True)

        # Flush any partial tail (< 1024 tokens) into `dev_tail_k/v` buffers for fast decode.
        # Note: On Grayskull e75 (88 cores), `ttnn.fill_cache` asserts
        # `num_kv_heads * (tail_pad / 32) <= 88` (max tail_pad = 704 for 4 KV heads).
        # To support ANY tail length 1..1023 safely, pad via `ttnn.concat` when tail_pad > 512.
        tail_len = seq_len % page_sz
        tail_pad = _round_up_tile(tail_len) if tail_len > 0 else 0
        self.dev_tail_len = tail_len
        self.total_cached_tokens = seq_len
        zero_rem_tt: Optional[ttnn.Tensor] = None
        if tail_pad > 512 and tail_pad < page_sz:
            zero_rem = torch.zeros(
                (1, self.cfg.num_kv_heads, page_sz - tail_pad, self.cfg.head_dim),
                dtype=torch.bfloat16,
            )
            zero_rem_tt = ttnn.from_torch(
                zero_rem,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        for idx in range(self.cfg.num_layers):
            if tail_len > 0 and staged_k_tt[idx]:
                k_tail_tt = (
                    staged_k_tt[idx][0]
                    if len(staged_k_tt[idx]) == 1
                    else ttnn.concat(staged_k_tt[idx], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                )
                v_tail_tt = (
                    staged_v_tt[idx][0]
                    if len(staged_v_tt[idx]) == 1
                    else ttnn.concat(staged_v_tt[idx], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                )
                if tail_pad <= 512:
                    ttnn.fill_cache(self.dev_tail_k[idx], k_tail_tt, 0)
                    ttnn.fill_cache(self.dev_tail_v[idx], v_tail_tt, 0)
                    if len(staged_k_tt[idx]) > 1:
                        k_tail_tt.deallocate(True)
                        v_tail_tt.deallocate(True)
                    for t in staged_k_tt[idx]:
                        t.deallocate(True)
                    for t in staged_v_tt[idx]:
                        t.deallocate(True)
                else:
                    # Replace dev_tail buffer directly with padded full-page tensor (bypasses 88-core fill_cache cap)
                    if zero_rem_tt is not None:
                        new_tk = ttnn.concat([k_tail_tt, zero_rem_tt], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        new_tv = ttnn.concat([v_tail_tt, zero_rem_tt], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                        if len(staged_k_tt[idx]) > 1:
                            k_tail_tt.deallocate(True)
                            v_tail_tt.deallocate(True)
                        for t in staged_k_tt[idx]:
                            t.deallocate(True)
                        for t in staged_v_tt[idx]:
                            t.deallocate(True)
                    else:
                        new_tk = k_tail_tt
                        new_tv = v_tail_tt
                        if len(staged_k_tt[idx]) > 1:
                            for t in staged_k_tt[idx]:
                                t.deallocate(True)
                            for t in staged_v_tt[idx]:
                                t.deallocate(True)
                    self.dev_tail_k[idx].deallocate(True)
                    self.dev_tail_v[idx].deallocate(True)
                    self.dev_tail_k[idx] = new_tk
                    self.dev_tail_v[idx] = new_tv
                staged_k_tt[idx].clear()
                staged_v_tt[idx].clear()
                if self.attn_mode == "fp32_lse":
                    buf_k = torch.zeros((self.cfg.num_kv_heads, page_sz, self.cfg.head_dim), dtype=torch.bfloat16)
                    buf_v = torch.zeros((self.cfg.num_kv_heads, page_sz, self.cfg.head_dim), dtype=torch.bfloat16)
                    cat_k = torch.cat(staged_k_host[idx], dim=1)
                    cat_v = torch.cat(staged_v_host[idx], dim=1)
                    buf_k[:, :tail_len, :] = cat_k[:, :tail_len, :]
                    buf_v[:, :tail_len, :] = cat_v[:, :tail_len, :]
                    self._host_tail_k[idx] = buf_k
                    self._host_tail_v[idx] = buf_v
                    staged_k_host[idx].clear()
                    staged_v_host[idx].clear()
            elif self.attn_mode == "fp32_lse":
                self._host_tail_k[idx] = torch.zeros(
                    (self.cfg.num_kv_heads, page_sz, self.cfg.head_dim), dtype=torch.bfloat16
                )
                self._host_tail_v[idx] = torch.zeros(
                    (self.cfg.num_kv_heads, page_sz, self.cfg.head_dim), dtype=torch.bfloat16
                )
        if zero_rem_tt is not None:
            zero_rem_tt.deallocate(True)

        traces: Dict[str, torch.Tensor] = {}
        if return_layer_outputs:
            for k, lst in trace_chunks.items():
                traces[k] = torch.cat(lst, dim=1)

        if return_all_logits:
            return torch.cat(all_logits_chunks, dim=0), traces
        assert last_logits is not None
        return last_logits, traces

    # ------------------------------------------------------------------
    # Decode Step (Monolithic B=1..32 + Paged Long-Context / Host-RAM)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def decode_step(
        self,
        token_ids: Sequence[int],
        cur_pos: int,
        *,
        valid_lens: Optional[Sequence[int]] = None,
        left_pads: Optional[Sequence[int]] = None,
        return_layer_outputs: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Decode one token step for `B` users at position `cur_pos`."""
        batch_size = len(token_ids)
        if batch_size < 1 or batch_size > self.max_batch_size:
            raise ValueError(
                f"batch_size={batch_size} invalid for engine max_batch_size={self.max_batch_size}"
            )
        if cur_pos >= self.max_seq_len:
            raise ValueError(f"cur_pos={cur_pos} reached max_seq_len={self.max_seq_len}")

        if self._use_paged_kv:
            return self._decode_step_paged(
                token_ids[0],
                cur_pos,
                return_layer_outputs=return_layer_outputs,
            )
        return self._decode_step_monolithic(
            token_ids,
            cur_pos,
            valid_lens=valid_lens,
            left_pads=left_pads,
            return_layer_outputs=return_layer_outputs,
        )

    def _decode_step_monolithic(
        self,
        token_ids: Sequence[int],
        cur_pos: int,
        *,
        valid_lens: Optional[Sequence[int]] = None,
        left_pads: Optional[Sequence[int]] = None,
        return_layer_outputs: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size = len(token_ids)
        kv_len = cur_pos + 1
        kv_pad = _round_up_tile(kv_len)
        eff_valid_lens = [kv_len] * batch_size if valid_lens is None else list(valid_lens)

        emb = torch.zeros((1, 1, TILE_SIZE, self.cfg.hidden_size), dtype=torch.bfloat16)
        idx_t = torch.tensor(list(token_ids), dtype=torch.long)
        emb[0, 0, :batch_size, :] = self.embed_tokens_host[idx_t]

        traces: Dict[str, torch.Tensor] = {}
        if return_layer_outputs:
            traces["embed"] = emb[0, 0, :batch_size, :].float().unsqueeze(1)

        x = ttnn.from_torch(
            emb,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        decode_mask = self._get_decode_mask(kv_pad, eff_valid_lens, left_pads=left_pads)
        use_b1_path = self.max_batch_size == 1

        for idx, lw in enumerate(self.layers):
            x_norm = ttnn.rms_norm(
                x,
                weight=lw.attn_norm,
                epsilon=self.cfg.rms_norm_eps,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            qkv = self._qkv_proj(x_norm, lw)
            x_norm.deallocate(True)

            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv,
                num_heads=self.cfg.num_attention_heads,
                num_kv_heads=self.cfg.num_kv_heads,
                transpose_k_heads=False,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            qkv.deallocate(True)

            q_r = ttnn.experimental.rotary_embedding(
                q, self.cos_tt, self.sin_tt, cur_pos, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            q.deallocate(True)
            k_r = ttnn.experimental.rotary_embedding(
                k, self.cos_tt, self.sin_tt, cur_pos, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            k.deallocate(True)

            ttnn.update_cache(self.k_caches[idx], k_r, cur_pos)
            k_r.deallocate(True)
            ttnn.update_cache(self.v_caches[idx], v, cur_pos)
            v.deallocate(True)

            k_slice = ttnn.slice(
                self.k_caches[idx],
                starts=(0, 0, 0, 0),
                ends=(self.max_batch_size, self.cfg.num_kv_heads, kv_pad, self.cfg.head_dim),
                steps=(1, 1, 1, 1),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            v_slice = ttnn.slice(
                self.v_caches[idx],
                starts=(0, 0, 0, 0),
                ends=(self.max_batch_size, self.cfg.num_kv_heads, kv_pad, self.cfg.head_dim),
                steps=(1, 1, 1, 1),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

            if use_b1_path and self.attn_mode == "fp32_lse":
                qf = ttnn.to_torch(q_r)[:, :, :1, :].float()
                kf = ttnn.to_torch(k_slice)[0, :, :kv_len, :].to(torch.bfloat16)
                vf = ttnn.to_torch(v_slice)[0, :, :kv_len, :].to(torch.bfloat16)
                q_r.deallocate(True)
                k_slice.deallocate(True)
                v_slice.deallocate(True)
                _, l_b, o_b = cpu_block_lse_attention(
                    qf, kf, vf, scale=self.attn_scale, num_kv_groups=self.cfg.num_kv_groups
                )
                ao = (o_b / l_b).transpose(1, 2).contiguous().view(1, 1, 1, self.cfg.hidden_size)
                ao_pad = torch.zeros((1, 1, TILE_SIZE, self.cfg.hidden_size), dtype=torch.bfloat16)
                ao_pad[0, 0, 0, :] = ao[0, 0, 0].to(torch.bfloat16)
                attn_cat = ttnn.from_torch(
                    ao_pad,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            elif use_b1_path:
                k_rep = ttnn.repeat_interleave(k_slice, self.cfg.num_kv_groups, dim=1)
                k_slice.deallocate(True)
                scores = ttnn.matmul(
                    q_r,
                    k_rep,
                    transpose_b=True,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.attn_hifi4_cfg,
                )
                q_r.deallocate(True)
                k_rep.deallocate(True)

                probs = self._safe_scale_mask_softmax(scores, scale=self.attn_scale, mask=decode_mask)

                v_rep = ttnn.repeat_interleave(v_slice, self.cfg.num_kv_groups, dim=1)
                v_slice.deallocate(True)
                attn = ttnn.matmul(
                    probs,
                    v_rep,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.attn_hifi4_cfg,
                )
                probs.deallocate(True)
                v_rep.deallocate(True)
                attn_cat = ttnn.experimental.nlp_concat_heads(
                    attn, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                attn.deallocate(True)
            else:
                k_t = ttnn.transpose(k_slice, -2, -1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                k_slice.deallocate(True)
                scores = ttnn.experimental.group_attn_matmul(
                    q_r,
                    k_t,
                    compute_with_storage_grid_size=self.grid_coord,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                )
                q_r.deallocate(True)
                k_t.deallocate(True)

                probs = self._safe_scale_mask_softmax(scores, scale=self.attn_scale, mask=decode_mask)

                attn = ttnn.experimental.group_attn_matmul(
                    probs,
                    v_slice,
                    compute_with_storage_grid_size=self.grid_coord,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                )
                probs.deallocate(True)
                v_slice.deallocate(True)
                attn_cat = ttnn.experimental.nlp_concat_heads(
                    attn, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                attn.deallocate(True)

            attn_proj = ttnn.matmul(
                attn_cat,
                lw.w_o,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                core_grid=self.core_grid,
                compute_kernel_config=self.attn_compute_cfg,
            )
            attn_cat.deallocate(True)

            x_res = ttnn.add(x, attn_proj, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            attn_proj.deallocate(True)
            x.deallocate(True)

            x = self._run_mlp(x_res, lw)

            if return_layer_outputs:
                traces[f"layer_{idx}"] = ttnn.to_torch(x)[0, 0, :batch_size, :].float().unsqueeze(1)

        x_final = ttnn.rms_norm(
            x,
            weight=self.final_norm_w,
            epsilon=self.cfg.rms_norm_eps,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x.deallocate(True)

        if return_layer_outputs:
            traces["final_norm"] = ttnn.to_torch(x_final)[0, 0, :batch_size, :].float().unsqueeze(1)

        logits = self._run_lm_head(x_final, batch_size)
        x_final.deallocate(True)
        return logits, traces

    def _decode_step_paged(
        self,
        token_id: int,
        cur_pos: int,
        *,
        return_layer_outputs: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Single-user paged decode step seamlessly merging cold Host-RAM KV pages,
        hot sealed e75 DRAM KV pages, and the active e75 tail page via exact online-softmax LSE."""
        page_sz = self.kv_page_size
        tail_pos = cur_pos % page_sz
        tail_valid = tail_pos + 1
        tail_pad = _round_up_tile(tail_valid)
        seal_after_step = tail_valid == page_sz

        emb = torch.zeros((1, 1, TILE_SIZE, self.cfg.hidden_size), dtype=torch.bfloat16)
        emb[0, 0, 0, :] = self.embed_tokens_host[token_id]

        traces: Dict[str, torch.Tensor] = {}
        if return_layer_outputs:
            traces["embed"] = emb[0, 0, :1, :].float().unsqueeze(1)

        x = ttnn.from_torch(
            emb,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        tail_mask = self._get_decode_mask(tail_pad, [tail_valid])

        for idx, lw in enumerate(self.layers):
            x_norm = ttnn.rms_norm(
                x,
                weight=lw.attn_norm,
                epsilon=self.cfg.rms_norm_eps,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            qkv = self._qkv_proj(x_norm, lw)
            x_norm.deallocate(True)

            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv,
                num_heads=self.cfg.num_attention_heads,
                num_kv_heads=self.cfg.num_kv_heads,
                transpose_k_heads=False,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            qkv.deallocate(True)

            q_r = ttnn.experimental.rotary_embedding(
                q, self.cos_tt, self.sin_tt, cur_pos, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            q.deallocate(True)
            k_r = ttnn.experimental.rotary_embedding(
                k, self.cos_tt, self.sin_tt, cur_pos, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            k.deallocate(True)

            # Update active tail page on e75 in-place
            ttnn.update_cache(self.dev_tail_k[idx], k_r, tail_pos)
            ttnn.update_cache(self.dev_tail_v[idx], v, tail_pos)

            if self.attn_mode == "fp32_lse":
                if self._host_tail_k[idx] is None:
                    self._host_tail_k[idx] = torch.zeros(
                        (self.cfg.num_kv_heads, page_sz, self.cfg.head_dim), dtype=torch.bfloat16
                    )
                    self._host_tail_v[idx] = torch.zeros(
                        (self.cfg.num_kv_heads, page_sz, self.cfg.head_dim), dtype=torch.bfloat16
                    )
                assert self._host_tail_k[idx] is not None and self._host_tail_v[idx] is not None
                self._host_tail_k[idx][:, tail_pos, :] = ttnn.to_torch(k_r)[0, :, 0, :].to(torch.bfloat16)
                self._host_tail_v[idx][:, tail_pos, :] = ttnn.to_torch(v)[0, :, 0, :].to(torch.bfloat16)

            k_r.deallocate(True)
            v.deallocate(True)

            has_sealed_or_host = bool(self.host_kv_pages[idx] or self.dev_sealed_pages[idx])

            if not has_sealed_or_host and self.attn_mode == "on_device":
                # Fast pure-e75 path when sequence is within the first 1024-token page
                k_sl = ttnn.slice(
                    self.dev_tail_k[idx],
                    starts=(0, 0, 0, 0),
                    ends=(1, self.cfg.num_kv_heads, tail_pad, self.cfg.head_dim),
                    steps=(1, 1, 1, 1),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                v_sl = ttnn.slice(
                    self.dev_tail_v[idx],
                    starts=(0, 0, 0, 0),
                    ends=(1, self.cfg.num_kv_heads, tail_pad, self.cfg.head_dim),
                    steps=(1, 1, 1, 1),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                k_rep = ttnn.repeat_interleave(k_sl, self.cfg.num_kv_groups, dim=1)
                k_sl.deallocate(True)
                scores = ttnn.matmul(
                    q_r,
                    k_rep,
                    transpose_b=True,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.attn_hifi4_cfg,
                )
                q_r.deallocate(True)
                k_rep.deallocate(True)
                probs = self._safe_scale_mask_softmax(scores, scale=self.attn_scale, mask=tail_mask)
                v_rep = ttnn.repeat_interleave(v_sl, self.cfg.num_kv_groups, dim=1)
                v_sl.deallocate(True)
                attn = ttnn.matmul(
                    probs,
                    v_rep,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.attn_hifi4_cfg,
                )
                probs.deallocate(True)
                v_rep.deallocate(True)
                attn_cat = ttnn.experimental.nlp_concat_heads(
                    attn, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
                attn.deallocate(True)
            else:
                lse_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
                need_q_host = (self.attn_mode == "fp32_lse") or bool(self.host_kv_pages[idx])
                q_f32 = ttnn.to_torch(q_r)[:, :, :1, :].float() if need_q_host else None

                # 1. Cold Host-RAM pages (exact FP32 block LSE, zero PCIe transfer!)
                if self.host_kv_pages[idx]:
                    assert q_f32 is not None
                    for hk_page, hv_page in self.host_kv_pages[idx]:
                        m_b, l_b, o_b = cpu_block_lse_attention(
                            q_f32, hk_page, hv_page,
                            scale=self.attn_scale,
                            num_kv_groups=self.cfg.num_kv_groups,
                        )
                        lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)

                # 2. Hot sealed pages + active tail page
                if self.attn_mode == "fp32_lse":
                    assert q_f32 is not None
                    q_r.deallocate(True)
                    for mk, mv in zip(self._host_hot_mirror_k[idx], self._host_hot_mirror_v[idx]):
                        m_b, l_b, o_b = cpu_block_lse_attention(
                            q_f32, mk, mv,
                            scale=self.attn_scale,
                            num_kv_groups=self.cfg.num_kv_groups,
                        )
                        lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)
                    assert self._host_tail_k[idx] is not None and self._host_tail_v[idx] is not None
                    m_b, l_b, o_b = cpu_block_lse_attention(
                        q_f32,
                        self._host_tail_k[idx][:, :tail_valid, :],
                        self._host_tail_v[idx][:, :tail_valid, :],
                        scale=self.attn_scale,
                        num_kv_groups=self.cfg.num_kv_groups,
                    )
                    lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)
                else:
                    for dk, dv in self.dev_sealed_pages[idx]:
                        m_b, l_b, o_b = self._on_device_block_lse(q_r, dk, dv, q_rows=1)
                        lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)
                    k_sl = ttnn.slice(
                        self.dev_tail_k[idx],
                        starts=(0, 0, 0, 0),
                        ends=(1, self.cfg.num_kv_heads, tail_pad, self.cfg.head_dim),
                        steps=(1, 1, 1, 1),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    v_sl = ttnn.slice(
                        self.dev_tail_v[idx],
                        starts=(0, 0, 0, 0),
                        ends=(1, self.cfg.num_kv_heads, tail_pad, self.cfg.head_dim),
                        steps=(1, 1, 1, 1),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    m_b, l_b, o_b = self._on_device_block_lse(
                        q_r, k_sl, v_sl, q_rows=1, mask_tt=tail_mask
                    )
                    k_sl.deallocate(True)
                    v_sl.deallocate(True)
                    q_r.deallocate(True)
                    lse_state = online_lse_merge(lse_state, m_b, l_b, o_b)

                assert lse_state is not None
                ao = (lse_state[2] / lse_state[1]).transpose(1, 2).contiguous().view(
                    1, 1, 1, self.cfg.hidden_size
                )
                ao_pad = torch.zeros((1, 1, TILE_SIZE, self.cfg.hidden_size), dtype=torch.bfloat16)
                ao_pad[0, 0, 0, :] = ao[0, 0, 0].to(torch.bfloat16)
                attn_cat = ttnn.from_torch(
                    ao_pad,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

            # If this step just completed a full 1024-token tail page, promote it to sealed/host!
            if seal_after_step:
                max_sealed = max(0, self.max_dev_pages - 1)
                if max_sealed == 0:
                    if self.attn_mode == "fp32_lse" and self._host_tail_k[idx] is not None and self._host_tail_v[idx] is not None:
                        kh = self._host_tail_k[idx].clone()
                        vh = self._host_tail_v[idx].clone()
                    else:
                        kh = ttnn.to_torch(self.dev_tail_k[idx])[0, :, :page_sz, :].to(torch.bfloat16).contiguous()
                        vh = ttnn.to_torch(self.dev_tail_v[idx])[0, :, :page_sz, :].to(torch.bfloat16).contiguous()
                    self.host_kv_pages[idx].append((kh, vh))
                else:
                    # Clone tail into a sealed on-device page and evict oldest if needed
                    k_clone = ttnn.clone(self.dev_tail_k[idx], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    v_clone = ttnn.clone(self.dev_tail_v[idx], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    self.dev_sealed_pages[idx].append((k_clone, v_clone))
                    if self.attn_mode == "fp32_lse" and self._host_tail_k[idx] is not None and self._host_tail_v[idx] is not None:
                        self._host_hot_mirror_k[idx].append(self._host_tail_k[idx].clone())
                        self._host_hot_mirror_v[idx].append(self._host_tail_v[idx].clone())
                    self._evict_oldest_dev_page_if_needed(idx)
                if self.attn_mode == "fp32_lse":
                    self._host_tail_k[idx] = torch.zeros(
                        (self.cfg.num_kv_heads, page_sz, self.cfg.head_dim), dtype=torch.bfloat16
                    )
                    self._host_tail_v[idx] = torch.zeros(
                        (self.cfg.num_kv_heads, page_sz, self.cfg.head_dim), dtype=torch.bfloat16
                    )

            attn_proj = ttnn.matmul(
                attn_cat,
                lw.w_o,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                core_grid=self.core_grid,
                compute_kernel_config=self.attn_compute_cfg,
            )
            attn_cat.deallocate(True)

            x_res = ttnn.add(x, attn_proj, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            attn_proj.deallocate(True)
            x.deallocate(True)

            x = self._run_mlp(x_res, lw)

            if return_layer_outputs:
                traces[f"layer_{idx}"] = ttnn.to_torch(x)[0, 0, :1, :].float().unsqueeze(1)

        self.dev_tail_len = 0 if seal_after_step else tail_valid
        self.total_cached_tokens = cur_pos + 1

        x_final = ttnn.rms_norm(
            x,
            weight=self.final_norm_w,
            epsilon=self.cfg.rms_norm_eps,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x.deallocate(True)

        if return_layer_outputs:
            traces["final_norm"] = ttnn.to_torch(x_final)[0, 0, :1, :].float().unsqueeze(1)

        logits = self._run_lm_head(x_final, 1)
        x_final.deallocate(True)
        return logits, traces

    # ------------------------------------------------------------------
    # High-Level Sampling & Generation APIs
    # ------------------------------------------------------------------

    @staticmethod
    def _sample_next_token(
        logits_row: torch.Tensor,
        *,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        generator: Optional[torch.Generator] = None,
    ) -> int:
        if temperature <= 0.0:
            return int(torch.argmax(logits_row).item())
        scaled = logits_row / max(temperature, 1e-6)
        if top_k > 0 and top_k < scaled.numel():
            vals, idxs = torch.topk(scaled, top_k)
            probs = torch.softmax(vals, dim=-1)
            if top_p < 1.0:
                cdf = torch.cumsum(probs, dim=-1)
                keep = cdf <= top_p
                keep[0] = True
                probs = probs * keep.float()
                probs = probs / probs.sum()
            choice = int(torch.multinomial(probs, 1, generator=generator).item())
            return int(idxs[choice].item())
        probs = torch.softmax(scaled, dim=-1)
        return int(torch.multinomial(probs, 1, generator=generator).item())

    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: Optional[int] = 42,
        stop_token_ids: Optional[set[int]] = None,
    ) -> GenerationResult:
        """Single-prompt generation with chunked long-context prefill and `<think>...</think>` parsing."""
        stop_ids = self.tokenizer.stop_token_ids if stop_token_ids is None else stop_token_ids
        gen_rng = torch.Generator()
        if seed is not None:
            gen_rng.manual_seed(int(seed))

        t0 = time.perf_counter()
        logits, _ = self.prefill(prompt_ids, user_id=0)
        t_pre = time.perf_counter()

        next_tok = self._sample_next_token(
            logits[0], temperature=temperature, top_k=top_k, top_p=top_p, generator=gen_rng
        )
        generated: List[int] = [next_tok]
        pos = len(prompt_ids)

        t_dec_start = time.perf_counter()
        decode_steps = 0
        while len(generated) < max_new_tokens and pos < self.max_seq_len:
            if next_tok in stop_ids:
                break
            logits, _ = self.decode_step([next_tok], cur_pos=pos)
            next_tok = self._sample_next_token(
                logits[0], temperature=temperature, top_k=top_k, top_p=top_p, generator=gen_rng
            )
            generated.append(next_tok)
            pos += 1
            decode_steps += 1
        t_end = time.perf_counter()

        prefill_ms = (t_pre - t0) * 1000.0
        decode_ms = (t_end - t_dec_start) * 1000.0
        total_ms = (t_end - t0) * 1000.0
        visible_ids = [t for t in generated if t not in stop_ids]
        raw_text = self.tokenizer.decode(visible_ids, skip_special_tokens=False)
        thinking, answer = parse_deepseek_response(raw_text)

        return GenerationResult(
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(generated),
            generated_ids=generated,
            text=raw_text,
            thinking=thinking,
            answer=answer,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            total_ms=total_ms,
            decode_tok_s=(decode_steps / (decode_ms / 1000.0)) if decode_ms > 0 and decode_steps > 0 else 0.0,
            prefill_tok_s=(len(prompt_ids) / (prefill_ms / 1000.0)) if prefill_ms > 0 else 0.0,
        )

    def generate_batch(
        self,
        prompts_ids: Sequence[Sequence[int]],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: Optional[int] = 42,
        stop_token_ids: Optional[set[int]] = None,
    ) -> Tuple[List[GenerationResult], Dict[str, float]]:
        """Batched generation for `1..32` concurrent prompts via `group_attn_matmul`."""
        bsz = len(prompts_ids)
        if bsz < 1 or bsz > self.max_batch_size:
            raise ValueError(f"Batch size {bsz} exceeds engine max_batch_size={self.max_batch_size}")
        if self._use_paged_kv:
            # Single-user paged engine: run sequentially if called via generate_batch([p])
            res = self.generate(
                prompts_ids[0],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                stop_token_ids=stop_token_ids,
            )
            return [res], {
                "batch_size": 1.0,
                "prefill_ms": res.prefill_ms,
                "decode_ms": res.decode_ms,
                "total_ms": res.total_ms,
                "decode_steps": float(max(0, res.completion_tokens - 1)),
                "per_user_decode_tok_s": res.decode_tok_s,
                "aggregate_decode_tok_s": res.decode_tok_s,
                "prefill_tok_s": res.prefill_tok_s,
            }

        stop_ids = self.tokenizer.stop_token_ids if stop_token_ids is None else stop_token_ids
        gen_rng = torch.Generator()
        if seed is not None:
            gen_rng.manual_seed(int(seed))

        lengths = [len(p) for p in prompts_ids]
        max_len = max(lengths)
        left_pads = [max_len - l for l in lengths]
        padded_prompts: List[List[int]] = []
        for p, lp in zip(prompts_ids, left_pads):
            if lp > 0:
                padded_prompts.append([self.cfg.pad_token_id] * lp + list(p))
            else:
                padded_prompts.append(list(p))

        t0 = time.perf_counter()
        first_tokens: List[int] = []
        for u, p in enumerate(padded_prompts):
            logits, _ = self.prefill(p, user_id=u)
            tok = self._sample_next_token(
                logits[0], temperature=temperature, top_k=top_k, top_p=top_p, generator=gen_rng
            )
            first_tokens.append(tok)
        t_pre = time.perf_counter()

        generated: List[List[int]] = [[t] for t in first_tokens]
        finished = [t in stop_ids for t in first_tokens]
        cur_tokens = list(first_tokens)
        pos = max_len

        t_dec_start = time.perf_counter()
        decode_steps = 0
        eff_left_pads = left_pads if any(lp > 0 for lp in left_pads) else None
        while decode_steps < max_new_tokens - 1 and pos < self.max_seq_len and not all(finished):
            logits, _ = self.decode_step(cur_tokens, cur_pos=pos, left_pads=eff_left_pads)
            next_batch: List[int] = []
            for u in range(bsz):
                if finished[u]:
                    next_batch.append(self.cfg.eos_token_id)
                else:
                    tok = self._sample_next_token(
                        logits[u], temperature=temperature, top_k=top_k, top_p=top_p, generator=gen_rng
                    )
                    generated[u].append(tok)
                    next_batch.append(tok)
                    if tok in stop_ids:
                        finished[u] = True
            cur_tokens = next_batch
            pos += 1
            decode_steps += 1
        t_end = time.perf_counter()

        prefill_ms = (t_pre - t0) * 1000.0
        decode_ms = (t_end - t_dec_start) * 1000.0
        total_ms = (t_end - t0) * 1000.0
        agg_decode_toks = decode_steps * bsz
        agg_decode_tok_s = (agg_decode_toks / (decode_ms / 1000.0)) if decode_ms > 0 and decode_steps > 0 else 0.0

        results: List[GenerationResult] = []
        for u in range(bsz):
            vis_ids = [t for t in generated[u] if t not in stop_ids]
            raw_text = self.tokenizer.decode(vis_ids, skip_special_tokens=False)
            thinking, answer = parse_deepseek_response(raw_text)
            results.append(
                GenerationResult(
                    prompt_tokens=lengths[u],
                    completion_tokens=len(generated[u]),
                    generated_ids=generated[u],
                    text=raw_text,
                    thinking=thinking,
                    answer=answer,
                    prefill_ms=prefill_ms / bsz,
                    decode_ms=decode_ms,
                    total_ms=total_ms,
                    decode_tok_s=(decode_steps / (decode_ms / 1000.0)) if decode_ms > 0 and decode_steps > 0 else 0.0,
                    prefill_tok_s=(sum(lengths) / (prefill_ms / 1000.0)) if prefill_ms > 0 else 0.0,
                )
            )

        summary = {
            "batch_size": float(bsz),
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "total_ms": total_ms,
            "decode_steps": float(decode_steps),
            "per_user_decode_tok_s": (decode_steps / (decode_ms / 1000.0)) if decode_ms > 0 and decode_steps > 0 else 0.0,
            "aggregate_decode_tok_s": agg_decode_tok_s,
            "prefill_tok_s": (sum(lengths) / (prefill_ms / 1000.0)) if prefill_ms > 0 else 0.0,
        }
        return results, summary


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Run DeepSeek-R1-Distill-Qwen-7B natively on Tenstorrent Grayskull e75."
    )
    parser.add_argument("--model", default=DEFAULT_DEEPSEEK_MODEL)
    parser.add_argument("--profile", default="bfp4_mlp", choices=list(DeepSeekR1E75Engine.VALID_PROFILES))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--kv-offload", default="auto", choices=list(DeepSeekR1E75Engine.VALID_KV_OFFLOAD))
    parser.add_argument("--on-device-kv-tokens", type=int, default=None)
    parser.add_argument("--attn-mode", default="on_device", choices=list(DeepSeekR1E75Engine.VALID_ATTN_MODES))
    parser.add_argument("--prompt", default="What is 17 * 23? Think briefly and give the final integer.")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--cache-dir", default=str(Path(__file__).resolve().parent / ".tt_weight_cache"))
    args = parser.parse_args()

    with DeepSeekR1E75Engine(
        args.model,
        device_id=1,
        weight_profile=args.profile,
        max_batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        kv_offload=args.kv_offload,
        on_device_kv_tokens=args.on_device_kv_tokens,
        attn_mode=args.attn_mode,
        cache_dir=args.cache_dir,
    ) as engine:
        print("DRAM report:", json.dumps(engine.dram_report(), indent=2))
        msgs = [{"role": "user", "content": args.prompt}]
        enable_thinking = False if args.no_think else None
        formatted = engine.tokenizer.format_chat(msgs, enable_thinking=enable_thinking)
        ids = engine.tokenizer.encode(formatted)
        _ = engine.generate(ids, max_new_tokens=4, temperature=0.0)
        res = engine.generate(ids, max_new_tokens=args.max_tokens, temperature=0.0)
        print(f"Prompt tokens: {res.prompt_tokens}, Completion tokens: {res.completion_tokens}")
        print(f"Prefill: {res.prefill_ms:.1f} ms ({res.prefill_tok_s:.1f} tok/s)")
        print(f"Decode:  {res.decode_ms:.1f} ms ({res.decode_tok_s:.2f} tok/s)")
        print(f"Thinking:\n{res.thinking}")
        print(f"Answer:\n{res.answer}")
