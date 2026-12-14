"""Native Tenstorrent Grayskull e75 (`device_id=1`) `ttnn` Inference Engine for Qwen3.

Built for `tt-metal v0.55.0` on Grayskull e75 (11x8 = 88 worker cores, 1000 MHz, 8 GB DRAM).
Supports both `qwen3:0.6b` (bring-up) and `qwen3:4b-q4_K_M` (primary target), with:
  - 100% on-device transformer blocks (RMSNorm, fused QKV, per-head QK-Norm before RoPE,
    RoPE, persistent bfloat16 KV cache, GQA prefill SDPA, GQA decode attention, SwiGLU MLP
    with fused SiLU, final RMSNorm, and 4-chunk LM head for 151,936 vocab).
  - Single-user long-context mode (`max_batch_size=1`, up to `max_seq_len=2048`) AND
    batched decode mode (`max_batch_size=32`, `B=1..32` via `group_attn_matmul`).
  - Configurable weight precision profiles:
      * `bfp8`     : all linear + LM head weights in `ttnn.bfloat8_b` (HiFi2) — ~4.27 GB on 4B
      * `bfp8_hifi4`: all linear + LM head weights in `ttnn.bfloat8_b` (HiFi4) — max fidelity
      * `bfp4_mlp` : attention + LM head in `bfloat8_b`, MLP weights in `bfloat4_b` — ~2.93 GB on 4B
  - Explicit Grayskull hardware guards:
      * Always pins to `device_id=1` and verifies 11x8 (88-core) e75 worker grid.
      * Uses `bfloat16` KV cache (required on Grayskull by tt-metal #12931 in `update_cache_op.cpp`).
      * Uses `group_attn_matmul` (batched) / `matmul` (B=1) for decode because
        `scaled_dot_product_attention_decode` fails JIT compilation on Grayskull v0.55.0
        (`TILE_HEIGHT` macro conflict in `tt_llk_grayskull/common/inc/ckernel_defs.h`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import ttnn

from gguf_loader import (
    GGUFReader,
    Qwen3Config,
    Qwen3GGUFTokenizer,
    precompute_rope_cos_sin,
)
from paged_kv_offload import (
    HostColdPageStore,
    KVStrategy,
    kv_kib_per_token,
    max_safe_ctx_e75,
    merge_online_softmax,
    select_kv_strategy,
)

TILE_SIZE = 32
LM_HEAD_NUM_CHUNKS = 4  # 151936 / 4 = 37984 = 1187 * 32 (exact tile multiple!)
DEFAULT_PREFILL_CHUNK_SIZE = 256
DECODE_BLOCK_BATCH = 8  # 8 blocks * 256 tokens = 2,048 tokens per online-softmax batch


def _next_pow2_min8(n: int) -> int:
    v = 8
    while v < n:
        v *= 2
    return v


def _round_up_tile(n: int) -> int:
    return ((n + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE


def _safe_slice(
    tensor: ttnn.Tensor,
    starts: Tuple[int, ...],
    ends: Tuple[int, ...],
) -> Tuple[ttnn.Tensor, bool]:
    """Slice `tensor` safely; never aliases a full-shape persistent buffer for deallocation.

    In `tt-metal v0.55.0`, calling `ttnn.slice` with `starts=(0,...)` and `ends==tensor.shape`
    returns a zero-copy alias of the input tensor. Calling `.deallocate(True)` on that return
    value frees the underlying persistent DRAM buffer in-place! This helper returns
    `(result_tensor, owns_buffer)` so callers only deallocate when `owns_buffer` is True.
    """
    shape = tuple(int(d) for d in tensor.shape)
    if all(s == 0 for s in starts) and tuple(ends) == shape:
        return tensor, False
    out = ttnn.slice(
        tensor,
        starts=starts,
        ends=ends,
        steps=(1,) * len(starts),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return out, True


def _bytes_per_elem(dtype: ttnn.DataType) -> float:
    if dtype == ttnn.bfloat16:
        return 2.0
    if dtype == ttnn.bfloat8_b:
        return 1088.0 / 1024.0  # 1.0625 B/elem (1024 mantissas + 64 shared exponents per 32x32 tile)
    if dtype == ttnn.bfloat4_b:
        return 576.0 / 1024.0   # 0.5625 B/elem (512 nibbles + 64 shared exponents per 32x32 tile)
    if dtype == ttnn.float32:
        return 4.0
    return 2.0


@dataclass
class LayerWeightsTT:
    attn_norm: ttnn.Tensor
    w_qkv: ttnn.Tensor
    q_norm: ttnn.Tensor
    k_norm: ttnn.Tensor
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
    prefill_ms: float
    decode_ms: float
    total_ms: float
    decode_tok_s: float
    prefill_tok_s: float


class Qwen3E75Engine:
    """Native Grayskull e75 `ttnn` inference engine for Qwen3."""

    def __init__(
        self,
        model_name: str = "qwen3:4b-q4_K_M",
        *,
        device_id: int = 1,
        weight_profile: str = "bfp8",
        max_batch_size: int = 1,
        max_seq_len: int = 512,
        kv_offload: str = "auto",
        cold_attn_backend: str = "host_avx512",
        prefill_chunk_size: int = DEFAULT_PREFILL_CHUNK_SIZE,
        hot_window_tokens: int = 4096,
        cold_page_size: int = 512,
        lm_head_chunks: int = LM_HEAD_NUM_CHUNKS,
        verify_e75_grid: bool = True,
        device: Optional[Any] = None,
        cache_dir: Optional[str | Path] = None,
    ):
        if weight_profile not in ("bfp8", "bfp8_hifi4", "bfp4_mlp"):
            raise ValueError(f"Unsupported weight_profile: {weight_profile}")
        if max_batch_size < 1 or max_batch_size > 32:
            raise ValueError(f"max_batch_size must be in [1, 32], got {max_batch_size}")
        if prefill_chunk_size % TILE_SIZE != 0 or prefill_chunk_size < TILE_SIZE:
            raise ValueError(f"prefill_chunk_size={prefill_chunk_size} must be a positive multiple of {TILE_SIZE}")
        if max_seq_len % TILE_SIZE != 0:
            max_seq_len = _round_up_tile(max_seq_len)
        rope_table_len = (
            ((max_seq_len + prefill_chunk_size - 1) // prefill_chunk_size) * prefill_chunk_size
            if max_seq_len > prefill_chunk_size
            else max_seq_len
        )

        self.model_name = model_name
        self.device_id = device_id
        self.weight_profile = weight_profile
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.kv_offload_requested = kv_offload
        self.cold_attn_backend = cold_attn_backend
        self.prefill_chunk_size = prefill_chunk_size
        self.hot_window_tokens_requested = hot_window_tokens
        self.cold_page_size = cold_page_size
        self.lm_head_chunks = lm_head_chunks
        self._owns_device = device is None
        self.device = device
        self._closed = False
        self.cache_dir: Optional[Path] = None
        if cache_dir is not None:
            safe_model = model_name.replace(":", "_").replace("/", "_")
            self.cache_dir = Path(cache_dir) / f"{safe_model}_{weight_profile}"
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.dram_bytes: Dict[str, int] = {
            "attention_weights": 0,
            "mlp_weights": 0,
            "norm_and_rope": 0,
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

        # Select dtypes & compute kernel configs per profile
        self.attn_weight_dtype = ttnn.bfloat8_b
        self.lm_head_dtype = ttnn.bfloat8_b
        self.mlp_weight_dtype = (
            ttnn.bfloat4_b if weight_profile == "bfp4_mlp" else ttnn.bfloat8_b
        )
        attn_fid = (
            ttnn.MathFidelity.HiFi4
            if weight_profile == "bfp8_hifi4"
            else ttnn.MathFidelity.HiFi2
        )
        mlp_fid = (
            ttnn.MathFidelity.HiFi4
            if weight_profile == "bfp8_hifi4"
            else ttnn.MathFidelity.HiFi2
        )
        self.attn_compute_cfg = ttnn.GrayskullComputeKernelConfig(
            math_fidelity=attn_fid,
            math_approx_mode=False,
        )
        self.mlp_compute_cfg = ttnn.GrayskullComputeKernelConfig(
            math_fidelity=mlp_fid,
            math_approx_mode=False,
        )
        self.lm_head_compute_cfg = ttnn.GrayskullComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
        )

        # Load GGUF weights layer-by-layer directly to e75 DRAM
        with GGUFReader(model_name) as reader:
            self.gguf_path: Path = reader.path
            self.cfg: Qwen3Config = reader.get_config()
            self.tokenizer: Qwen3GGUFTokenizer = reader.build_tokenizer()
            self.gguf_tensor_types = reader.tensor_type_summary()

            # Keep input token embedding on host in bfloat16 (instant lookup, saves ~778 MB e75 DRAM)
            embed_cache = (self.cache_dir / "embed_tokens_bf16.pt") if self.cache_dir else None
            if embed_cache is not None and embed_cache.is_file():
                self.embed_tokens_host = torch.load(embed_cache, map_location="cpu")
                embed_f32 = None
            else:
                embed_f32 = reader.read_tensor_torch("token_embd.weight", dtype=torch.float32)
                self.embed_tokens_host = embed_f32.to(torch.bfloat16).contiguous()
                if embed_cache is not None:
                    torch.save(self.embed_tokens_host, embed_cache)

            # LM Head (tied or untied), transposed to (hidden_size, vocab_size) and chunked along vocab
            self._upload_lm_head(reader, embed_f32)
            if embed_f32 is not None:
                del embed_f32

            # Final RMSNorm
            self.final_norm_w = self._load_or_cache(
                "output_norm",
                lambda: reader.read_tensor_torch("output_norm.weight", dtype=torch.float32).view(1, 1, 1, -1),
                ttnn.bfloat16,
                "norm_and_rope",
            )

            # RoPE cos/sin tables on device: (1, 1, rope_table_len, head_dim)
            cos_pt, sin_pt = precompute_rope_cos_sin(
                self.cfg.head_dim, rope_table_len, self.cfg.rope_theta
            )
            self.cos_pt = cos_pt
            self.sin_pt = sin_pt
            self.cos_tt = self._to_dev(cos_pt[None, None, :, :], ttnn.bfloat16, "norm_and_rope")
            self.sin_tt = self._to_dev(sin_pt[None, None, :, :], ttnn.bfloat16, "norm_and_rope")

            # Transformer layers
            self.layers: List[LayerWeightsTT] = []
            for idx in range(self.cfg.num_layers):
                p = f"blk.{idx}"
                attn_norm = self._load_or_cache(
                    f"L{idx}_attn_norm",
                    lambda p=p: reader.read_tensor_torch(f"{p}.attn_norm.weight").view(1, 1, 1, -1),
                    ttnn.bfloat16,
                    "norm_and_rope",
                )
                q_norm = self._load_or_cache(
                    f"L{idx}_q_norm",
                    lambda p=p: reader.read_tensor_torch(f"{p}.attn_q_norm.weight").view(1, 1, 1, -1),
                    ttnn.bfloat16,
                    "norm_and_rope",
                )
                k_norm = self._load_or_cache(
                    f"L{idx}_k_norm",
                    lambda p=p: reader.read_tensor_torch(f"{p}.attn_k_norm.weight").view(1, 1, 1, -1),
                    ttnn.bfloat16,
                    "norm_and_rope",
                )
                ffn_norm = self._load_or_cache(
                    f"L{idx}_ffn_norm",
                    lambda p=p: reader.read_tensor_torch(f"{p}.ffn_norm.weight").view(1, 1, 1, -1),
                    ttnn.bfloat16,
                    "norm_and_rope",
                )

                # Fuse Q, K, V in contiguous [Q_all, K_all, V_all] order matching nlp_create_qkv_heads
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
                    LayerWeightsTT(
                        attn_norm=attn_norm,
                        w_qkv=w_qkv,
                        q_norm=q_norm,
                        k_norm=k_norm,
                        w_o=w_o,
                        ffn_norm=ffn_norm,
                        w_gate=w_gate,
                        w_up=w_up,
                        w_down=w_down,
                    )
                )

        # Resolve KV placement strategy using actual uploaded weight DRAM footprint
        weights_gib = sum(self.dram_bytes.values()) / (1024.0 ** 3)
        kv_kib = kv_kib_per_token(self.cfg.num_layers, self.cfg.num_kv_heads, self.cfg.head_dim, 2)
        self.kv_strategy: KVStrategy = select_kv_strategy(
            weights_gib=weights_gib,
            kv_kib_per_tok=kv_kib,
            max_seq_len=self.max_seq_len,
            batch_size=self.max_batch_size,
            kv_offload=self.kv_offload_requested,
            cold_attn_backend=self.cold_attn_backend,
            chunk_size=self.prefill_chunk_size,
            page_size=self.cold_page_size,
            hot_window_tokens=self.hot_window_tokens_requested,
        )

        # Use legacy contiguous KV cache ONLY for short compact on-device profiles
        # (preserves v0.1.0 group_attn_matmul B=32 fast path with zero overhead).
        self._use_paged_kv: bool = not (
            self.kv_strategy.active_mode == "on_device"
            and (
                self.max_seq_len <= self.prefill_chunk_size
                or (self.max_batch_size == 32 and self.max_seq_len <= 512)
            )
        )
        self._kv_block_size: int = self.prefill_chunk_size
        self._blocks_per_user: int = (
            math.ceil(self.kv_strategy.hot_window_tokens / self._kv_block_size)
            if self._use_paged_kv
            else 0
        )

        # Allocate persistent KV caches in bfloat16 DRAM (Grayskull #12931 requires bfloat16 cache)
        self.k_caches: List[ttnn.Tensor] = []
        self.v_caches: List[ttnn.Tensor] = []
        self.k_tail_caches: List[ttnn.Tensor] = []
        self.v_tail_caches: List[ttnn.Tensor] = []
        self._page_table_cache: Dict[Tuple[int, ...], ttnn.Tensor] = {}
        self.cold_kv_store: Optional[HostColdPageStore] = (
            HostColdPageStore(
                num_layers=self.cfg.num_layers,
                num_kv_heads=self.cfg.num_kv_heads,
                head_dim=self.cfg.head_dim,
                page_size=self.kv_strategy.page_size,
            )
            if self.kv_strategy.active_mode == "host_ram"
            else None
        )
        # Per-user logical/hot tracking for paged & host-RAM tiered modes
        self._user_seq_lens: List[int] = [0 for _ in range(self.max_batch_size)]
        self._hot_start_pos: int = 0
        self._hot_phys_blocks: List[int] = []
        self._free_hot_blocks: List[int] = []
        self._allocate_kv_caches()

        # Precompute attention scale & SDPA program configs for chunked FlashAttention-2
        # exp_approx_mode=False ensures exact online-softmax rescaling across 16K–40K tokens!
        self.attn_scale = 1.0 / math.sqrt(self.cfg.head_dim)
        self.sdpa_chunk_cfg_128 = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid_coord,
            q_chunk_size=128,
            k_chunk_size=128,
            exp_approx_mode=False,
        )
        self.sdpa_chunk_cfg_64 = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid_coord,
            q_chunk_size=64,
            k_chunk_size=64,
            exp_approx_mode=False,
        )
        self.load_time_s = time.perf_counter() - t0

        # Reusable decode mask cache keyed by (kv_pad, tuple_of_valid_lens)
        self._decode_mask_cache: Dict[Tuple[int, Tuple[int, ...]], ttnn.Tensor] = {}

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
        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"{name}.bin"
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

    def _upload_lm_head(self, reader: GGUFReader, embed_f32: Optional[torch.Tensor]) -> None:
        vocab = self.cfg.vocab_size
        chunks = self.lm_head_chunks
        if vocab % chunks != 0:
            raise ValueError(f"vocab_size={vocab} not divisible by lm_head_chunks={chunks}")
        chunk_size = vocab // chunks
        if chunk_size % TILE_SIZE != 0:
            raise ValueError(f"LM head chunk_size={chunk_size} must be a multiple of {TILE_SIZE}")
        self.lm_head_chunk_size = chunk_size
        self.lm_head_weights: List[ttnn.Tensor] = []

        # Check if all LM head chunks are already cached on disk
        all_cached = self.cache_dir is not None and all(
            (self.cache_dir / f"lm_head_c{c}.bin").is_file() for c in range(chunks)
        )
        lm_w_f32: Optional[torch.Tensor] = None
        if not all_cached:
            if self.cfg.tie_word_embeddings:
                lm_w_f32 = (
                    embed_f32
                    if embed_f32 is not None
                    else reader.read_tensor_torch("token_embd.weight", dtype=torch.float32)
                )
            else:
                lm_w_f32 = reader.read_tensor_torch("output.weight", dtype=torch.float32)

        for c in range(chunks):
            def _make_chunk(c: int = c) -> torch.Tensor:
                assert lm_w_f32 is not None
                return lm_w_f32[c * chunk_size : (c + 1) * chunk_size, :].T.contiguous()[None, None, :, :]

            self.lm_head_weights.append(
                self._load_or_cache(f"lm_head_c{c}", _make_chunk, self.lm_head_dtype, "lm_head_weights")
            )
        if lm_w_f32 is not None:
            del lm_w_f32

    def _allocate_kv_caches(self) -> None:
        if not self._use_paged_kv:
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
            return

        # Paged block pool: [num_blocks, n_kv, block_size=256, head_dim]
        # Identical total element count to contiguous, while enabling native
        # paged_fill_cache + chunked_scaled_dot_product_attention + host-RAM eviction.
        num_blocks = self.max_batch_size * self._blocks_per_user
        paged_shape = (
            num_blocks,
            self.cfg.num_kv_heads,
            self._kv_block_size,
            self.cfg.head_dim,
        )
        zeros_paged = torch.zeros(paged_shape, dtype=torch.bfloat16)
        tail_shape = (
            self.max_batch_size,
            self.cfg.num_kv_heads,
            self._kv_block_size,
            self.cfg.head_dim,
        )
        zeros_tail = torch.zeros(tail_shape, dtype=torch.bfloat16)
        for _ in range(self.cfg.num_layers):
            self.k_caches.append(self._to_dev(zeros_paged, ttnn.bfloat16, "kv_cache"))
            self.v_caches.append(self._to_dev(zeros_paged, ttnn.bfloat16, "kv_cache"))
            self.k_tail_caches.append(self._to_dev(zeros_tail, ttnn.bfloat16, "kv_cache"))
            self.v_tail_caches.append(self._to_dev(zeros_tail, ttnn.bfloat16, "kv_cache"))
        self._hot_phys_blocks = []
        self._free_hot_blocks = list(range(num_blocks))

    def _get_page_table_tt(self, block_ids: Sequence[int]) -> ttnn.Tensor:
        """Build or fetch a 32-byte-aligned INT32 ROW_MAJOR page table tensor [1, pt_cols]."""
        pt_cols = _next_pow2_min8(max(1, len(block_ids)))
        padded = tuple(int(b) for b in block_ids) + (0,) * (pt_cols - len(block_ids))
        cached = self._page_table_cache.get(padded)
        if cached is not None:
            return cached
        if len(self._page_table_cache) >= 256:
            old_k, old_v = next(iter(self._page_table_cache.items()))
            old_v.deallocate(True)
            del self._page_table_cache[old_k]
        pt_host = torch.tensor([list(padded)], dtype=torch.int32)
        pt_tt = ttnn.from_torch(
            pt_host,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._page_table_cache[padded] = pt_tt
        return pt_tt

    def reset_kv_cache(self) -> None:
        """Clear logical KV tracking and Host-RAM cold pages (DRAM buffers reused in-place)."""
        self._user_seq_lens = [0 for _ in range(self.max_batch_size)]
        self._hot_start_pos = 0
        if self._use_paged_kv:
            num_blocks = self.max_batch_size * self._blocks_per_user
            self._hot_phys_blocks = []
            self._free_hot_blocks = list(range(num_blocks))
        if self.cold_kv_store is not None:
            self.cold_kv_store.reset()

    def dram_report(self) -> Dict[str, Any]:
        total_b = sum(self.dram_bytes.values())
        if self.kv_strategy.active_mode == "host_ram":
            kv_layout = "paged_host_ram"
        elif self._use_paged_kv:
            kv_layout = "paged_on_device"
        else:
            kv_layout = "contiguous_on_device"
        return {
            "device_id": self.device_id,
            "worker_grid": f"{self.grid_coord.x}x{self.grid_coord.y}",
            "worker_cores": int(self.grid_coord.x * self.grid_coord.y),
            "weight_profile": self.weight_profile,
            "max_batch_size": self.max_batch_size,
            "max_seq_len": self.max_seq_len,
            "kv_layout": kv_layout,
            "kv_strategy": self.kv_strategy.to_dict(),
            "breakdown_mb": {k: round(v / (1024 * 1024), 2) for k, v in self.dram_bytes.items()},
            "total_allocated_mb": round(total_b / (1024 * 1024), 2),
            "total_allocated_gb": round(total_b / (1024 ** 3), 3),
            "device_dram_capacity_gb": 8.0,
            "headroom_gb": round(8.0 - total_b / (1024 ** 3), 3),
            "host_ram_kv_gb": round(self.cold_kv_store.host_ram_gb(), 3) if self.cold_kv_store else 0.0,
            "load_time_s": round(self.load_time_s, 2),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for cache_dict in (
            getattr(self, "_decode_mask_cache", {}),
            getattr(self, "_page_table_cache", {}),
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
            getattr(self, "k_tail_caches", []),
            getattr(self, "v_tail_caches", []),
            getattr(self, "lm_head_weights", []),
        ):
            for t in lst:
                try:
                    t.deallocate(True)
                except Exception:
                    pass
            lst.clear()
        if getattr(self, "cold_kv_store", None) is not None:
            self.cold_kv_store.reset()
        for lw in getattr(self, "layers", []):
            for attr in ("attn_norm", "w_qkv", "q_norm", "k_norm", "w_o", "ffn_norm", "w_gate", "w_up", "w_down"):
                try:
                    getattr(lw, attr).deallocate(True)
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

    def __enter__(self) -> "Qwen3E75Engine":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal Transformer Ops
    # ------------------------------------------------------------------

    def _run_lm_head(self, x_norm: ttnn.Tensor, num_rows: int) -> torch.Tensor:
        """Compute chunked LM head on device and return host float32 logits (num_rows, vocab)."""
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

    def _get_decode_mask(
        self,
        kv_pad: int,
        valid_lens: Sequence[int],
        left_pads: Optional[Sequence[int]] = None,
    ) -> ttnn.Tensor:
        """Build or fetch a cached bfloat16 additive decode mask of shape (1, 1, 32, kv_pad)."""
        if left_pads is None:
            key = (kv_pad, tuple(int(v) for v in valid_lens))
        else:
            key = (kv_pad, tuple((int(lp), int(vl)) for lp, vl in zip(left_pads, valid_lens)))  # type: ignore[arg-type]

        cached = self._decode_mask_cache.get(key)
        if cached is not None:
            return cached

        # Cap cache size to keep DRAM tidy
        if len(self._decode_mask_cache) >= 64:
            old_k, old_v = next(iter(self._decode_mask_cache.items()))
            old_v.deallocate(True)
            del self._decode_mask_cache[old_k]

        mask = torch.full((1, 1, TILE_SIZE, kv_pad), -1e9, dtype=torch.bfloat16)
        for row_idx, vl in enumerate(valid_lens):
            lp = int(left_pads[row_idx]) if left_pads is not None else 0
            if vl > lp:
                mask[0, 0, row_idx, lp:vl] = 0.0
        # Unused rows get position 0 unmasked so softmax never sees all -inf -> NaN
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

    def _run_mlp(self, x: ttnn.Tensor, lw: LayerWeightsTT) -> ttnn.Tensor:
        """SwiGLU MLP: residual + down(silu(gate(norm(x))) * up(norm(x)))."""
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

    def _run_qkv_qk_rope(
        self,
        x: ttnn.Tensor,
        lw: LayerWeightsTT,
        cos_t: ttnn.Tensor,
        sin_t: ttnn.Tensor,
        decode_pos: Optional[int] = None,
    ) -> Tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """RMSNorm -> fused QKV -> head split -> Qwen3 QK-Norm -> RoPE."""
        x_norm = ttnn.rms_norm(
            x,
            weight=lw.attn_norm,
            epsilon=self.cfg.rms_norm_eps,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        qkv = ttnn.matmul(
            x_norm,
            lw.w_qkv,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            core_grid=self.core_grid,
            compute_kernel_config=self.attn_compute_cfg,
        )
        x_norm.deallocate(True)

        q, k, v = ttnn.experimental.nlp_create_qkv_heads(
            qkv,
            num_heads=self.cfg.num_attention_heads,
            num_kv_heads=self.cfg.num_kv_heads,
            transpose_k_heads=False,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        qkv.deallocate(True)

        q_n = ttnn.rms_norm(
            q, weight=lw.q_norm, epsilon=self.cfg.rms_norm_eps, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        q.deallocate(True)
        k_n = ttnn.rms_norm(
            k, weight=lw.k_norm, epsilon=self.cfg.rms_norm_eps, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        k.deallocate(True)

        if decode_pos is None:
            q_r = ttnn.experimental.rotary_embedding(
                q_n, cos_t, sin_t, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            k_r = ttnn.experimental.rotary_embedding(
                k_n, cos_t, sin_t, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        else:
            q_r = ttnn.experimental.rotary_embedding(
                q_n, cos_t, sin_t, decode_pos, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            k_r = ttnn.experimental.rotary_embedding(
                k_n, cos_t, sin_t, decode_pos, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        q_n.deallocate(True)
        k_n.deallocate(True)
        return q_r, k_r, v

    def _run_attn_out_and_mlp(
        self,
        x: ttnn.Tensor,
        attn: ttnn.Tensor,
        lw: LayerWeightsTT,
    ) -> ttnn.Tensor:
        """nlp_concat_heads -> W_o -> residual add -> SwiGLU MLP + residual."""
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
        return self._run_mlp(x_res, lw)

    def _sdpa_cfg_for_chunk(self, c_pad: int, chunk_start_idx: int) -> Any:
        if c_pad % 128 == 0 and chunk_start_idx % 128 == 0:
            return self.sdpa_chunk_cfg_128
        if c_pad % 64 == 0 and chunk_start_idx % 64 == 0:
            return self.sdpa_chunk_cfg_64
        return ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.grid_coord,
            q_chunk_size=32,
            k_chunk_size=32,
            exp_approx_mode=False,
        )

    def _run_final_norm_and_lm_head(
        self,
        x_last_chunk: ttnn.Tensor,
        c_len: int,
        c_pad: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run final RMSNorm on the last chunk and 4-chunk LM head on the last token's tile."""
        x_final = ttnn.rms_norm(
            x_last_chunk,
            weight=self.final_norm_w,
            epsilon=self.cfg.rms_norm_eps,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x_last_chunk.deallocate(True)
        x_final_host = ttnn.to_torch(x_final)[0, 0, :c_len, :].float()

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
        return tile_logits[offset_in_tile : offset_in_tile + 1, :], x_final_host

    # ------------------------------------------------------------------
    # Prefill & Decode Forward Passes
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
        """Prefill a single prompt into KV cache slot `user_id`.

        Automatically dispatches:
          - Single-shot prefill for legacy compact short contexts (`<= 256` tokens).
          - Chunk-outer FlashAttention-2 prefill (`chunk_size = 256`) for native on-device
            long context (`4K / 8K / 16K` on `4B bfp8`, `32K` on `0.6B`, and `B=4/8/16`).
          - Layer-outer chunked prefill with single-layer scratch KV + one-time cold prefix
            offload to Host DDR5 RAM when `kv_strategy.active_mode == "host_ram"` and
            `seq_len > hot_window_tokens` (`32K–40K` tokens on `4B bfp8`).
        """
        seq_len = len(token_ids)
        if seq_len == 0:
            raise ValueError("Prompt must contain at least 1 token")
        s_pad = _round_up_tile(seq_len)
        if s_pad > self.max_seq_len:
            raise ValueError(
                f"Prompt length {seq_len} (padded {s_pad}) exceeds engine max_seq_len={self.max_seq_len}"
            )
        if user_id < 0 or user_id >= self.max_batch_size:
            raise ValueError(f"user_id={user_id} out of range [0, {self.max_batch_size})")

        if self._use_paged_kv:
            if (
                self.kv_strategy.active_mode == "host_ram"
                and seq_len > self.kv_strategy.hot_window_tokens
            ):
                return self._prefill_layer_outer_host_ram(
                    token_ids,
                    return_layer_outputs=return_layer_outputs,
                    return_all_logits=return_all_logits,
                )
            return self._prefill_chunked_on_device(
                token_ids,
                user_id=user_id,
                return_layer_outputs=return_layer_outputs,
                return_all_logits=return_all_logits,
            )

        # Legacy compact single-shot path (s_pad <= 256 or B=32 short context)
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

        cos_sl, owns_cos = _safe_slice(self.cos_tt, (0, 0, 0, 0), (1, 1, s_pad, self.cfg.head_dim))
        sin_sl, owns_sin = _safe_slice(self.sin_tt, (0, 0, 0, 0), (1, 1, s_pad, self.cfg.head_dim))

        for idx, lw in enumerate(self.layers):
            q_r, k_r, v = self._run_qkv_qk_rope(x, lw, cos_sl, sin_sl)

            ttnn.fill_cache(self.k_caches[idx], k_r, user_id)
            ttnn.fill_cache(self.v_caches[idx], v, user_id)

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

            x = self._run_attn_out_and_mlp(x, attn, lw)

            if return_layer_outputs:
                traces[f"layer_{idx}"] = ttnn.to_torch(x)[0, 0, :seq_len, :].float().unsqueeze(0)

        if owns_cos:
            cos_sl.deallocate(True)
        if owns_sin:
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

    @torch.no_grad()
    def _prefill_chunked_on_device(
        self,
        token_ids: Sequence[int],
        *,
        user_id: int = 0,
        return_layer_outputs: bool = False,
        return_all_logits: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Chunk-outer FlashAttention-2 prefill (`chunk_size = 256`) natively in e75 DRAM."""
        seq_len = len(token_ids)
        chunk_size = self._kv_block_size
        user_block_base = user_id * self._blocks_per_user
        num_chunks = math.ceil(seq_len / chunk_size)

        if self.kv_strategy.active_mode == "host_ram":
            # Prompt fits entirely inside hot window (0 cold pages)
            if self.cold_kv_store is not None:
                self.cold_kv_store.reset()
            self._hot_start_pos = 0
            num_full = seq_len // chunk_size
            self._hot_phys_blocks = list(range(num_full))
            self._free_hot_blocks = list(range(num_full, self._blocks_per_user))

        self._user_seq_lens[user_id] = seq_len

        traces: Dict[str, torch.Tensor] = {}
        layer_trace_chunks: Dict[str, List[torch.Tensor]] = {}
        if return_layer_outputs:
            idx_all = torch.tensor(list(token_ids), dtype=torch.long)
            traces["embed"] = self.embed_tokens_host[idx_all].float().unsqueeze(0)
            for idx in range(self.cfg.num_layers):
                layer_trace_chunks[f"layer_{idx}"] = []
            layer_trace_chunks["final_norm"] = []

        all_logits_chunks: List[torch.Tensor] = []
        last_logits: Optional[torch.Tensor] = None

        user_full_blocks = [user_block_base + c for c in range(num_chunks)]
        full_pt = self._get_page_table_tt(user_full_blocks)

        for c in range(num_chunks):
            pos = c * chunk_size
            c_tokens = token_ids[pos : pos + chunk_size]
            c_len = len(c_tokens)
            # For multi-chunk prompts (num_chunks > 1), pad the final chunk to full `chunk_size` (256)
            # so chunked_scaled_dot_product_attention always reuses the single fast 128x128 kernel!
            # Causal masking strictly prevents tokens < c_len from attending to zero-padded slots >= c_len.
            c_pad = chunk_size if num_chunks > 1 else _round_up_tile(c_len)
            phys_blk = user_block_base + c
            single_pt = self._get_page_table_tt([phys_blk])
            is_partial_tail = c_len < chunk_size

            emb = torch.zeros((1, 1, c_pad, self.cfg.hidden_size), dtype=torch.bfloat16)
            idx_t = torch.tensor(list(c_tokens), dtype=torch.long)
            emb[0, 0, :c_len, :] = self.embed_tokens_host[idx_t]

            x = ttnn.from_torch(
                emb,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

            cos_sl, owns_cos = _safe_slice(self.cos_tt, (0, 0, pos, 0), (1, 1, pos + c_pad, self.cfg.head_dim))
            sin_sl, owns_sin = _safe_slice(self.sin_tt, (0, 0, pos, 0), (1, 1, pos + c_pad, self.cfg.head_dim))
            sdpa_cfg = self._sdpa_cfg_for_chunk(c_pad, pos)

            for idx, lw in enumerate(self.layers):
                q_r, k_r, v = self._run_qkv_qk_rope(x, lw, cos_sl, sin_sl)

                # Write chunk K/V directly into physical page `phys_blk` on e75
                ttnn.experimental.paged_fill_cache(self.k_caches[idx], k_r, single_pt, batch_idx=0)
                ttnn.experimental.paged_fill_cache(self.v_caches[idx], v, single_pt, batch_idx=0)
                if is_partial_tail:
                    # Also populate tail buffer so decode_step can append at cur_pos % 256 via update_cache
                    ttnn.fill_cache(self.k_tail_caches[idx], k_r, user_id)
                    ttnn.fill_cache(self.v_tail_caches[idx], v, user_id)

                if c == 0:
                    attn = ttnn.transformer.scaled_dot_product_attention(
                        q_r,
                        k_r,
                        v,
                        is_causal=True,
                        scale=self.attn_scale,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        program_config=sdpa_cfg,
                        compute_kernel_config=self.attn_compute_cfg,
                    )
                else:
                    attn = ttnn.transformer.chunked_scaled_dot_product_attention(
                        q_r,
                        self.k_caches[idx],
                        self.v_caches[idx],
                        full_pt,
                        chunk_start_idx=pos,
                        scale=self.attn_scale,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        program_config=sdpa_cfg,
                        compute_kernel_config=self.attn_compute_cfg,
                    )
                q_r.deallocate(True)
                k_r.deallocate(True)
                v.deallocate(True)

                x = self._run_attn_out_and_mlp(x, attn, lw)
                if return_layer_outputs:
                    layer_trace_chunks[f"layer_{idx}"].append(ttnn.to_torch(x)[0, 0, :c_len, :].float())

            if owns_cos:
                cos_sl.deallocate(True)
            if owns_sin:
                sin_sl.deallocate(True)

            if return_all_logits or return_layer_outputs:
                x_final = ttnn.rms_norm(
                    x,
                    weight=self.final_norm_w,
                    epsilon=self.cfg.rms_norm_eps,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                x.deallocate(True)
                if return_layer_outputs:
                    layer_trace_chunks["final_norm"].append(ttnn.to_torch(x_final)[0, 0, :c_len, :].float())
                if return_all_logits:
                    all_logits_chunks.append(self._run_lm_head(x_final, c_len))
                    x_final.deallocate(True)
                elif c == num_chunks - 1:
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
            elif c == num_chunks - 1:
                last_logits, _ = self._run_final_norm_and_lm_head(x, c_len, c_pad)
            else:
                x.deallocate(True)

        if return_layer_outputs:
            for k_tr, chunks_tr in layer_trace_chunks.items():
                traces[k_tr] = torch.cat(chunks_tr, dim=0).unsqueeze(0)

        if return_all_logits:
            return torch.cat(all_logits_chunks, dim=0), traces
        assert last_logits is not None
        return last_logits, traces

    @torch.no_grad()
    def _prefill_layer_outer_host_ram(
        self,
        token_ids: Sequence[int],
        *,
        return_layer_outputs: bool = False,
        return_all_logits: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Layer-outer chunked prefill for `32K–40K` tokens via Host-RAM paged KV offloading.

        Architecture:
          - Allocates ONE shared single-layer scratch KV buffer on `e75` (`128–160 MiB`,
            reused across all 36 layers).
          - For each layer `idx = 0..L-1`:
              1. Runs all `C = 256` chunks through layer `idx` on `e75` with exact native
                 FlashAttention-2 (`chunked_scaled_dot_product_attention`) over `k_scratch/v_scratch`.
              2. Offloads the cold prefix `[0 : cold_len)` ONCE per layer to `HostColdPageStore`
                 in Host DDR5 RAM (`page_size = 512` tokens).
              3. Copies the hot tail `[cold_len : seq_len)` directly on-device into layer `idx`'s
                 persistent hot KV window (`self.k_caches[idx]`, `self.v_caches[idx]`, and tail).
          - Deallocates scratch KV buffer immediately after layer `L-1`.
          - Peak `e75` DRAM stays `~4.7 GiB` even at `40,960` tokens!
        """
        assert self.cold_kv_store is not None
        seq_len = len(token_ids)
        chunk_size = self._kv_block_size
        page_size = self.kv_strategy.page_size
        hot_cap = self.kv_strategy.hot_window_tokens
        num_chunks = math.ceil(seq_len / chunk_size)
        s_pad = num_chunks * chunk_size

        # Partition [0, seq_len) into cold prefix [0, cold_len) (multiple of page_size)
        # and hot suffix [cold_len, seq_len) with 0 < hot_len <= hot_cap.
        cold_len = ((seq_len - hot_cap + page_size - 1) // page_size) * page_size
        cold_len = max(0, min(cold_len, (seq_len // page_size) * page_size))
        if seq_len - cold_len == 0 and cold_len >= page_size:
            cold_len -= page_size
        hot_len = seq_len - cold_len
        cold_blocks = cold_len // chunk_size
        hot_full_blocks = hot_len // chunk_size
        hot_tail_len = hot_len % chunk_size

        # Host activation buffer [s_pad, hidden_size] in bf16 (~160 MiB at 32K)
        x_host = torch.zeros((s_pad, self.cfg.hidden_size), dtype=torch.bfloat16)
        idx_all = torch.tensor(list(token_ids), dtype=torch.long)
        x_host[:seq_len, :] = self.embed_tokens_host[idx_all]

        traces: Dict[str, torch.Tensor] = {}
        if return_layer_outputs:
            traces["embed"] = x_host[:seq_len, :].float().unsqueeze(0)

        self.cold_kv_store.reset()
        self._user_seq_lens[0] = seq_len
        self._hot_start_pos = cold_len
        self._hot_phys_blocks = list(range(hot_full_blocks))
        self._free_hot_blocks = list(range(hot_full_blocks, self._blocks_per_user))

        # Single-layer scratch KV buffers on e75 (reused across all layers)
        scratch_shape = (num_chunks, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim)
        zeros_scratch = torch.zeros(scratch_shape, dtype=torch.bfloat16)
        k_scratch = ttnn.from_torch(
            zeros_scratch,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        v_scratch = ttnn.from_torch(
            zeros_scratch,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        del zeros_scratch

        scratch_full_pt = self._get_page_table_tt(list(range(num_chunks)))
        blocks_per_page = page_size // chunk_size

        try:
            for idx, lw in enumerate(self.layers):
                for c in range(num_chunks):
                    pos = c * chunk_size
                    c_len = min(chunk_size, seq_len - pos)
                    c_pad = chunk_size
                    single_pt = self._get_page_table_tt([c])

                    x_chunk_pt = x_host[pos : pos + c_pad, :].unsqueeze(0).unsqueeze(0).contiguous()
                    x_tt = ttnn.from_torch(
                        x_chunk_pt,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    cos_sl = ttnn.slice(
                        self.cos_tt,
                        starts=(0, 0, pos, 0),
                        ends=(1, 1, pos + c_pad, self.cfg.head_dim),
                        steps=(1, 1, 1, 1),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    sin_sl = ttnn.slice(
                        self.sin_tt,
                        starts=(0, 0, pos, 0),
                        ends=(1, 1, pos + c_pad, self.cfg.head_dim),
                        steps=(1, 1, 1, 1),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    sdpa_cfg = self._sdpa_cfg_for_chunk(c_pad, pos)

                    q_r, k_r, v = self._run_qkv_qk_rope(x_tt, lw, cos_sl, sin_sl)
                    cos_sl.deallocate(True)
                    sin_sl.deallocate(True)

                    ttnn.experimental.paged_fill_cache(k_scratch, k_r, single_pt, batch_idx=0)
                    ttnn.experimental.paged_fill_cache(v_scratch, v, single_pt, batch_idx=0)

                    if c == 0:
                        attn = ttnn.transformer.scaled_dot_product_attention(
                            q_r,
                            k_r,
                            v,
                            is_causal=True,
                            scale=self.attn_scale,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            program_config=sdpa_cfg,
                            compute_kernel_config=self.attn_compute_cfg,
                        )
                    else:
                        attn = ttnn.transformer.chunked_scaled_dot_product_attention(
                            q_r,
                            k_scratch,
                            v_scratch,
                            scratch_full_pt,
                            chunk_start_idx=pos,
                            scale=self.attn_scale,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            program_config=sdpa_cfg,
                            compute_kernel_config=self.attn_compute_cfg,
                        )
                    q_r.deallocate(True)
                    k_r.deallocate(True)
                    v.deallocate(True)

                    x_out = self._run_attn_out_and_mlp(x_tt, attn, lw)
                    x_host[pos : pos + c_pad, :] = ttnn.to_torch(x_out)[0, 0, :c_pad, :].to(torch.bfloat16)
                    x_out.deallocate(True)

                if return_layer_outputs:
                    traces[f"layer_{idx}"] = x_host[:seq_len, :].float().unsqueeze(0)

                # 1. Offload cold prefix [0 : cold_blocks) ONCE per layer to Host DDR5 RAM
                for b0 in range(0, cold_blocks, blocks_per_page):
                    b1 = min(cold_blocks, b0 + blocks_per_page)
                    k_sl = ttnn.slice(
                        k_scratch,
                        starts=(b0, 0, 0, 0),
                        ends=(b1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                        steps=(1, 1, 1, 1),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    v_sl = ttnn.slice(
                        v_scratch,
                        starts=(b0, 0, 0, 0),
                        ends=(b1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                        steps=(1, 1, 1, 1),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    # [M, n_kv, chunk_size, hd] -> [n_kv, M * chunk_size, hd]
                    kp = ttnn.to_torch(k_sl).permute(1, 0, 2, 3).reshape(
                        self.cfg.num_kv_heads, (b1 - b0) * chunk_size, self.cfg.head_dim
                    )
                    vp = ttnn.to_torch(v_sl).permute(1, 0, 2, 3).reshape(
                        self.cfg.num_kv_heads, (b1 - b0) * chunk_size, self.cfg.head_dim
                    )
                    k_sl.deallocate(True)
                    v_sl.deallocate(True)
                    self.cold_kv_store.append_cold_page(idx, kp, vp)

                # 2. Copy hot full blocks [cold_blocks : cold_blocks + hot_full_blocks) directly on-device
                for hb in range(hot_full_blocks):
                    src_b = cold_blocks + hb
                    k_blk = ttnn.slice(
                        k_scratch,
                        starts=(src_b, 0, 0, 0),
                        ends=(src_b + 1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                        steps=(1, 1, 1, 1),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    v_blk = ttnn.slice(
                        v_scratch,
                        starts=(src_b, 0, 0, 0),
                        ends=(src_b + 1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                        steps=(1, 1, 1, 1),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    dst_pt = self._get_page_table_tt([hb])
                    ttnn.experimental.paged_fill_cache(self.k_caches[idx], k_blk, dst_pt, batch_idx=0)
                    ttnn.experimental.paged_fill_cache(self.v_caches[idx], v_blk, dst_pt, batch_idx=0)
                    k_blk.deallocate(True)
                    v_blk.deallocate(True)

                # 3. Copy hot partial tail (if any) into k_tail_caches/v_tail_caches on-device
                if hot_tail_len > 0:
                    tail_src_b = cold_blocks + hot_full_blocks
                    tail_pad = _round_up_tile(hot_tail_len)
                    k_tl = ttnn.slice(
                        k_scratch,
                        starts=(tail_src_b, 0, 0, 0),
                        ends=(tail_src_b + 1, self.cfg.num_kv_heads, tail_pad, self.cfg.head_dim),
                        steps=(1, 1, 1, 1),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    v_tl = ttnn.slice(
                        v_scratch,
                        starts=(tail_src_b, 0, 0, 0),
                        ends=(tail_src_b + 1, self.cfg.num_kv_heads, tail_pad, self.cfg.head_dim),
                        steps=(1, 1, 1, 1),
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    ttnn.fill_cache(self.k_tail_caches[idx], k_tl, 0)
                    ttnn.fill_cache(self.v_tail_caches[idx], v_tl, 0)
                    k_tl.deallocate(True)
                    v_tl.deallocate(True)
        finally:
            k_scratch.deallocate(True)
            v_scratch.deallocate(True)

        # Final RMSNorm + LM Head
        if return_all_logits or return_layer_outputs:
            fn_chunks: List[torch.Tensor] = []
            logits_chunks: List[torch.Tensor] = []
            for c in range(num_chunks):
                pos = c * chunk_size
                c_len = min(chunk_size, seq_len - pos)
                c_pad = _round_up_tile(c_len)
                xc = ttnn.from_torch(
                    x_host[pos : pos + c_pad, :].unsqueeze(0).unsqueeze(0).contiguous(),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                xf = ttnn.rms_norm(
                    xc,
                    weight=self.final_norm_w,
                    epsilon=self.cfg.rms_norm_eps,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                xc.deallocate(True)
                if return_layer_outputs:
                    fn_chunks.append(ttnn.to_torch(xf)[0, 0, :c_len, :].float())
                if return_all_logits:
                    logits_chunks.append(self._run_lm_head(xf, c_len))
                xf.deallocate(True)
            if return_layer_outputs:
                traces["final_norm"] = torch.cat(fn_chunks, dim=0).unsqueeze(0)
            if return_all_logits:
                return torch.cat(logits_chunks, dim=0), traces

        # Only run final RMSNorm + LM head on the single 32-row tile containing seq_len - 1
        last_idx = seq_len - 1
        tile_start = (last_idx // TILE_SIZE) * TILE_SIZE
        offset_in_tile = last_idx - tile_start
        x_last_pt = x_host[tile_start : tile_start + TILE_SIZE, :].unsqueeze(0).unsqueeze(0).contiguous()
        x_last_tt = ttnn.from_torch(
            x_last_pt,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x_final = ttnn.rms_norm(
            x_last_tt,
            weight=self.final_norm_w,
            epsilon=self.cfg.rms_norm_eps,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x_last_tt.deallocate(True)
        tile_logits = self._run_lm_head(x_final, offset_in_tile + 1)
        x_final.deallocate(True)
        return tile_logits[offset_in_tile : offset_in_tile + 1, :], traces

    # ------------------------------------------------------------------
    # Paged Blockwise Online-Softmax Decode Helpers (On-Device & Host-RAM)
    # ------------------------------------------------------------------

    def _evict_oldest_hot_page_to_host(self) -> None:
        """Evict the oldest `page_size` tokens from e75 hot blocks into Host DDR5 RAM."""
        assert self.cold_kv_store is not None
        chunk_size = self._kv_block_size
        blocks_per_page = self.kv_strategy.page_size // chunk_size
        if len(self._hot_phys_blocks) < blocks_per_page:
            return
        evict_blocks = self._hot_phys_blocks[:blocks_per_page]
        self._hot_phys_blocks = self._hot_phys_blocks[blocks_per_page:]

        for idx in range(self.cfg.num_layers):
            k_parts: List[torch.Tensor] = []
            v_parts: List[torch.Tensor] = []
            for b in evict_blocks:
                k_sl = ttnn.slice(
                    self.k_caches[idx],
                    starts=(b, 0, 0, 0),
                    ends=(b + 1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                    steps=(1, 1, 1, 1),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                v_sl = ttnn.slice(
                    self.v_caches[idx],
                    starts=(b, 0, 0, 0),
                    ends=(b + 1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                    steps=(1, 1, 1, 1),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                k_parts.append(ttnn.to_torch(k_sl)[0])
                v_parts.append(ttnn.to_torch(v_sl)[0])
                k_sl.deallocate(True)
                v_sl.deallocate(True)
            self.cold_kv_store.append_cold_page(idx, torch.cat(k_parts, dim=1), torch.cat(v_parts, dim=1))

        self._free_hot_blocks.extend(evict_blocks)
        self._hot_start_pos += self.kv_strategy.page_size

    def _compute_kv_batch_stats_on_device(
        self,
        q_r: ttnn.Tensor,
        k_single: ttnn.Tensor,
        v_single: ttnn.Tensor,
        mask_tt: Optional[ttnn.Tensor] = None,
    ) -> Tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Compute exact `(m, l, num)` on `e75` for `k_single, v_single` of shape `[1, n_kv, S_b, hd]`.

        With `S_b <= 2,048` (`<= 64` tiles), avoids slow `dim=0` transpose-reduce on Grayskull
        while keeping per-row L1 circular buffers well under 1 MiB.
        Returns `(m_out, l_out, num_out)` of shapes `[1, n_q, 32, 1]`, `[1, n_q, 32, 1]`, `[1, n_q, 32, hd]`.
        """
        k_rep = ttnn.repeat_interleave(k_single, self.cfg.num_kv_groups, dim=1)
        scores = ttnn.matmul(
            q_r,
            k_rep,
            transpose_b=True,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.attn_compute_cfg,
        )
        k_rep.deallocate(True)

        s = ttnn.mul(scores, self.attn_scale, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        scores.deallocate(True)
        if mask_tt is not None:
            s_masked = ttnn.add(s, mask_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            s.deallocate(True)
            s = s_masked

        m_blk = ttnn.max(s, dim=-1, keepdim=True)
        s_shift = ttnn.sub(s, m_blk, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        s.deallocate(True)
        p = ttnn.exp(s_shift, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        s_shift.deallocate(True)
        l_blk = ttnn.sum(p, dim=-1, keepdim=True)

        v_rep = ttnn.repeat_interleave(v_single, self.cfg.num_kv_groups, dim=1)
        num_blk = ttnn.matmul(
            p,
            v_rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.attn_compute_cfg,
        )
        p.deallocate(True)
        v_rep.deallocate(True)
        return m_blk, l_blk, num_blk

    def _merge_stats_on_device(
        self,
        m1: ttnn.Tensor,
        l1: ttnn.Tensor,
        num1: ttnn.Tensor,
        m2: ttnn.Tensor,
        l2: ttnn.Tensor,
        num2: ttnn.Tensor,
    ) -> Tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
        """Exact online-softmax merge of two on-device `(m, l, num)` states; deallocates inputs."""
        m_new = ttnn.maximum(m1, m2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        dm1 = ttnn.sub(m1, m_new, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        dm2 = ttnn.sub(m2, m_new, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        m1.deallocate(True)
        m2.deallocate(True)

        s1 = ttnn.exp(dm1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        s2 = ttnn.exp(dm2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        dm1.deallocate(True)
        dm2.deallocate(True)

        l1s = ttnn.mul(l1, s1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        l2s = ttnn.mul(l2, s2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        l1.deallocate(True)
        l2.deallocate(True)
        l_new = ttnn.add(l1s, l2s, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        l1s.deallocate(True)
        l2s.deallocate(True)

        n1s = ttnn.mul(num1, s1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        n2s = ttnn.mul(num2, s2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        num1.deallocate(True)
        num2.deallocate(True)
        s1.deallocate(True)
        s2.deallocate(True)
        num_new = ttnn.add(n1s, n2s, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        n1s.deallocate(True)
        n2s.deallocate(True)
        return m_new, l_new, num_new

    @staticmethod
    def _contiguous_block_ranges(block_ids: Sequence[int]) -> List[Tuple[int, int]]:
        """Collapse ordered block IDs into maximal contiguous half-open ranges `[start, end)`."""
        if not block_ids:
            return []
        ranges: List[Tuple[int, int]] = []
        s = block_ids[0]
        prev = s
        for b in block_ids[1:]:
            if b == prev + 1:
                prev = b
            else:
                ranges.append((s, prev + 1))
                s = prev = b
        ranges.append((s, prev + 1))
        return ranges

    def _paged_decode_attention_single_user(
        self,
        idx: int,
        q_r: ttnn.Tensor,
        user_id: int,
        full_block_ids: Sequence[int],
        tail_len: int,
        left_pad: int = 0,
    ) -> ttnn.Tensor:
        """Exact blockwise online-softmax decode attention for one user (`q_r: [1, n_q, 32, hd]`).

        Combines:
          1. On-device full blocks in macro-batches of `DECODE_BLOCK_BATCH = 8` (`2,048` tokens).
          2. On-device active tail block (`0..tail_len-1`).
          3. Cold Host-RAM pages (when `host_ram` mode has `cold_len > 0`), via either
             `host_avx512` (exact FP32 LSE merge on host) or `pcie_stream` (streamed onto e75).
        """
        chunk_size = self._kv_block_size
        m_acc: Optional[ttnn.Tensor] = None
        l_acc: Optional[ttnn.Tensor] = None
        num_acc: Optional[ttnn.Tensor] = None

        # 1. Process on-device full blocks in contiguous macro-batches (<= 8 blocks = 2048 tokens)
        # Note: if left_pad > 0 (mixed-length batched decode), skip/mask left-padded blocks cleanly.
        logical_pos = 0
        for r_start, r_end in self._contiguous_block_ranges(full_block_ids):
            b0 = r_start
            while b0 < r_end:
                # If left_pad straddles a block, process that single block with an exact mask
                if left_pad > logical_pos and left_pad < logical_pos + chunk_size:
                    b1 = b0 + 1
                    blk_lp = left_pad - logical_pos
                    mask_blk = self._get_decode_mask(chunk_size, [chunk_size], left_pads=[blk_lp])
                elif left_pad >= logical_pos + chunk_size:
                    # Entire block is left-padded; skip it!
                    b0 += 1
                    logical_pos += chunk_size
                    continue
                else:
                    b1 = min(r_end, b0 + DECODE_BLOCK_BATCH)
                    mask_blk = None

                if b1 - b0 == 1:
                    k_b, owns_kb = _safe_slice(
                        self.k_caches[idx],
                        (b0, 0, 0, 0),
                        (b1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                    )
                    v_b, owns_vb = _safe_slice(
                        self.v_caches[idx],
                        (b0, 0, 0, 0),
                        (b1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                    )
                else:
                    ks = [
                        ttnn.slice(
                            self.k_caches[idx],
                            starts=(bi, 0, 0, 0),
                            ends=(bi + 1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                            steps=(1, 1, 1, 1),
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        for bi in range(b0, b1)
                    ]
                    k_b = ttnn.concat(ks, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    for t_s in ks:
                        t_s.deallocate(True)
                    vs = [
                        ttnn.slice(
                            self.v_caches[idx],
                            starts=(bi, 0, 0, 0),
                            ends=(bi + 1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                            steps=(1, 1, 1, 1),
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        for bi in range(b0, b1)
                    ]
                    v_b = ttnn.concat(vs, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    for t_s in vs:
                        t_s.deallocate(True)
                    owns_kb = owns_vb = True
                m_b, l_b, num_b = self._compute_kv_batch_stats_on_device(q_r, k_b, v_b, mask_tt=mask_blk)
                if owns_kb:
                    k_b.deallocate(True)
                if owns_vb:
                    v_b.deallocate(True)

                if m_acc is None:
                    m_acc, l_acc, num_acc = m_b, l_b, num_b
                else:
                    assert l_acc is not None and num_acc is not None
                    m_acc, l_acc, num_acc = self._merge_stats_on_device(m_acc, l_acc, num_acc, m_b, l_b, num_b)

                logical_pos += (b1 - b0) * chunk_size
                b0 = b1

        # 2. Process active tail block [0..tail_len-1]
        if tail_len > 0:
            tail_pad = _round_up_tile(tail_len)
            tail_lp = max(0, left_pad - logical_pos)
            tail_mask = self._get_decode_mask(
                tail_pad, [tail_len], left_pads=[tail_lp] if tail_lp > 0 else None
            )
            k_tl, owns_ktl = _safe_slice(
                self.k_tail_caches[idx],
                (user_id, 0, 0, 0),
                (user_id + 1, self.cfg.num_kv_heads, tail_pad, self.cfg.head_dim),
            )
            v_tl, owns_vtl = _safe_slice(
                self.v_tail_caches[idx],
                (user_id, 0, 0, 0),
                (user_id + 1, self.cfg.num_kv_heads, tail_pad, self.cfg.head_dim),
            )
            m_t, l_t, num_t = self._compute_kv_batch_stats_on_device(q_r, k_tl, v_tl, mask_tt=tail_mask)
            if owns_ktl:
                k_tl.deallocate(True)
            if owns_vtl:
                v_tl.deallocate(True)

            if m_acc is None:
                m_acc, l_acc, num_acc = m_t, l_t, num_t
            else:
                assert l_acc is not None and num_acc is not None
                m_acc, l_acc, num_acc = self._merge_stats_on_device(m_acc, l_acc, num_acc, m_t, l_t, num_t)

        assert m_acc is not None and l_acc is not None and num_acc is not None

        # 3. Combine with Cold Host-RAM pages if active
        has_cold = (
            self.cold_kv_store is not None
            and user_id == 0
            and self.cold_kv_store.num_cold_tokens(idx) > 0
        )
        if not has_cold:
            inv_l = ttnn.reciprocal(l_acc, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            attn = ttnn.mul(num_acc, inv_l, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            inv_l.deallocate(True)
            m_acc.deallocate(True)
            l_acc.deallocate(True)
            num_acc.deallocate(True)
            return attn

        assert self.cold_kv_store is not None
        if self.kv_strategy.cold_attn_backend == "host_avx512":
            # Pull ONLY row 0 of Q and hot stats (~16 KiB total PCIe vs 112 MiB/layer streaming!)
            q_row0 = ttnn.to_torch(q_r)[0, :, 0:1, :].contiguous()  # [n_q, 1, hd]
            m_hot = ttnn.to_torch(m_acc)[0, :, 0:1, 0:1].float()
            l_hot = ttnn.to_torch(l_acc)[0, :, 0:1, 0:1].float()
            num_hot = ttnn.to_torch(num_acc)[0, :, 0:1, :].float()
            m_acc.deallocate(True)
            l_acc.deallocate(True)
            num_acc.deallocate(True)

            safe_l_hot = torch.where(l_hot > 0.0, l_hot, torch.ones_like(l_hot))
            o_hot = num_hot / safe_l_hot

            o_cold, m_cold, l_cold = self.cold_kv_store.attend_host_avx512(
                idx, q_row0, scale=self.attn_scale
            )
            o_merged, _, _ = merge_online_softmax(o_cold, m_cold, l_cold, o_hot, m_hot, l_hot)

            out_buf = torch.zeros(
                (1, self.cfg.num_attention_heads, TILE_SIZE, self.cfg.head_dim), dtype=torch.bfloat16
            )
            out_buf[0, :, 0:1, :] = o_merged.to(torch.bfloat16)
            return ttnn.from_torch(
                out_buf,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        # Path 1: `pcie_stream` — stream cold pages from Host RAM onto e75 and merge on-device
        page_buf_k: List[torch.Tensor] = []
        page_buf_v: List[torch.Tensor] = []
        stream_batch = max(1, (DECODE_BLOCK_BATCH * chunk_size) // self.kv_strategy.page_size)

        def _flush_stream_batch() -> None:
            nonlocal m_acc, l_acc, num_acc
            if not page_buf_k:
                return
            kb_pt = torch.cat(page_buf_k, dim=1).unsqueeze(0).contiguous()  # [1, n_kv, M_p*P, hd]
            vb_pt = torch.cat(page_buf_v, dim=1).unsqueeze(0).contiguous()
            page_buf_k.clear()
            page_buf_v.clear()
            kb_tt = ttnn.from_torch(
                kb_pt,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            vb_tt = ttnn.from_torch(
                vb_pt,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            mc, lc, numc = self._compute_kv_batch_stats_on_device(q_r, kb_tt, vb_tt, mask_tt=None)
            kb_tt.deallocate(True)
            vb_tt.deallocate(True)
            assert m_acc is not None and l_acc is not None and num_acc is not None
            m_acc, l_acc, num_acc = self._merge_stats_on_device(m_acc, l_acc, num_acc, mc, lc, numc)

        for kp, vp in self.cold_kv_store.iter_cold_pages(idx):
            page_buf_k.append(kp)
            page_buf_v.append(vp)
            if len(page_buf_k) >= stream_batch:
                _flush_stream_batch()
        _flush_stream_batch()

        inv_l = ttnn.reciprocal(l_acc, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        attn = ttnn.mul(num_acc, inv_l, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        inv_l.deallocate(True)
        m_acc.deallocate(True)
        l_acc.deallocate(True)
        num_acc.deallocate(True)
        return attn

    @torch.no_grad()
    def _decode_step_paged(
        self,
        token_ids: Sequence[int],
        cur_pos: int,
        *,
        valid_lens: Optional[Sequence[int]] = None,
        left_pads: Optional[Sequence[int]] = None,
        return_layer_outputs: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Paged & Host-RAM tiered decode step supporting B=1 (4K..40K) and B=2..16 (1K..4K)."""
        batch_size = len(token_ids)
        chunk_size = self._kv_block_size

        # In host_ram mode, evict oldest hot page if hot window is full before writing cur_pos
        if self.kv_strategy.active_mode == "host_ram":
            hot_rel = cur_pos - self._hot_start_pos
            while hot_rel >= self.kv_strategy.hot_window_tokens:
                self._evict_oldest_hot_page_to_host()
                hot_rel = cur_pos - self._hot_start_pos
            tail_pos = hot_rel % chunk_size
            tail_len = tail_pos + 1
            flush_tail_now = tail_pos == (chunk_size - 1)
            new_hot_blk: Optional[int] = None
            if flush_tail_now:
                if not self._free_hot_blocks:
                    self._evict_oldest_hot_page_to_host()
                new_hot_blk = self._free_hot_blocks.pop(0)
        else:
            num_full = cur_pos // chunk_size
            tail_pos = cur_pos % chunk_size
            tail_len = tail_pos + 1
            flush_tail_now = tail_pos == (chunk_size - 1)
            new_hot_blk = None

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

        for idx, lw in enumerate(self.layers):
            q_r, k_r, v = self._run_qkv_qk_rope(x, lw, self.cos_tt, self.sin_tt, decode_pos=cur_pos)

            # Update active tail buffer in-place at tail_pos
            ttnn.update_cache(self.k_tail_caches[idx], k_r, tail_pos)
            k_r.deallocate(True)
            ttnn.update_cache(self.v_tail_caches[idx], v, tail_pos)
            v.deallocate(True)

            if batch_size == 1:
                if self.kv_strategy.active_mode == "host_ram":
                    full_blks = list(self._hot_phys_blocks)
                else:
                    full_blks = list(range(num_full))
                lp0 = int(left_pads[0]) if left_pads is not None else 0
                attn = self._paged_decode_attention_single_user(
                    idx, q_r, user_id=0, full_block_ids=full_blks, tail_len=tail_len, left_pad=lp0
                )
                q_r.deallocate(True)
            else:
                # Multi-user paged decode (B=2..16, e.g., B=4 ctx=4K, B=8 ctx=2K, B=16 ctx=1K)
                q_host = ttnn.to_torch(q_r)  # [1, n_q, 32, hd]
                q_r.deallocate(True)
                attn_host = torch.zeros_like(q_host)
                for u in range(batch_size):
                    q_u_pt = torch.zeros_like(q_host)
                    q_u_pt[0, :, 0:1, :] = q_host[0, :, u : u + 1, :]
                    q_u_tt = ttnn.from_torch(
                        q_u_pt,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=self.device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    u_base = u * self._blocks_per_user
                    u_full_blks = [u_base + b for b in range(num_full)]
                    lp_u = int(left_pads[u]) if left_pads is not None else 0
                    attn_u = self._paged_decode_attention_single_user(
                        idx, q_u_tt, user_id=u, full_block_ids=u_full_blks, tail_len=tail_len, left_pad=lp_u
                    )
                    q_u_tt.deallocate(True)
                    attn_host[0, :, u : u + 1, :] = ttnn.to_torch(attn_u)[0, :, 0:1, :]
                    attn_u.deallocate(True)
                attn = ttnn.from_torch(
                    attn_host,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )

            # Flush completed 256-token tail block into paged block pool on-device
            if flush_tail_now:
                for u in range(batch_size):
                    dst_blk = (
                        new_hot_blk
                        if self.kv_strategy.active_mode == "host_ram"
                        else (u * self._blocks_per_user + num_full)
                    )
                    assert dst_blk is not None
                    dst_pt = self._get_page_table_tt([dst_blk])
                    k_tl_full, owns_kf = _safe_slice(
                        self.k_tail_caches[idx],
                        (u, 0, 0, 0),
                        (u + 1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                    )
                    v_tl_full, owns_vf = _safe_slice(
                        self.v_tail_caches[idx],
                        (u, 0, 0, 0),
                        (u + 1, self.cfg.num_kv_heads, chunk_size, self.cfg.head_dim),
                    )
                    ttnn.experimental.paged_fill_cache(self.k_caches[idx], k_tl_full, dst_pt, batch_idx=0)
                    ttnn.experimental.paged_fill_cache(self.v_caches[idx], v_tl_full, dst_pt, batch_idx=0)
                    if owns_kf:
                        k_tl_full.deallocate(True)
                    if owns_vf:
                        v_tl_full.deallocate(True)

            x = self._run_attn_out_and_mlp(x, attn, lw)
            if return_layer_outputs:
                traces[f"layer_{idx}"] = ttnn.to_torch(x)[0, 0, :batch_size, :].float().unsqueeze(1)

        if flush_tail_now and self.kv_strategy.active_mode == "host_ram" and new_hot_blk is not None:
            self._hot_phys_blocks.append(new_hot_blk)
        for u in range(batch_size):
            self._user_seq_lens[u] = cur_pos + 1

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
        """Decode one token step for a batch of `B` users (`1 <= B <= max_batch_size`) at cache slot `cur_pos`.

        Returns:
          - logits: shape `(B, vocab_size)` in float32
          - traces: optional dict of layer hidden states `(B, 1, hidden_size)` when `return_layer_outputs=True`
        """
        batch_size = len(token_ids)
        if batch_size < 1 or batch_size > self.max_batch_size:
            raise ValueError(
                f"batch_size={batch_size} invalid for engine max_batch_size={self.max_batch_size}"
            )
        if cur_pos >= self.max_seq_len:
            raise ValueError(f"cur_pos={cur_pos} reached max_seq_len={self.max_seq_len}")

        if self._use_paged_kv:
            return self._decode_step_paged(
                token_ids,
                cur_pos,
                valid_lens=valid_lens,
                left_pads=left_pads,
                return_layer_outputs=return_layer_outputs,
            )

        kv_len = cur_pos + 1
        kv_pad = _round_up_tile(kv_len)
        eff_valid_lens = [kv_len] * batch_size if valid_lens is None else list(valid_lens)

        # Host embedding lookup into [1, 1, 32, hidden_size]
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
            qkv = ttnn.matmul(
                x_norm,
                lw.w_qkv,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                dtype=ttnn.bfloat16,
                core_grid=self.core_grid,
                compute_kernel_config=self.attn_compute_cfg,
            )
            x_norm.deallocate(True)

            # [1, 1, 32, (n_q+2*n_kv)*hd] -> Q:[1, n_q, 32, hd], K/V:[1, n_kv, 32, hd]
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv,
                num_heads=self.cfg.num_attention_heads,
                num_kv_heads=self.cfg.num_kv_heads,
                transpose_k_heads=False,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            qkv.deallocate(True)

            # Qwen3 QK-Norm BEFORE RoPE
            q_n = ttnn.rms_norm(
                q, weight=lw.q_norm, epsilon=self.cfg.rms_norm_eps, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            q.deallocate(True)
            k_n = ttnn.rms_norm(
                k, weight=lw.k_norm, epsilon=self.cfg.rms_norm_eps, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            k.deallocate(True)

            # Decode RoPE at token_idx = cur_pos
            q_r = ttnn.experimental.rotary_embedding(
                q_n, self.cos_tt, self.sin_tt, cur_pos, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            q_n.deallocate(True)
            k_r = ttnn.experimental.rotary_embedding(
                k_n, self.cos_tt, self.sin_tt, cur_pos, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            k_n.deallocate(True)

            # Update KV caches in-place at cur_pos
            ttnn.update_cache(self.k_caches[idx], k_r, cur_pos)
            k_r.deallocate(True)
            ttnn.update_cache(self.v_caches[idx], v, cur_pos)
            v.deallocate(True)

            k_slice, owns_ks = _safe_slice(
                self.k_caches[idx],
                (0, 0, 0, 0),
                (self.max_batch_size, self.cfg.num_kv_heads, kv_pad, self.cfg.head_dim),
            )
            v_slice, owns_vs = _safe_slice(
                self.v_caches[idx],
                (0, 0, 0, 0),
                (self.max_batch_size, self.cfg.num_kv_heads, kv_pad, self.cfg.head_dim),
            )

            if use_b1_path:
                # Single-user path: repeat KV heads to match Q heads and use standard batched matmul
                k_rep = ttnn.repeat_interleave(k_slice, self.cfg.num_kv_groups, dim=1)
                if owns_ks:
                    k_slice.deallocate(True)
                scores = ttnn.matmul(
                    q_r,
                    k_rep,
                    transpose_b=True,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.attn_compute_cfg,
                )
                q_r.deallocate(True)
                k_rep.deallocate(True)

                probs = ttnn.scale_mask_softmax_in_place(
                    scores, scale=self.attn_scale, mask=decode_mask
                )

                v_rep = ttnn.repeat_interleave(v_slice, self.cfg.num_kv_groups, dim=1)
                if owns_vs:
                    v_slice.deallocate(True)
                attn = ttnn.matmul(
                    probs,
                    v_rep,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                    compute_kernel_config=self.attn_compute_cfg,
                )
                probs.deallocate(True)
                v_rep.deallocate(True)
            else:
                # Batched B=1..32 GQA decode via native Grayskull group_attn_matmul
                k_t = ttnn.transpose(k_slice, -2, -1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                if owns_ks:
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

                probs = ttnn.scale_mask_softmax_in_place(
                    scores, scale=self.attn_scale, mask=decode_mask
                )

                attn = ttnn.experimental.group_attn_matmul(
                    probs,
                    v_slice,
                    compute_with_storage_grid_size=self.grid_coord,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    dtype=ttnn.bfloat16,
                )
                probs.deallocate(True)
                if owns_vs:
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

    # ------------------------------------------------------------------
    # High-Level Sampling & Generation APIs
    # ------------------------------------------------------------------

    @staticmethod
    def _sample_next_token(
        logits_row: torch.Tensor,
        *,
        temperature: float = 0.0,
        top_k: int = 20,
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
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.95,
        seed: Optional[int] = 42,
        stop_token_ids: Optional[set[int]] = None,
    ) -> GenerationResult:
        """Single-prompt generation (prefill + decode loop)."""
        if len(prompt_ids) == 0:
            raise ValueError("prompt_ids must be non-empty")
        if len(prompt_ids) >= self.max_seq_len:
            raise ValueError(
                f"Prompt length {len(prompt_ids)} must be strictly less than engine max_seq_len={self.max_seq_len} "
                f"(no room left to decode; reduce prompt or increase max_seq_len)"
            )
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
        # Strip trailing stop token from visible text while keeping exact eval_count
        visible_ids = [t for t in generated if t not in stop_ids]
        text = self.tokenizer.decode(visible_ids, skip_special_tokens=False)

        return GenerationResult(
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(generated),
            generated_ids=generated,
            text=text,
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
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.95,
        seed: Optional[int] = 42,
        stop_token_ids: Optional[set[int]] = None,
    ) -> Tuple[List[GenerationResult], Dict[str, float]]:
        """Batched generation for 1..32 prompts using `group_attn_matmul` decode."""
        bsz = len(prompts_ids)
        if bsz < 1 or bsz > self.max_batch_size:
            raise ValueError(f"Batch size {bsz} exceeds engine max_batch_size={self.max_batch_size}")
        stop_ids = self.tokenizer.stop_token_ids if stop_token_ids is None else stop_token_ids
        gen_rng = torch.Generator()
        if seed is not None:
            gen_rng.manual_seed(int(seed))

        # Left-align lengths by padding shorter prompts with pad_token_id at end? No:
        # For exact RoPE positions, each prompt is prefilled at its true positions 0..L_i-1.
        # If lengths differ, we support exact same-length batching directly, and for mixed lengths
        # we prefill each user up to its length and advance common cur_pos = max_len, masking
        # positions [L_i .. max_len-1] via decode mask? Even cleaner: pad shorter prompts on the
        # LEFT with pad_token_id if lengths differ, or keep uniform length when equal.
        # Note: left-padding shifts RoPE positions slightly on padded prompts; to guarantee exact
        # position 0..L_i-1 for equal-length prompts (e.g., benchmarks) we never pad if all equal.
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
            results.append(
                GenerationResult(
                    prompt_tokens=lengths[u],
                    completion_tokens=len(generated[u]),
                    generated_ids=generated[u],
                    text=self.tokenizer.decode(vis_ids, skip_special_tokens=False),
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

    parser = argparse.ArgumentParser(description="Run Qwen3 natively on Tenstorrent Grayskull e75.")
    parser.add_argument("--model", default="qwen3:0.6b")
    parser.add_argument("--profile", default="bfp8", choices=["bfp8", "bfp8_hifi4", "bfp4_mlp"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--kv-offload", default="auto", choices=["auto", "on_device", "host_ram"])
    parser.add_argument("--cold-backend", default="host_avx512", choices=["host_avx512", "pcie_stream"])
    parser.add_argument("--hot-window", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--page-size", type=int, default=512)
    parser.add_argument("--prompt", default="What is 2 + 2? Answer in one word.")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    with Qwen3E75Engine(
        args.model,
        device_id=1,
        weight_profile=args.profile,
        max_batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        kv_offload=args.kv_offload,
        cold_attn_backend=args.cold_backend,
        prefill_chunk_size=args.chunk_size,
        hot_window_tokens=args.hot_window,
        cold_page_size=args.page_size,
        cache_dir=args.cache_dir,
    ) as engine:
        print("DRAM report:", json.dumps(engine.dram_report(), indent=2))
        msgs = [{"role": "user", "content": args.prompt}]
        formatted = engine.tokenizer.format_chat(msgs, enable_thinking=not args.no_think)
        ids = engine.tokenizer.encode(formatted)
        # Warmup (compiles & caches Grayskull programs), then timed run
        _ = engine.generate(ids, max_new_tokens=4, temperature=0.0)
        res = engine.generate(ids, max_new_tokens=args.max_tokens, temperature=0.0)
        print(f"Prompt tokens: {res.prompt_tokens}, Completion tokens: {res.completion_tokens}")
        print(f"Prefill: {res.prefill_ms:.1f} ms ({res.prefill_tok_s:.1f} tok/s)")
        print(f"Decode:  {res.decode_ms:.1f} ms ({res.decode_tok_s:.2f} tok/s)")
        print(f"Generated IDs: {res.generated_ids}")
        print(f"Generated text: {res.text!r}")
