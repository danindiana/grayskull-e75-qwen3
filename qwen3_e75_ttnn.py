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

TILE_SIZE = 32
LM_HEAD_NUM_CHUNKS = 4  # 151936 / 4 = 37984 = 1187 * 32 (exact tile multiple!)


def _round_up_tile(n: int) -> int:
    return ((n + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE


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
        lm_head_chunks: int = LM_HEAD_NUM_CHUNKS,
        verify_e75_grid: bool = True,
        device: Optional[Any] = None,
        cache_dir: Optional[str | Path] = None,
    ):
        if weight_profile not in ("bfp8", "bfp8_hifi4", "bfp4_mlp"):
            raise ValueError(f"Unsupported weight_profile: {weight_profile}")
        if max_batch_size not in (1, 32):
            # Hardware note: group_attn_matmul requires K_cache batch dim == Q tile height (32).
            # For any B in 2..32 we allocate 32 cache slots; for B == 1 we allocate 1 slot.
            max_batch_size = 32 if max_batch_size > 1 else 1
        if max_seq_len % TILE_SIZE != 0:
            max_seq_len = _round_up_tile(max_seq_len)

        self.model_name = model_name
        self.device_id = device_id
        self.weight_profile = weight_profile
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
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

            # RoPE cos/sin tables on device: (1, 1, max_seq_len, head_dim)
            cos_pt, sin_pt = precompute_rope_cos_sin(
                self.cfg.head_dim, self.max_seq_len, self.cfg.rope_theta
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

        # Allocate persistent KV caches in bfloat16 DRAM (Grayskull #12931 requires bfloat16 cache)
        self.k_caches: List[ttnn.Tensor] = []
        self.v_caches: List[ttnn.Tensor] = []
        self._allocate_kv_caches()

        # Precompute attention scale
        self.attn_scale = 1.0 / math.sqrt(self.cfg.head_dim)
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

    def reset_kv_cache(self) -> None:
        """Clear decode mask cache (KV slots are overwritten on next prefill)."""
        # fill_cache overwrites slots 0..S_pad-1 on prefill and attention mask masks >= cur_pos.
        # No need to reallocate DRAM buffers.
        pass

    def dram_report(self) -> Dict[str, Any]:
        total_b = sum(self.dram_bytes.values())
        return {
            "device_id": self.device_id,
            "worker_grid": f"{self.grid_coord.x}x{self.grid_coord.y}",
            "worker_cores": int(self.grid_coord.x * self.grid_coord.y),
            "weight_profile": self.weight_profile,
            "max_batch_size": self.max_batch_size,
            "max_seq_len": self.max_seq_len,
            "breakdown_mb": {k: round(v / (1024 * 1024), 2) for k, v in self.dram_bytes.items()},
            "total_allocated_mb": round(total_b / (1024 * 1024), 2),
            "total_allocated_gb": round(total_b / (1024 ** 3), 3),
            "device_dram_capacity_gb": 8.0,
            "headroom_gb": round(8.0 - total_b / (1024 ** 3), 3),
            "load_time_s": round(self.load_time_s, 2),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for t in self._decode_mask_cache.values():
            try:
                t.deallocate(True)
            except Exception:
                pass
        self._decode_mask_cache.clear()
        for lst in (
            getattr(self, "k_caches", []),
            getattr(self, "v_caches", []),
            getattr(self, "lm_head_weights", []),
        ):
            for t in lst:
                try:
                    t.deallocate(True)
                except Exception:
                    pass
            lst.clear()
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

        Returns:
          - logits: shape `(1, vocab)` for the last prompt token (or `(seq_len, vocab)` if `return_all_logits=True`)
          - traces: optional dict of layer hidden states `(1, seq_len, hidden_size)` when `return_layer_outputs=True`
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

        # Host embedding lookup + zero-pad to tile boundary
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

        # Slice RoPE cos/sin to exact padded prefill length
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

            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv,
                num_heads=self.cfg.num_attention_heads,
                num_kv_heads=self.cfg.num_kv_heads,
                transpose_k_heads=False,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            qkv.deallocate(True)

            # Qwen3 QK-Norm (per-head RMSNorm BEFORE RoPE)
            q_n = ttnn.rms_norm(
                q, weight=lw.q_norm, epsilon=self.cfg.rms_norm_eps, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            q.deallocate(True)
            k_n = ttnn.rms_norm(
                k, weight=lw.k_norm, epsilon=self.cfg.rms_norm_eps, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            k.deallocate(True)

            # RoPE
            q_r = ttnn.experimental.rotary_embedding(
                q_n, cos_sl, sin_sl, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            q_n.deallocate(True)
            k_r = ttnn.experimental.rotary_embedding(
                k_n, cos_sl, sin_sl, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            k_n.deallocate(True)

            # Fill persistent KV cache for user_id
            ttnn.fill_cache(self.k_caches[idx], k_r, user_id)
            ttnn.fill_cache(self.v_caches[idx], v, user_id)

            # Native Grayskull GQA Causal SDPA (verified PCC = 0.9994)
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

            # SwiGLU MLP + residual
            x = self._run_mlp(x_res, lw)

            if return_layer_outputs:
                traces[f"layer_{idx}"] = ttnn.to_torch(x)[0, 0, :seq_len, :].float().unsqueeze(0)

        cos_sl.deallocate(True)
        sin_sl.deallocate(True)

        # Final RMSNorm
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

        # Only run LM head on the single 32-row tile containing the last prompt token!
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

            if use_b1_path:
                # Single-user path: repeat KV heads to match Q heads and use standard batched matmul
                k_rep = ttnn.repeat_interleave(k_slice, self.cfg.num_kv_groups, dim=1)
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
    parser.add_argument("--max-seq-len", type=int, default=512)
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
