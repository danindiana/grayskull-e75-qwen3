"""Self-contained local GGUF v3 loader, vectorized dequantizer, Qwen3 BPE tokenizer,
and PyTorch FP32 reference implementation.

Zero internet downloads and zero external tokenizer/GGUF library dependencies:
resolves Ollama local manifests directly from `/usr/share/ollama/.ollama/models/`.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import re
import struct
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

OLLAMA_MODELS_ROOT = Path("/usr/share/ollama/.ollama/models")

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

GGML_TYPE_NAMES: Dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_Q5_K: "Q5_K",
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_BF16: "BF16",
}

# (block_size_elements, block_size_bytes)
GGML_TYPE_LAYOUT: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_BF16: (1, 2),
}


def resolve_ollama_model_blob(
    model_name: str,
    models_root: Path = OLLAMA_MODELS_ROOT,
) -> Path:
    """Resolve an Ollama model tag like 'qwen3:4b-q4_K_M' to its local GGUF blob path."""
    if os.path.isfile(model_name):
        return Path(model_name)

    if ":" in model_name:
        repo, tag = model_name.split(":", 1)
    else:
        repo, tag = model_name, "latest"

    manifest_path = (
        models_root / "manifests" / "registry.ollama.ai" / "library" / repo / tag
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Ollama manifest not found for '{model_name}' at {manifest_path}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for layer in manifest.get("layers", []):
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            digest = layer["digest"].replace(":", "-")
            blob_path = models_root / "blobs" / digest
            if not blob_path.is_file():
                raise FileNotFoundError(f"GGUF blob missing at {blob_path}")
            return blob_path

    raise ValueError(f"No model layer found in Ollama manifest {manifest_path}")


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    gguf_dims: Tuple[int, ...]  # (ne0, ne1, ...) as stored in GGUF
    torch_shape: Tuple[int, ...]  # reversed C-order (..., ne1, ne0)
    ggml_type: int
    offset: int  # byte offset relative to data_offset

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.gguf_dims:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        bs, bbytes = GGML_TYPE_LAYOUT[self.ggml_type]
        if self.n_elements % bs != 0:
            raise ValueError(
                f"Tensor {self.name} n_elements={self.n_elements} not divisible by block size {bs}"
            )
        return (self.n_elements // bs) * bbytes

    @property
    def type_name(self) -> str:
        return GGML_TYPE_NAMES.get(self.ggml_type, f"TYPE_{self.ggml_type}")


@dataclass(frozen=True)
class Qwen3Config:
    model_name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    rope_theta: float
    rms_norm_eps: float
    eos_token_id: int
    pad_token_id: int
    bos_token_id: int
    tie_word_embeddings: bool

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_kv_heads


# ---------------------------------------------------------------------------
# Vectorized GGML Dequantizers
# ---------------------------------------------------------------------------

def _dequantize_f32(raw: np.ndarray, n_elements: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4", count=n_elements).copy()


def _dequantize_f16(raw: np.ndarray, n_elements: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f2", count=n_elements).astype(np.float32)


def _dequantize_bf16(raw: np.ndarray, n_elements: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2", count=n_elements)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _dequantize_q8_0(raw: np.ndarray, n_elements: int) -> np.ndarray:
    n_blocks = n_elements // 32
    blocks = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 34).reshape(n_blocks, 34)
    d = blocks[:, :2].copy().view("<f2").astype(np.float32)  # (nb, 1)
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)  # (nb, 32)
    return (d * qs).reshape(-1)


def _unpack_k4_scales(scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack 8 6-bit scales and 8 6-bit mins from 12 bytes per Q4_K/Q5_K block."""
    # scales: (nb, 12) uint8
    sc = np.empty((scales.shape[0], 8), dtype=np.uint8)
    mn = np.empty((scales.shape[0], 8), dtype=np.uint8)
    sc[:, 0:4] = scales[:, 0:4] & 0x3F
    mn[:, 0:4] = scales[:, 4:8] & 0x3F
    sc[:, 4:8] = (scales[:, 8:12] & 0x0F) | ((scales[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (scales[:, 8:12] >> 4) | ((scales[:, 4:8] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def _dequantize_q4_k(raw: np.ndarray, n_elements: int) -> np.ndarray:
    """Vectorized Q4_K dequantization matching llama.cpp `dequantize_row_q4_K`."""
    n_blocks = n_elements // 256
    blocks = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 144).reshape(n_blocks, 144)

    d = blocks[:, 0:2].copy().view("<f2").astype(np.float32)       # (nb, 1)
    dmin = blocks[:, 2:4].copy().view("<f2").astype(np.float32)    # (nb, 1)
    scales = blocks[:, 4:16]                                        # (nb, 12)
    qs = blocks[:, 16:144].reshape(n_blocks, 4, 32)                 # (nb, 4, 32)

    sc, mn = _unpack_k4_scales(scales)  # (nb, 8), (nb, 8)
    d_sc = d * sc        # (nb, 8)
    dm_mn = dmin * mn    # (nb, 8)

    out = np.empty((n_blocks, 4, 64), dtype=np.float32)
    q_lo = (qs & 0x0F).astype(np.float32)   # (nb, 4, 32)
    q_hi = (qs >> 4).astype(np.float32)     # (nb, 4, 32)

    out[:, :, 0:32] = d_sc[:, 0::2, None] * q_lo - dm_mn[:, 0::2, None]
    out[:, :, 32:64] = d_sc[:, 1::2, None] * q_hi - dm_mn[:, 1::2, None]
    return out.reshape(-1)


def _dequantize_q5_k(raw: np.ndarray, n_elements: int) -> np.ndarray:
    """Vectorized Q5_K dequantization matching llama.cpp `dequantize_row_q5_K`."""
    n_blocks = n_elements // 256
    blocks = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 176).reshape(n_blocks, 176)

    d = blocks[:, 0:2].copy().view("<f2").astype(np.float32)
    dmin = blocks[:, 2:4].copy().view("<f2").astype(np.float32)
    scales = blocks[:, 4:16]
    qh = blocks[:, 16:48]                                           # (nb, 32)
    qs = blocks[:, 48:176].reshape(n_blocks, 4, 32)

    sc, mn = _unpack_k4_scales(scales)
    d_sc = d * sc
    dm_mn = dmin * mn

    out = np.empty((n_blocks, 4, 64), dtype=np.float32)
    for c in range(4):
        u1 = np.uint8(1 << (2 * c))
        u2 = np.uint8(1 << (2 * c + 1))
        h1 = ((qh & u1) != 0).astype(np.float32) * 16.0
        h2 = ((qh & u2) != 0).astype(np.float32) * 16.0
        q_lo = (qs[:, c, :] & 0x0F).astype(np.float32) + h1
        q_hi = (qs[:, c, :] >> 4).astype(np.float32) + h2
        out[:, c, 0:32] = d_sc[:, 2 * c : 2 * c + 1] * q_lo - dm_mn[:, 2 * c : 2 * c + 1]
        out[:, c, 32:64] = d_sc[:, 2 * c + 1 : 2 * c + 2] * q_hi - dm_mn[:, 2 * c + 1 : 2 * c + 2]
    return out.reshape(-1)


def _dequantize_q6_k(raw: np.ndarray, n_elements: int) -> np.ndarray:
    """Vectorized Q6_K dequantization matching llama.cpp `dequantize_row_q6_K`."""
    n_blocks = n_elements // 256
    blocks = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 210).reshape(n_blocks, 210)

    ql = blocks[:, 0:128].reshape(n_blocks, 2, 64)
    qh = blocks[:, 128:192].reshape(n_blocks, 2, 32)
    sc = blocks[:, 192:208].view(np.int8).astype(np.float32).reshape(n_blocks, 2, 8)
    d = blocks[:, 208:210].copy().view("<f2").astype(np.float32)  # (nb, 1)

    d_sc = d[:, None, :] * sc  # (nb, 2, 8)

    # Split 32 indices into two 16-element groups matching `is = l // 16`
    ql0 = ql[:, :, 0:32].reshape(n_blocks, 2, 2, 16)
    ql1 = ql[:, :, 32:64].reshape(n_blocks, 2, 2, 16)
    qh0 = qh.reshape(n_blocks, 2, 2, 16)

    q1 = ((ql0 & 0x0F) | (((qh0 >> 0) & 0x03) << 4)).astype(np.int16) - 32
    q2 = ((ql1 & 0x0F) | (((qh0 >> 2) & 0x03) << 4)).astype(np.int16) - 32
    q3 = ((ql0 >> 4) | (((qh0 >> 4) & 0x03) << 4)).astype(np.int16) - 32
    q4 = ((ql1 >> 4) | (((qh0 >> 6) & 0x03) << 4)).astype(np.int16) - 32

    out = np.empty((n_blocks, 2, 4, 32), dtype=np.float32)
    out[:, :, 0, :] = (d_sc[:, :, 0:2, None] * q1.astype(np.float32)).reshape(n_blocks, 2, 32)
    out[:, :, 1, :] = (d_sc[:, :, 2:4, None] * q2.astype(np.float32)).reshape(n_blocks, 2, 32)
    out[:, :, 2, :] = (d_sc[:, :, 4:6, None] * q3.astype(np.float32)).reshape(n_blocks, 2, 32)
    out[:, :, 3, :] = (d_sc[:, :, 6:8, None] * q4.astype(np.float32)).reshape(n_blocks, 2, 32)
    return out.reshape(-1)


_DEQUANTIZERS: Dict[int, Callable[[np.ndarray, int], np.ndarray]] = {
    GGML_TYPE_F32: _dequantize_f32,
    GGML_TYPE_F16: _dequantize_f16,
    GGML_TYPE_BF16: _dequantize_bf16,
    GGML_TYPE_Q8_0: _dequantize_q8_0,
    GGML_TYPE_Q4_K: _dequantize_q4_k,
    GGML_TYPE_Q5_K: _dequantize_q5_k,
    GGML_TYPE_Q6_K: _dequantize_q6_k,
}


# ---------------------------------------------------------------------------
# GGUF v3 Reader
# ---------------------------------------------------------------------------

class GGUFReader:
    """Memory-mapped GGUF v3 reader with vectorized on-demand tensor dequantization."""

    def __init__(self, path_or_model: str | Path):
        self.path = resolve_ollama_model_blob(str(path_or_model))
        self._fp = open(self.path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.metadata: Dict[str, Any] = {}
        self.tensors: Dict[str, GGUFTensorInfo] = {}
        self.data_offset: int = 0
        self._parse_header()

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _read_u32(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _read_u64(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_str(self, pos: int) -> Tuple[str, int]:
        n, pos = self._read_u64(pos)
        s = self._mm[pos : pos + n].decode("utf-8", errors="replace")
        return s, pos + n

    def _read_val(self, pos: int, vtype: int) -> Tuple[Any, int]:
        if vtype == 0:
            return struct.unpack_from("<B", self._mm, pos)[0], pos + 1
        if vtype == 1:
            return struct.unpack_from("<b", self._mm, pos)[0], pos + 1
        if vtype == 2:
            return struct.unpack_from("<H", self._mm, pos)[0], pos + 2
        if vtype == 3:
            return struct.unpack_from("<h", self._mm, pos)[0], pos + 2
        if vtype == 4:
            return struct.unpack_from("<I", self._mm, pos)[0], pos + 4
        if vtype == 5:
            return struct.unpack_from("<i", self._mm, pos)[0], pos + 4
        if vtype == 6:
            return struct.unpack_from("<f", self._mm, pos)[0], pos + 4
        if vtype == 7:
            return struct.unpack_from("<?", self._mm, pos)[0], pos + 1
        if vtype == 8:
            return self._read_str(pos)
        if vtype == 9:
            elem_type, count = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            if elem_type == 8:
                out = []
                for _ in range(count):
                    s, pos = self._read_str(pos)
                    out.append(s)
                return out, pos
            # Fast numpy array path for numeric arrays
            fmt_map = {
                0: ("<u1", 1),
                1: ("<i1", 1),
                2: ("<u2", 2),
                3: ("<i2", 2),
                4: ("<u4", 4),
                5: ("<i4", 4),
                6: ("<f4", 4),
                7: ("?", 1),
                10: ("<u8", 8),
                11: ("<i8", 8),
                12: ("<f8", 8),
            }
            if elem_type in fmt_map:
                dt, sz = fmt_map[elem_type]
                arr = np.frombuffer(self._mm, dtype=dt, count=count, offset=pos).tolist()
                return arr, pos + count * sz
            out = []
            for _ in range(count):
                v, pos = self._read_val(pos, elem_type)
                out.append(v)
            return out, pos
        if vtype == 10:
            return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8
        if vtype == 11:
            return struct.unpack_from("<q", self._mm, pos)[0], pos + 8
        if vtype == 12:
            return struct.unpack_from("<d", self._mm, pos)[0], pos + 8
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")

    def _parse_header(self) -> None:
        magic = self._mm[0:4]
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {self.path} (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", self._mm, 4)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        pos = 24
        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype, pos = self._read_u32(pos)
            val, pos = self._read_val(pos, vtype)
            self.metadata[key] = val

        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            n_dims, pos = self._read_u32(pos)
            dims = struct.unpack_from(f"<{n_dims}Q", self._mm, pos)
            pos += 8 * n_dims
            ggml_type, offset = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            torch_shape = tuple(reversed(dims))
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                gguf_dims=tuple(dims),
                torch_shape=torch_shape,
                ggml_type=ggml_type,
                offset=offset,
            )

        alignment = int(self.metadata.get("general.alignment", 32))
        rem = pos % alignment
        self.data_offset = pos if rem == 0 else pos + (alignment - rem)

    def get_config(self) -> Qwen3Config:
        arch = self.metadata.get("general.architecture", "qwen3")
        if arch != "qwen3":
            raise ValueError(f"Expected qwen3 architecture, got {arch}")
        tokens = self.metadata["tokenizer.ggml.tokens"]
        return Qwen3Config(
            model_name=str(self.metadata.get("general.name", self.path.name)),
            num_layers=int(self.metadata["qwen3.block_count"]),
            hidden_size=int(self.metadata["qwen3.embedding_length"]),
            intermediate_size=int(self.metadata["qwen3.feed_forward_length"]),
            num_attention_heads=int(self.metadata["qwen3.attention.head_count"]),
            num_kv_heads=int(self.metadata["qwen3.attention.head_count_kv"]),
            head_dim=int(self.metadata["qwen3.attention.key_length"]),
            vocab_size=len(tokens),
            max_position_embeddings=int(self.metadata["qwen3.context_length"]),
            rope_theta=float(self.metadata["qwen3.rope.freq_base"]),
            rms_norm_eps=float(self.metadata["qwen3.attention.layer_norm_rms_epsilon"]),
            eos_token_id=int(self.metadata["tokenizer.ggml.eos_token_id"]),
            pad_token_id=int(self.metadata.get("tokenizer.ggml.padding_token_id", 151643)),
            bos_token_id=int(self.metadata.get("tokenizer.ggml.bos_token_id", 151643)),
            tie_word_embeddings=("output.weight" not in self.tensors),
        )

    def read_tensor_numpy(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        dequant = _DEQUANTIZERS.get(info.ggml_type)
        if dequant is None:
            raise NotImplementedError(
                f"Unsupported GGML tensor type {info.ggml_type} ({info.type_name}) for {name}"
            )
        start = self.data_offset + info.offset
        end = start + info.n_bytes
        raw = memoryview(self._mm)[start:end]
        arr = dequant(raw, info.n_elements)
        return arr.reshape(info.torch_shape)

    def read_tensor_torch(self, name: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        arr = self.read_tensor_numpy(name)
        t = torch.from_numpy(arr)
        return t if dtype == torch.float32 else t.to(dtype)

    def build_tokenizer(self) -> "Qwen3GGUFTokenizer":
        return Qwen3GGUFTokenizer.from_gguf_metadata(self.metadata)

    def tensor_type_summary(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for info in self.tensors.values():
            counts[info.type_name] = counts.get(info.type_name, 0) + 1
        return counts


# ---------------------------------------------------------------------------
# Pure-Python Qwen2 / Qwen3 Byte-Level BPE Tokenizer
# ---------------------------------------------------------------------------

def _bytes_to_unicode() -> Tuple[Dict[int, str], Dict[str, int]]:
    """Standard GPT-2 byte-to-unicode mapping used by Qwen2/Qwen3 GGUF tokenizers."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {v: k for k, v in b2u.items()}
    return b2u, u2b


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def _is_space(ch: str) -> bool:
    return ch.isspace()


def _qwen2_pretokenize(text: str) -> List[str]:
    """Pure-Python exact implementation of the Qwen2 pre-tokenization regex:
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    """
    n = len(text)
    i = 0
    pieces: List[str] = []
    contractions_3 = ("'re", "'ve", "'ll")
    contractions_2 = ("'s", "'t", "'m", "'d")

    while i < n:
        ch = text[i]

        # 1. Case-insensitive English contractions
        if ch == "'":
            rem3 = text[i : i + 3].lower()
            if rem3 in contractions_3:
                pieces.append(text[i : i + 3])
                i += 3
                continue
            rem2 = text[i : i + 2].lower()
            if rem2 in contractions_2:
                pieces.append(text[i : i + 2])
                i += 2
                continue

        # 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if _is_letter(ch):
            j = i + 1
            while j < n and _is_letter(text[j]):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue
        if ch not in ("\r", "\n") and not _is_number(ch) and (i + 1 < n and _is_letter(text[i + 1])):
            j = i + 2
            while j < n and _is_letter(text[j]):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        # 3. \p{N} (single digit/number char)
        if _is_number(ch):
            pieces.append(ch)
            i += 1
            continue

        # 4. ' '?[^\s\p{L}\p{N}]+[\r\n]*
        if (
            (not _is_space(ch) and not _is_letter(ch) and not _is_number(ch))
            or (ch == " " and i + 1 < n and not _is_space(text[i + 1]) and not _is_letter(text[i + 1]) and not _is_number(text[i + 1]))
        ):
            j = i + 1 if ch == " " else i
            while j < n and not _is_space(text[j]) and not _is_letter(text[j]) and not _is_number(text[j]):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            pieces.append(text[i:j])
            i = j
            continue

        # 5, 6, 7. Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
        if _is_space(ch):
            j = i
            last_nl = -1
            while j < n and _is_space(text[j]):
                if text[j] in ("\r", "\n"):
                    last_nl = j
                j += 1
            if last_nl != -1:
                pieces.append(text[i : last_nl + 1])
                i = last_nl + 1
            elif j < n and (j - i) > 1:
                # \s+(?!\S): leave last space to attach to next non-space token
                pieces.append(text[i : j - 1])
                i = j - 1
            else:
                pieces.append(text[i:j])
                i = j
            continue

        # Fallback single char
        pieces.append(ch)
        i += 1

    return pieces


class Qwen3GGUFTokenizer:
    """Self-contained Qwen3 BPE tokenizer loaded directly from GGUF metadata."""

    def __init__(
        self,
        tokens: List[str],
        merges: List[str],
        token_types: Optional[List[int]] = None,
        eos_token_id: int = 151645,
        pad_token_id: int = 151643,
    ):
        self.tokens = tokens
        self.vocab_size = len(tokens)
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(tokens)}
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.im_start_id = self.token_to_id.get("<|im_start|>", 151644)
        self.im_end_id = self.token_to_id.get("<|im_end|>", 151645)
        self.stop_token_ids = {self.eos_token_id, self.im_end_id, self.pad_token_id}

        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank

        self.byte_encoder, self.byte_decoder = _bytes_to_unicode()
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

        # Special tokens (control=3 and user-defined=4)
        specials: List[str] = []
        if token_types is not None:
            for idx, tt in enumerate(token_types):
                if tt in (3, 4):
                    tok = tokens[idx]
                    if tok:
                        specials.append(tok)
        else:
            for tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
                if tok in self.token_to_id:
                    specials.append(tok)

        specials.sort(key=len, reverse=True)
        self.special_tokens = set(specials)
        self._special_re = (
            re.compile("(" + "|".join(re.escape(s) for s in specials) + ")")
            if specials
            else None
        )

    @classmethod
    def from_gguf_metadata(cls, meta: Dict[str, Any]) -> "Qwen3GGUFTokenizer":
        return cls(
            tokens=meta["tokenizer.ggml.tokens"],
            merges=meta["tokenizer.ggml.merges"],
            token_types=meta.get("tokenizer.ggml.token_type"),
            eos_token_id=int(meta.get("tokenizer.ggml.eos_token_id", 151645)),
            pad_token_id=int(meta.get("tokenizer.ggml.padding_token_id", 151643)),
        )

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word

        ranks = self.bpe_ranks
        while len(word) > 1:
            best_pair = None
            best_rank = 1_000_000_000
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)

        self._bpe_cache[token] = word
        return word

    def encode(self, text: str, allow_special: bool = True) -> List[int]:
        ids: List[int] = []
        if allow_special and self._special_re is not None:
            segments = self._special_re.split(text)
        else:
            segments = [text]

        b_enc = self.byte_encoder
        t2i = self.token_to_id
        for seg in segments:
            if not seg:
                continue
            if allow_special and seg in self.special_tokens:
                ids.append(t2i[seg])
                continue
            for piece in _qwen2_pretokenize(seg):
                encoded = "".join(b_enc[b] for b in piece.encode("utf-8"))
                for bpe_tok in self._bpe(encoded):
                    tid = t2i.get(bpe_tok)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        # Byte fallback if any token wasn't found
                        for ch in bpe_tok:
                            ids.append(t2i[ch])
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()
        b_dec = self.byte_decoder

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            tid_i = int(tid)
            if tid_i < 0 or tid_i >= self.vocab_size:
                continue
            tok = self.tokens[tid_i]
            if tok in self.special_tokens:
                if skip_special_tokens:
                    continue
                flush_bytes()
                out_parts.append(tok)
                continue
            for ch in tok:
                b = b_dec.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    flush_bytes()
                    out_parts.append(ch)
        flush_bytes()
        return "".join(out_parts)

    def format_chat(
        self,
        messages: Sequence[Dict[str, str]],
        add_generation_prompt: bool = True,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        """Format chat messages using the exact Ollama Qwen3 chat template."""
        parts: List[str] = []
        for idx, msg in enumerate(messages):
            role = msg.get("role", "user")
            content = str(msg.get("content", ""))
            if role == "system" and idx == 0:
                parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
            elif role == "user":
                parts.append(f"<|im_start|>user\n{content}<|im_end|>\n")
            elif role == "assistant":
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
            elif role == "tool":
                parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if enable_thinking is False:
                parts.append("<think>\n\n</think>\n\n")
        return "".join(parts)


# ---------------------------------------------------------------------------
# Pure-PyTorch FP32 Reference Qwen3 Model (for dequant + ttnn PCC verification)
# ---------------------------------------------------------------------------

def rms_norm_pt(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f = x.float()
    var = x_f.pow(2).mean(dim=-1, keepdim=True)
    return (x_f * torch.rsqrt(var + eps)) * weight.float()


def precompute_rope_cos_sin(
    head_dim: int,
    max_seq_len: int,
    theta: float = 1_000_000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute RoPE cos/sin tables of shape (max_seq_len, head_dim) in Llama/Qwen half-split layout."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (max_seq_len, head_dim)
    return emb.cos(), emb.sin()


def apply_rope_pt(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply half-split RoPE to x of shape (B, H, S, D)."""
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos + rot * sin


class Qwen3PyTorchReference:
    """Exact FP32 PyTorch reference Qwen3 model loaded directly from a GGUF file."""

    def __init__(
        self,
        reader: GGUFReader,
        max_seq_len: int = 2048,
        weight_dtype: torch.dtype = torch.float32,
    ):
        self.cfg = reader.get_config()
        self.max_seq_len = max_seq_len
        self.weight_dtype = weight_dtype

        self.embed_tokens = reader.read_tensor_torch("token_embd.weight", dtype=weight_dtype)
        self.final_norm = reader.read_tensor_torch("output_norm.weight", dtype=torch.float32)
        if self.cfg.tie_word_embeddings:
            self.lm_head = self.embed_tokens
        else:
            self.lm_head = reader.read_tensor_torch("output.weight", dtype=weight_dtype)

        self.layers: List[Dict[str, torch.Tensor]] = []
        for i in range(self.cfg.num_layers):
            p = f"blk.{i}"
            self.layers.append(
                {
                    "attn_norm": reader.read_tensor_torch(f"{p}.attn_norm.weight", torch.float32),
                    "wq": reader.read_tensor_torch(f"{p}.attn_q.weight", weight_dtype),
                    "wk": reader.read_tensor_torch(f"{p}.attn_k.weight", weight_dtype),
                    "wv": reader.read_tensor_torch(f"{p}.attn_v.weight", weight_dtype),
                    "wo": reader.read_tensor_torch(f"{p}.attn_output.weight", weight_dtype),
                    "q_norm": reader.read_tensor_torch(f"{p}.attn_q_norm.weight", torch.float32),
                    "k_norm": reader.read_tensor_torch(f"{p}.attn_k_norm.weight", torch.float32),
                    "ffn_norm": reader.read_tensor_torch(f"{p}.ffn_norm.weight", torch.float32),
                    "w_gate": reader.read_tensor_torch(f"{p}.ffn_gate.weight", weight_dtype),
                    "w_up": reader.read_tensor_torch(f"{p}.ffn_up.weight", weight_dtype),
                    "w_down": reader.read_tensor_torch(f"{p}.ffn_down.weight", weight_dtype),
                }
            )

        self.cos_table, self.sin_table = precompute_rope_cos_sin(
            self.cfg.head_dim, max_seq_len, self.cfg.rope_theta
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        kv_cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_layer_outputs: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]], Dict[str, torch.Tensor]]:
        """Forward pass for input_ids of shape (B, S)."""
        bsz, seq_len = input_ids.shape
        h = self.embed_tokens[input_ids].float()  # (B, S, H)
        traces: Dict[str, torch.Tensor] = {}
        if return_layer_outputs:
            traces["embed"] = h.clone()

        cos = self.cos_table[start_pos : start_pos + seq_len][None, None, :, :]
        sin = self.sin_table[start_pos : start_pos + seq_len][None, None, :, :]

        new_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        n_q = self.cfg.num_attention_heads
        n_kv = self.cfg.num_kv_heads
        hd = self.cfg.head_dim
        g = self.cfg.num_kv_groups
        scale = 1.0 / math.sqrt(hd)

        for idx, lw in enumerate(self.layers):
            residual = h
            x_norm = rms_norm_pt(h, lw["attn_norm"], self.cfg.rms_norm_eps)

            q = F.linear(x_norm, lw["wq"].float()).view(bsz, seq_len, n_q, hd)
            k = F.linear(x_norm, lw["wk"].float()).view(bsz, seq_len, n_kv, hd)
            v = F.linear(x_norm, lw["wv"].float()).view(bsz, seq_len, n_kv, hd)

            # Qwen3 QK-Norm (per-head RMSNorm BEFORE RoPE)
            q = rms_norm_pt(q, lw["q_norm"], self.cfg.rms_norm_eps).transpose(1, 2)  # (B, n_q, S, hd)
            k = rms_norm_pt(k, lw["k_norm"], self.cfg.rms_norm_eps).transpose(1, 2)  # (B, n_kv, S, hd)
            v = v.transpose(1, 2)                                                     # (B, n_kv, S, hd)

            q = apply_rope_pt(q, cos, sin)
            k = apply_rope_pt(k, cos, sin)

            if kv_cache is not None and idx < len(kv_cache):
                k_prev, v_prev = kv_cache[idx]
                k_full = torch.cat([k_prev, k], dim=2)
                v_full = torch.cat([v_prev, v], dim=2)
            else:
                k_full, v_full = k, v
            new_cache.append((k_full, v_full))

            # Repeat KV heads for GQA
            k_rep = k_full.repeat_interleave(g, dim=1)
            v_rep = v_full.repeat_interleave(g, dim=1)

            scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
            total_len = k_full.shape[2]
            if seq_len > 1:
                q_pos = torch.arange(start_pos, start_pos + seq_len)[:, None]
                k_pos = torch.arange(0, total_len)[None, :]
                mask = torch.where(k_pos <= q_pos, 0.0, float("-inf"))
                scores = scores + mask[None, None, :, :]

            attn_probs = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_probs, v_rep)  # (B, n_q, S, hd)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, n_q * hd)
            h = residual + F.linear(attn_out, lw["wo"].float())

            # SwiGLU MLP
            residual = h
            x_mlp = rms_norm_pt(h, lw["ffn_norm"], self.cfg.rms_norm_eps)
            gate = F.silu(F.linear(x_mlp, lw["w_gate"].float()))
            up = F.linear(x_mlp, lw["w_up"].float())
            h = residual + F.linear(gate * up, lw["w_down"].float())

            if return_layer_outputs:
                traces[f"layer_{idx}"] = h.clone()

        h = rms_norm_pt(h, self.final_norm, self.cfg.rms_norm_eps)
        if return_layer_outputs:
            traces["final_norm"] = h.clone()
        logits = F.linear(h, self.lm_head.float())
        return logits, new_cache, traces

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: List[int],
        max_new_tokens: int = 32,
        stop_token_ids: Optional[set[int]] = None,
    ) -> List[int]:
        ids = torch.tensor([input_ids], dtype=torch.long)
        logits, kv, _ = self.forward(ids, start_pos=0)
        next_tok = int(torch.argmax(logits[0, -1]).item())
        generated = [next_tok]
        pos = len(input_ids)
        for _ in range(max_new_tokens - 1):
            if stop_token_ids and next_tok in stop_token_ids:
                break
            step_ids = torch.tensor([[next_tok]], dtype=torch.long)
            logits, kv, _ = self.forward(step_ids, start_pos=pos, kv_cache=kv)
            next_tok = int(torch.argmax(logits[0, -1]).item())
            generated.append(next_tok)
            pos += 1
        return generated


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect and test local Qwen3 GGUF loading.")
    parser.add_argument("--model", default="qwen3:0.6b")
    parser.add_argument("--prompt", default="What is 2 + 2? Answer in one word.")
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--no-think", action="store_true")
    args = parser.parse_args()

    with GGUFReader(args.model) as reader:
        cfg = reader.get_config()
        print("Loaded GGUF:", reader.path)
        print("Config:", cfg)
        print("Tensor types:", reader.tensor_type_summary())
        tok = reader.build_tokenizer()
        messages = [{"role": "user", "content": args.prompt}]
        formatted = tok.format_chat(messages, enable_thinking=not args.no_think)
        ids = tok.encode(formatted)
        print(f"Prompt tokens ({len(ids)}):", ids[:20], "...")
        model = Qwen3PyTorchReference(reader, max_seq_len=512)
        gen = model.generate_greedy(ids, max_new_tokens=args.max_tokens, stop_token_ids=tok.stop_token_ids)
        print("Generated IDs:", gen)
        print("Generated text:", repr(tok.decode(gen)))
