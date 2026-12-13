"""Self-contained Qwen2 / DeepSeek-R1-Distill-Qwen-7B GGUF loader, tokenizer,
reasoning trace parser, and PyTorch FP32 reference implementation.

Reuses the proven local GGUF v3 mmap reader and vectorized GGML dequantizers from
`../gguf_loader.py` while implementing exact Qwen2 architectural semantics:
  - QKV projection biases (`attn_q.bias`, `attn_k.bias`, `attn_v.bias`)
  - No per-head QK-Norm (unlike Qwen3)
  - Untied `output.weight` LM head (`152,064 x 3,584`)
  - `rope_theta = 10000.0`, `rms_norm_eps = 1e-6`, `28Q / 4KV` GQA (`head_dim = 128`)
  - Exact DeepSeek-R1 special tokens (`<｜begin▁of▁sentence｜>`, `<｜User｜>`,
    `<｜Assistant｜>`, `<｜end▁of▁sentence｜>`, `<think>`, `</think>`) matching
    local Ollama `deepseek-r1:7b-qwen-distill-q8_0`.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

# Ensure parent repository root is importable for shared GGUFReader & dequantizers
_PARENT_DIR = str(Path(__file__).resolve().parent.parent)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from gguf_loader import (  # noqa: E402
    GGUFReader,
    OLLAMA_MODELS_ROOT,
    _bytes_to_unicode,
    _qwen2_pretokenize,
    apply_rope_pt,
    precompute_rope_cos_sin,
    resolve_ollama_model_blob,
    rms_norm_pt,
)

# Exact DeepSeek-R1-Distill-Qwen Unicode special token strings (fullwidth ｜ U+FF5C, ▁ U+2581)
DS_BOS_TOKEN = "<\uff5cbegin\u2581of\u2581sentence\uff5c>"
DS_EOS_TOKEN = "<\uff5cend\u2581of\u2581sentence\uff5c>"
DS_USER_TOKEN = "<\uff5cUser\uff5c>"
DS_ASSISTANT_TOKEN = "<\uff5cAssistant\uff5c>"
DS_THINK_START = "<think>"
DS_THINK_END = "</think>"

DEFAULT_DEEPSEEK_MODEL = "deepseek-r1:7b-qwen-distill-q8_0"


@dataclass(frozen=True)
class Qwen2Config:
    model_name: str
    architecture: str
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
    add_bos_token: bool
    tie_word_embeddings: bool
    has_qkv_bias: bool
    has_qk_norm: bool

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_kv_heads


def get_qwen2_config(reader: GGUFReader) -> Qwen2Config:
    """Extract exact Qwen2 / DeepSeek-R1-Distill-Qwen config directly from GGUF metadata."""
    meta = reader.metadata
    arch = str(meta.get("general.architecture", "qwen2"))
    if arch != "qwen2":
        raise ValueError(f"Expected qwen2 architecture, got {arch!r}")

    tokens = meta["tokenizer.ggml.tokens"]
    hidden_size = int(meta["qwen2.embedding_length"])
    num_heads = int(meta["qwen2.attention.head_count"])
    head_dim = int(meta.get("qwen2.attention.key_length", hidden_size // num_heads))

    has_qkv_bias = (
        "blk.0.attn_q.bias" in reader.tensors
        and "blk.0.attn_k.bias" in reader.tensors
        and "blk.0.attn_v.bias" in reader.tensors
    )
    has_qk_norm = (
        "blk.0.attn_q_norm.weight" in reader.tensors
        and "blk.0.attn_k_norm.weight" in reader.tensors
    )

    return Qwen2Config(
        model_name=str(meta.get("general.name", reader.path.name)),
        architecture=arch,
        num_layers=int(meta["qwen2.block_count"]),
        hidden_size=hidden_size,
        intermediate_size=int(meta["qwen2.feed_forward_length"]),
        num_attention_heads=num_heads,
        num_kv_heads=int(meta["qwen2.attention.head_count_kv"]),
        head_dim=head_dim,
        vocab_size=len(tokens),
        max_position_embeddings=int(meta["qwen2.context_length"]),
        rope_theta=float(meta.get("qwen2.rope.freq_base", 10000.0)),
        rms_norm_eps=float(meta["qwen2.attention.layer_norm_rms_epsilon"]),
        eos_token_id=int(meta["tokenizer.ggml.eos_token_id"]),
        pad_token_id=int(meta.get("tokenizer.ggml.padding_token_id", 151643)),
        bos_token_id=int(meta.get("tokenizer.ggml.bos_token_id", 151646)),
        add_bos_token=bool(meta.get("tokenizer.ggml.add_bos_token", True)),
        tie_word_embeddings=("output.weight" not in reader.tensors),
        has_qkv_bias=has_qkv_bias,
        has_qk_norm=has_qk_norm,
    )


def parse_deepseek_response(raw_text: str) -> Tuple[str, str]:
    """Split a DeepSeek-R1 generation into `(thinking, answer)`.

    Handles all 3 real-world DeepSeek-R1 output patterns:
      1. `<think>...</think>final answer` (complete reasoning trace + visible answer)
      2. `...reasoning...</think>final answer` (when `<think>` was pre-seeded in prompt)
      3. `<think>...truncated reasoning` (unclosed `<think>` when `num_predict` hit limit)
      4. Plain text without `<think>` tags (`thinking == ""`, `answer == raw_text.strip()`)
    """
    text = raw_text.strip()
    if not text:
        return "", ""

    # Case 1: Full <think>...</think> block(s)
    if DS_THINK_START in text and DS_THINK_END in text:
        m = re.search(r"<think>(.*?)</think>(.*)", text, flags=re.DOTALL)
        if m:
            return m.group(1).strip(), m.group(2).strip()

    # Case 2: Prompt already ended with <think>, so output contains `...</think>answer`
    if DS_THINK_END in text and DS_THINK_START not in text:
        think_part, ans_part = text.split(DS_THINK_END, 1)
        return think_part.strip(), ans_part.strip()

    # Case 3: Unclosed <think> (generation stopped inside reasoning trace)
    if DS_THINK_START in text and DS_THINK_END not in text:
        after_open = text.split(DS_THINK_START, 1)[1]
        return after_open.strip(), ""

    # Case 4: No think tags present
    return "", text


class DeepSeekR1Tokenizer:
    """Self-contained Qwen2 / DeepSeek-R1 byte-level BPE tokenizer loaded from GGUF metadata."""

    def __init__(
        self,
        tokens: List[str],
        merges: List[str],
        token_types: Optional[List[int]] = None,
        bos_token_id: int = 151646,
        eos_token_id: int = 151643,
        pad_token_id: int = 151643,
        add_bos_token: bool = True,
    ):
        self.tokens = tokens
        self.vocab_size = len(tokens)
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(tokens)}
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.add_bos_token = add_bos_token

        self.bos_token = tokens[bos_token_id] if 0 <= bos_token_id < len(tokens) else DS_BOS_TOKEN
        self.eos_token = tokens[eos_token_id] if 0 <= eos_token_id < len(tokens) else DS_EOS_TOKEN
        self.user_token_id = self.token_to_id.get(DS_USER_TOKEN, 151644)
        self.assistant_token_id = self.token_to_id.get(DS_ASSISTANT_TOKEN, 151645)
        self.think_start_id = self.token_to_id.get(DS_THINK_START, 151648)
        self.think_end_id = self.token_to_id.get(DS_THINK_END, 151649)

        # Match Ollama params stop tokens: BOS, EOS, User, Assistant
        self.stop_token_ids = {
            self.eos_token_id,
            self.pad_token_id,
            self.user_token_id,
            self.assistant_token_id,
            self.bos_token_id,
        }

        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank

        self.byte_encoder, self.byte_decoder = _bytes_to_unicode()
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

        # Register control (3) and user-defined (4) special tokens
        specials: List[str] = []
        if token_types is not None:
            for idx, tt in enumerate(token_types):
                if tt in (3, 4):
                    tok = tokens[idx]
                    if tok:
                        specials.append(tok)
        else:
            for tok in (
                DS_BOS_TOKEN,
                DS_EOS_TOKEN,
                DS_USER_TOKEN,
                DS_ASSISTANT_TOKEN,
                DS_THINK_START,
                DS_THINK_END,
            ):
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
    def from_gguf_metadata(cls, meta: Dict[str, Any]) -> "DeepSeekR1Tokenizer":
        return cls(
            tokens=meta["tokenizer.ggml.tokens"],
            merges=meta["tokenizer.ggml.merges"],
            token_types=meta.get("tokenizer.ggml.token_type"),
            bos_token_id=int(meta.get("tokenizer.ggml.bos_token_id", 151646)),
            eos_token_id=int(meta.get("tokenizer.ggml.eos_token_id", 151643)),
            pad_token_id=int(meta.get("tokenizer.ggml.padding_token_id", 151643)),
            add_bos_token=bool(meta.get("tokenizer.ggml.add_bos_token", True)),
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

    def encode(
        self,
        text: str,
        *,
        allow_special: bool = True,
        add_bos: bool = False,
    ) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_token_id)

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
        *,
        add_generation_prompt: bool = True,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        """Format chat messages matching the exact Ollama DeepSeek-R1 GGUF chat template.

        Template (with `add_bos_token=True`):
          `<｜begin▁of▁sentence｜>{system}<｜User｜>{user}<｜Assistant｜>`

        - `enable_thinking=None` (default): matches Ollama verbatim (model emits `<think>\\n...` itself).
        - `enable_thinking=True`: explicitly appends `<think>\\n` to force chain-of-thought.
        - `enable_thinking=False`: appends `<think>\\n\\n</think>\\n\\n` to skip chain-of-thought.
        """
        system_prompt = ""
        non_system: List[Dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = str(msg.get("content", ""))
            if role == "system":
                system_prompt = content
            else:
                non_system.append({"role": role, "content": content})

        parts: List[str] = []
        if self.add_bos_token:
            parts.append(self.bos_token)
        if system_prompt:
            parts.append(system_prompt)

        for idx, msg in enumerate(non_system):
            is_last = idx == len(non_system) - 1
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                parts.append(f"{DS_USER_TOKEN}{content}")
            elif role == "assistant":
                # DeepSeek-R1 template strips prior <think>...</think> from history
                if DS_THINK_END in content:
                    content = content.split(DS_THINK_END)[-1]
                parts.append(f"{DS_ASSISTANT_TOKEN}{content}")
                if not is_last:
                    parts.append(self.eos_token)
            else:
                parts.append(f"{DS_USER_TOKEN}{content}")

        if add_generation_prompt and (not non_system or non_system[-1]["role"] != "assistant"):
            parts.append(DS_ASSISTANT_TOKEN)
            if enable_thinking is True:
                parts.append(f"{DS_THINK_START}\n")
            elif enable_thinking is False:
                parts.append(f"{DS_THINK_START}\n\n{DS_THINK_END}\n\n")

        return "".join(parts)


class Qwen2PyTorchReference:
    """Exact FP32/BF16 PyTorch reference Qwen2 model loaded directly from GGUF.

    Implements Qwen2's exact math:
      - QKV biases (`attn_q.bias`, `attn_k.bias`, `attn_v.bias`) added before head split & RoPE
      - NO per-head QK-Norm
      - Untied `output.weight` LM head
      - RoPE (`theta=10000.0`) & GQA (`28Q / 4KV`, group size = 7)

    Uses `weight_dtype=torch.bfloat16` optionally to save host RAM on 7.6B models (~15 GB
    in bf16 vs ~30 GB in fp32), while performing all activations, norms, RoPE, softmax,
    and accumulations in FP32!
    """

    def __init__(
        self,
        reader: GGUFReader,
        max_seq_len: int = 2048,
        weight_dtype: torch.dtype = torch.float32,
        num_layers_limit: Optional[int] = None,
    ):
        self.cfg = get_qwen2_config(reader)
        self.max_seq_len = max_seq_len
        self.weight_dtype = weight_dtype
        n_layers = self.cfg.num_layers if num_layers_limit is None else min(num_layers_limit, self.cfg.num_layers)

        self.embed_tokens = reader.read_tensor_torch("token_embd.weight", dtype=weight_dtype)
        self.final_norm = reader.read_tensor_torch("output_norm.weight", dtype=torch.float32)
        if self.cfg.tie_word_embeddings:
            self.lm_head = self.embed_tokens
        else:
            self.lm_head = reader.read_tensor_torch("output.weight", dtype=weight_dtype)

        self.layers: List[Dict[str, Optional[torch.Tensor]]] = []
        for i in range(n_layers):
            p = f"blk.{i}"
            self.layers.append(
                {
                    "attn_norm": reader.read_tensor_torch(f"{p}.attn_norm.weight", torch.float32),
                    "wq": reader.read_tensor_torch(f"{p}.attn_q.weight", weight_dtype),
                    "wk": reader.read_tensor_torch(f"{p}.attn_k.weight", weight_dtype),
                    "wv": reader.read_tensor_torch(f"{p}.attn_v.weight", weight_dtype),
                    "bq": reader.read_tensor_torch(f"{p}.attn_q.bias", torch.float32)
                    if f"{p}.attn_q.bias" in reader.tensors
                    else None,
                    "bk": reader.read_tensor_torch(f"{p}.attn_k.bias", torch.float32)
                    if f"{p}.attn_k.bias" in reader.tensors
                    else None,
                    "bv": reader.read_tensor_torch(f"{p}.attn_v.bias", torch.float32)
                    if f"{p}.attn_v.bias" in reader.tensors
                    else None,
                    "wo": reader.read_tensor_torch(f"{p}.attn_output.weight", weight_dtype),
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
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]], Dict[str, torch.Tensor]]:
        """Forward pass for input_ids of shape `(B, S)`."""
        bsz, seq_len = input_ids.shape
        h = self.embed_tokens[input_ids].float()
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
            attn_norm = lw["attn_norm"]
            assert attn_norm is not None
            x_norm = rms_norm_pt(h, attn_norm, self.cfg.rms_norm_eps)

            wq, wk, wv, wo = lw["wq"], lw["wk"], lw["wv"], lw["wo"]
            assert wq is not None and wk is not None and wv is not None and wo is not None
            q = F.linear(x_norm, wq.float(), lw["bq"]).view(bsz, seq_len, n_q, hd).transpose(1, 2)
            k = F.linear(x_norm, wk.float(), lw["bk"]).view(bsz, seq_len, n_kv, hd).transpose(1, 2)
            v = F.linear(x_norm, wv.float(), lw["bv"]).view(bsz, seq_len, n_kv, hd).transpose(1, 2)

            # Qwen2: NO QK-Norm; apply RoPE directly to Q and K
            q = apply_rope_pt(q, cos, sin)
            k = apply_rope_pt(k, cos, sin)

            if kv_cache is not None and idx < len(kv_cache):
                k_prev, v_prev = kv_cache[idx]
                k_full = torch.cat([k_prev, k], dim=2)
                v_full = torch.cat([v_prev, v], dim=2)
            else:
                k_full, v_full = k, v
            new_cache.append((k_full, v_full))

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
            attn_out = torch.matmul(attn_probs, v_rep)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, n_q * hd)
            h = residual + F.linear(attn_out, wo.float())

            # SwiGLU MLP
            residual = h
            ffn_norm = lw["ffn_norm"]
            w_gate, w_up, w_down = lw["w_gate"], lw["w_up"], lw["w_down"]
            assert ffn_norm is not None and w_gate is not None and w_up is not None and w_down is not None
            x_mlp = rms_norm_pt(h, ffn_norm, self.cfg.rms_norm_eps)
            gate = F.silu(F.linear(x_mlp, w_gate.float()))
            up = F.linear(x_mlp, w_up.float())
            h = residual + F.linear(gate * up, w_down.float())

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
        input_ids: Sequence[int],
        max_new_tokens: int = 32,
        stop_token_ids: Optional[set[int]] = None,
    ) -> List[int]:
        ids = torch.tensor([list(input_ids)], dtype=torch.long)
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


@torch.no_grad()
def streaming_pytorch_fp32_reference(
    reader: GGUFReader,
    input_ids: Sequence[int],
    *,
    return_layer_outputs: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Memory-efficient exact FP32 PyTorch reference forward pass (streams 1 layer at a time).

    Peak host RAM is ~2.5 GB instead of ~31 GB for DeepSeek-R1-7B FP32 weights, while
    producing bit-for-bit identical FP32 activations and logits to `Qwen2PyTorchReference`!
    """
    cfg = get_qwen2_config(reader)
    seq_len = len(input_ids)
    idx_t = torch.tensor(list(input_ids), dtype=torch.long)

    embed_w = reader.read_tensor_torch("token_embd.weight", dtype=torch.float32)
    h = embed_w[idx_t].unsqueeze(0).contiguous()  # (1, S, H)
    del embed_w

    traces: Dict[str, torch.Tensor] = {}
    if return_layer_outputs:
        traces["embed"] = h.clone()

    cos_table, sin_table = precompute_rope_cos_sin(cfg.head_dim, max(seq_len, 64), cfg.rope_theta)
    cos = cos_table[:seq_len][None, None, :, :]
    sin = sin_table[:seq_len][None, None, :, :]

    n_q = cfg.num_attention_heads
    n_kv = cfg.num_kv_heads
    hd = cfg.head_dim
    g = cfg.num_kv_groups
    scale = 1.0 / math.sqrt(hd)

    for idx in range(cfg.num_layers):
        p = f"blk.{idx}"
        residual = h
        attn_norm = reader.read_tensor_torch(f"{p}.attn_norm.weight", torch.float32)
        x_norm = rms_norm_pt(h, attn_norm, cfg.rms_norm_eps)

        wq = reader.read_tensor_torch(f"{p}.attn_q.weight", torch.float32)
        wk = reader.read_tensor_torch(f"{p}.attn_k.weight", torch.float32)
        wv = reader.read_tensor_torch(f"{p}.attn_v.weight", torch.float32)
        bq = reader.read_tensor_torch(f"{p}.attn_q.bias", torch.float32) if f"{p}.attn_q.bias" in reader.tensors else None
        bk = reader.read_tensor_torch(f"{p}.attn_k.bias", torch.float32) if f"{p}.attn_k.bias" in reader.tensors else None
        bv = reader.read_tensor_torch(f"{p}.attn_v.bias", torch.float32) if f"{p}.attn_v.bias" in reader.tensors else None

        q = F.linear(x_norm, wq, bq).view(1, seq_len, n_q, hd).transpose(1, 2)
        k = F.linear(x_norm, wk, bk).view(1, seq_len, n_kv, hd).transpose(1, 2)
        v = F.linear(x_norm, wv, bv).view(1, seq_len, n_kv, hd).transpose(1, 2)
        del wq, wk, wv, bq, bk, bv

        q = apply_rope_pt(q, cos, sin)
        k = apply_rope_pt(k, cos, sin)

        k_rep = k.repeat_interleave(g, dim=1)
        v_rep = v.repeat_interleave(g, dim=1)
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
        if seq_len > 1:
            pos = torch.arange(seq_len)
            mask = torch.where(pos[None, :] <= pos[:, None], 0.0, float("-inf"))
            scores = scores + mask[None, None, :, :]
        attn_probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v_rep).transpose(1, 2).contiguous().view(1, seq_len, n_q * hd)

        wo = reader.read_tensor_torch(f"{p}.attn_output.weight", torch.float32)
        h = residual + F.linear(attn_out, wo)
        del wo

        residual = h
        ffn_norm = reader.read_tensor_torch(f"{p}.ffn_norm.weight", torch.float32)
        x_mlp = rms_norm_pt(h, ffn_norm, cfg.rms_norm_eps)
        w_gate = reader.read_tensor_torch(f"{p}.ffn_gate.weight", torch.float32)
        gate = F.silu(F.linear(x_mlp, w_gate))
        del w_gate
        w_up = reader.read_tensor_torch(f"{p}.ffn_up.weight", torch.float32)
        up = F.linear(x_mlp, w_up)
        del w_up
        w_down = reader.read_tensor_torch(f"{p}.ffn_down.weight", torch.float32)
        h = residual + F.linear(gate * up, w_down)
        del w_down, gate, up

        if return_layer_outputs:
            traces[f"layer_{idx}"] = h.clone()

    final_norm = reader.read_tensor_torch("output_norm.weight", torch.float32)
    h = rms_norm_pt(h, final_norm, cfg.rms_norm_eps)
    if return_layer_outputs:
        traces["final_norm"] = h.clone()

    lm_name = "token_embd.weight" if cfg.tie_word_embeddings else "output.weight"
    lm_head = reader.read_tensor_torch(lm_name, torch.float32)
    logits = F.linear(h, lm_head)
    del lm_head
    return logits, traces
