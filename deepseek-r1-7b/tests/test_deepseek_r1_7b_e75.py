"""Comprehensive unit, mathematical LSE equivalence, HTTP schema, and live
Tenstorrent Grayskull e75 (`device_id=1`) parity, reasoning, batching, and
Host-RAM paged KV-cache offloading tests for DeepSeek-R1-Distill-Qwen-7B.

Run via:
  source ../../env.sh
  pytest -v tests/test_deepseek_r1_7b_e75.py
"""

from __future__ import annotations

import json
import math
import sys
import threading
import urllib.request
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deepseek_r1_7b_e75_ttnn import (
    KV_BYTES_PER_TOK_DEEPSEEK_7B,
    DeepSeekR1E75Engine,
    GenerationResult,
    cpu_block_lse_attention,
    max_safe_on_device_kv_tokens,
    online_lse_merge,
)
from e75_deepseek_server import DeepSeekE75Backend, create_server
from qwen2_gguf import (
    DEFAULT_DEEPSEEK_MODEL,
    DS_ASSISTANT_TOKEN,
    DS_BOS_TOKEN,
    DS_EOS_TOKEN,
    DS_USER_TOKEN,
    DeepSeekR1Tokenizer,
    GGUFReader,
    Qwen2PyTorchReference,
    get_qwen2_config,
    parse_deepseek_response,
    resolve_ollama_model_blob,
)

CACHE_DIR = ROOT / ".tt_weight_cache"


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    a_c = af - af.mean()
    b_c = bf - bf.mean()
    return float((torch.dot(a_c, b_c) / (torch.linalg.norm(a_c) * torch.linalg.norm(b_c))).item())


# ---------------------------------------------------------------------------
# 1. GGUF Resolution, Qwen2 Config, Tokenizer & Reasoning Parser (CPU-only)
# ---------------------------------------------------------------------------

def test_resolve_deepseek_ollama_blob() -> None:
    blob = resolve_ollama_model_blob(DEFAULT_DEEPSEEK_MODEL)
    assert blob.is_file()
    assert blob.stat().st_size > 7_500_000_000


def test_qwen2_gguf_metadata_biases_and_untied_lm_head() -> None:
    with GGUFReader(DEFAULT_DEEPSEEK_MODEL) as reader:
        cfg = get_qwen2_config(reader)
        assert cfg.architecture == "qwen2"
        assert cfg.num_layers == 28
        assert cfg.hidden_size == 3584
        assert cfg.intermediate_size == 18944
        assert cfg.num_attention_heads == 28
        assert cfg.num_kv_heads == 4
        assert cfg.head_dim == 128
        assert cfg.num_kv_groups == 7
        assert cfg.vocab_size == 152064
        assert cfg.vocab_size % (4 * 32) == 0
        assert cfg.rope_theta == pytest.approx(10000.0)
        assert cfg.rms_norm_eps == pytest.approx(1e-6, rel=1e-4)
        assert cfg.has_qkv_bias is True
        assert cfg.has_qk_norm is False
        assert cfg.tie_word_embeddings is False

        # Exact Qwen2 bias + untied output.weight tensor shapes
        assert reader.tensors["blk.0.attn_q.bias"].torch_shape == (3584,)
        assert reader.tensors["blk.0.attn_k.bias"].torch_shape == (512,)
        assert reader.tensors["blk.0.attn_v.bias"].torch_shape == (512,)
        assert reader.tensors["output.weight"].torch_shape == (152064, 3584)
        assert "blk.0.attn_q_norm.weight" not in reader.tensors

    # Exact KV cache math: 28L * 2(K,V) * 4 KV heads * 128 hd * 2 B = 56 KiB/tok
    assert KV_BYTES_PER_TOK_DEEPSEEK_7B == 56 * 1024
    # With 4.35 GiB bfp4_mlp weights under 6.5 GiB safe DRAM budget -> >= 32,768 tokens at B=1
    assert max_safe_on_device_kv_tokens(4.35, KV_BYTES_PER_TOK_DEEPSEEK_7B, batch_size=1) >= 32768


def test_deepseek_tokenizer_chat_template_and_think_parser() -> None:
    with GGUFReader(DEFAULT_DEEPSEEK_MODEL) as reader:
        tok = DeepSeekR1Tokenizer.from_gguf_metadata(reader.metadata)

    # Exact 11-token match with live Ollama `deepseek-r1:7b-qwen-distill-q8_0`
    fmt = tok.format_chat([{"role": "user", "content": "What is 2 + 2?"}], add_generation_prompt=True)
    ids = tok.encode(fmt)
    assert len(ids) == 11
    assert ids[0] == tok.bos_token_id
    assert ids[1] == tok.user_token_id
    assert ids[-1] == tok.assistant_token_id
    assert tok.decode(ids, skip_special_tokens=False) == fmt

    # Special tokens roundtrip cleanly
    sample = f"{DS_BOS_TOKEN}{DS_USER_TOKEN}Hi{DS_ASSISTANT_TOKEN}<think>\nStep 1\n</think>\n4{DS_EOS_TOKEN}"
    assert tok.decode(tok.encode(sample), skip_special_tokens=False) == sample

    # Reasoning parser handles all 4 cases
    th, ans = parse_deepseek_response("<think>\n3x = 21\n</think>\nx = 7")
    assert th == "3x = 21" and ans == "x = 7"

    th2, ans2 = parse_deepseek_response("Step 1</think>Final 42")
    assert th2 == "Step 1" and ans2 == "Final 42"

    th3, ans3 = parse_deepseek_response("<think>Still reasoning...")
    assert th3 == "Still reasoning..." and ans3 == ""

    th4, ans4 = parse_deepseek_response("Plain answer only.")
    assert th4 == "" and ans4 == "Plain answer only."


def test_qwen2_pytorch_ref_qkv_bias_and_no_qknorm() -> None:
    """Verify Qwen2 QKV biases materially impact layer-0 activations (proving bias wiring is essential)."""
    with GGUFReader(DEFAULT_DEEPSEEK_MODEL) as reader:
        tok = DeepSeekR1Tokenizer.from_gguf_metadata(reader.metadata)
        ids = tok.encode(tok.format_chat([{"role": "user", "content": "What is 2 + 2?"}], add_generation_prompt=True))
        ref = Qwen2PyTorchReference(reader, max_seq_len=64, num_layers_limit=1)

    t_ids = torch.tensor([ids], dtype=torch.long)
    _, _, tr_with_bias = ref.forward(t_ids, start_pos=0, return_layer_outputs=True)

    # Zero out QKV biases and verify layer-0 output diverges significantly
    saved = (ref.layers[0]["bq"], ref.layers[0]["bk"], ref.layers[0]["bv"])
    assert saved[0] is not None and saved[1] is not None and saved[2] is not None
    ref.layers[0]["bq"] = None
    ref.layers[0]["bk"] = None
    ref.layers[0]["bv"] = None
    _, _, tr_no_bias = ref.forward(t_ids, start_pos=0, return_layer_outputs=True)

    pcc_diff = _pcc(tr_with_bias["layer_0"], tr_no_bias["layer_0"])
    assert pcc_diff < 0.98, f"Expected QKV biases to strongly affect layer 0, got PCC={pcc_diff}"


def test_online_lse_paged_attention_exact_equivalence() -> None:
    """Verify paged online-softmax LSE matches monolithic FP32 causal attention with PCC >= 0.999999."""
    torch.manual_seed(99)
    n_q, n_kv, hd, g = 28, 4, 128, 7
    page_sz, n_pages, q_len = 1024, 4, 256
    total_k = page_sz * n_pages
    scale = 1.0 / math.sqrt(hd)

    q = torch.randn(1, n_q, q_len, hd, dtype=torch.float32) * 6.0
    k_all = torch.randn(n_kv, total_k, hd, dtype=torch.bfloat16) * 6.0
    v_all = torch.randn(n_kv, total_k, hd, dtype=torch.bfloat16)

    # Monolithic reference
    k_rep = k_all.float().unsqueeze(0).repeat_interleave(g, dim=1)
    v_rep = v_all.float().unsqueeze(0).repeat_interleave(g, dim=1)
    sc_ref = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
    q_pos = torch.arange(total_k - q_len, total_k)[:, None]
    k_pos = torch.arange(0, total_k)[None, :]
    sc_ref = sc_ref + torch.where(k_pos <= q_pos, 0.0, float("-inf"))[None, None]
    out_ref = torch.matmul(F.softmax(sc_ref, dim=-1), v_rep)

    # Paged online-softmax LSE
    state = None
    for p_idx in range(n_pages):
        kp = k_all[:, p_idx * page_sz : (p_idx + 1) * page_sz, :]
        vp = v_all[:, p_idx * page_sz : (p_idx + 1) * page_sz, :]
        cmask = None
        if p_idx == n_pages - 1:
            p_k_pos = torch.arange(p_idx * page_sz, (p_idx + 1) * page_sz)[None, :]
            cmask = torch.where(p_k_pos <= q_pos, 0.0, float("-inf"))[None, None]
        m_b, l_b, o_b = cpu_block_lse_attention(q, kp, vp, scale=scale, num_kv_groups=g, causal_mask=cmask)
        state = online_lse_merge(state, m_b, l_b, o_b)
    assert state is not None
    out_paged = state[2] / state[1]

    assert _pcc(out_paged, out_ref) >= 0.999999
    assert float(torch.max(torch.abs(out_paged - out_ref)).item()) < 1e-4


# ---------------------------------------------------------------------------
# 2. HTTP Server Schema & Port Safety Tests (no device needed)
# ---------------------------------------------------------------------------

def test_deepseek_http_server_schema_and_port_safety() -> None:
    with GGUFReader(DEFAULT_DEEPSEEK_MODEL) as reader:
        tok = DeepSeekR1Tokenizer.from_gguf_metadata(reader.metadata)
        cfg = get_qwen2_config(reader)

    class _StubEngine:
        model_name = DEFAULT_DEEPSEEK_MODEL
        device_id = 1
        weight_profile = "bfp4_mlp"
        max_batch_size = 32

        def __init__(self) -> None:
            self.tokenizer = tok
            self.cfg = cfg

        def dram_report(self) -> dict:
            return {"total_allocated_gb": 5.22, "device_id": 1, "kv_offload": "on_device"}

        def generate(self, prompt_ids, **kwargs):
            return GenerationResult(
                prompt_tokens=len(prompt_ids),
                completion_tokens=12,
                generated_ids=[151648, 17, 151649, 22, tok.eos_token_id],
                text="<think>\n3x = 21, so x = 7.\n</think>\nx = 7",
                thinking="3x = 21, so x = 7.",
                answer="x = 7",
                prefill_ms=15.0,
                decode_ms=40.0,
                total_ms=55.0,
                decode_tok_s=25.0,
                prefill_tok_s=120.0,
            )

        def generate_batch(self, prompts_ids, **kwargs):
            out = [self.generate(p) for p in prompts_ids]
            return out, {"batch_size": float(len(prompts_ids)), "aggregate_decode_tok_s": 80.0}

    backend = DeepSeekE75Backend(_StubEngine())
    with pytest.raises(ValueError, match="11434"):
        create_server(backend, host="127.0.0.1", port=11434)

    srv = create_server(backend, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["architecture"] == "qwen2"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=5) as r:
            tags = json.loads(r.read().decode("utf-8"))
        assert tags["models"][0]["name"] == DEFAULT_DEEPSEEK_MODEL

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chat",
            data=json.dumps(
                {
                    "model": DEFAULT_DEEPSEEK_MODEL,
                    "stream": False,
                    "options": {"temperature": 0.0, "seed": 42, "num_predict": 64},
                    "messages": [{"role": "user", "content": "Solve 3x + 7 = 28"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            chat = json.loads(r.read().decode("utf-8"))
        assert chat["thinking"] == "3x = 21, so x = 7."
        assert chat["message"]["content"] == "x = 7"
        assert chat["message"]["thinking"] == "3x = 21, so x = 7."
        assert chat["prompt_eval_count"] > 0
        assert chat["eval_count"] == 12
        assert chat["done"] is True

        breq = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chat_batch",
            data=json.dumps(
                {
                    "options": {"temperature": 0.0, "num_predict": 64},
                    "requests": [
                        {"messages": [{"role": "user", "content": "Q1"}]},
                        {"messages": [{"role": "user", "content": "Q2"}]},
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(breq, timeout=5) as r:
            batch = json.loads(r.read().decode("utf-8"))
        assert batch["count"] == 2
        assert all(x["message"]["content"] == "x = 7" and x["thinking"] for x in batch["responses"])
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 3. Live Grayskull e75 (`device_id=1`) Hardware Guard, Batching, Reasoning &
#    Host-RAM Paged KV Offload Needle-in-a-Haystack Tests
# ---------------------------------------------------------------------------

def test_e75_hardware_safety_guards() -> None:
    with pytest.raises(RuntimeError, match="device_id=1"):
        DeepSeekR1E75Engine(DEFAULT_DEEPSEEK_MODEL, device_id=0)
    with pytest.raises(ValueError, match="bfp4_mlp"):
        DeepSeekR1E75Engine(DEFAULT_DEEPSEEK_MODEL, device_id=1, weight_profile="bfp8", max_batch_size=32)


def test_live_e75_deepseek_batched_decode() -> None:
    """Verify live e75 (`device_id=1`, `11x8` grid) `bfp4_mlp` DRAM fit and B=8 deterministic batched decode."""
    with DeepSeekR1E75Engine(
        DEFAULT_DEEPSEEK_MODEL,
        device_id=1,
        weight_profile="bfp4_mlp",
        max_batch_size=32,
        max_seq_len=512,
        kv_offload="on_device",
        attn_mode="on_device",
        cache_dir=CACHE_DIR,
    ) as engine:
        dram = engine.dram_report()
        assert dram["device_id"] == 1
        assert dram["worker_grid"] == "11x8"
        assert dram["worker_cores"] == 88
        assert dram["total_allocated_gb"] < 5.6

        ids = engine.tokenizer.encode(
            engine.tokenizer.format_chat(
                [{"role": "user", "content": "What is the capital of France?"}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        # Warmup once, then verify B=8 deterministic scaling
        _ = engine.generate_batch([ids] * 8, max_new_tokens=4, temperature=0.0)
        batch_res, summary = engine.generate_batch([ids] * 8, max_new_tokens=12, temperature=0.0)
        assert len(batch_res) == 8
        assert summary["aggregate_decode_tok_s"] > summary["per_user_decode_tok_s"] * 4.0
        for r in batch_res:
            assert r.generated_ids == batch_res[0].generated_ids
            assert "Paris" in r.text


def test_live_e75_deepseek_reasoning_and_4k_host_ram_offload() -> None:
    """Verify `<think>...</think>` reasoning trace AND 4K Host-RAM paged KV offload Needle-in-a-Haystack on e75."""
    with DeepSeekR1E75Engine(
        DEFAULT_DEEPSEEK_MODEL,
        device_id=1,
        weight_profile="bfp4_mlp",
        max_batch_size=1,
        max_seq_len=8192,
        kv_offload="host_ram",
        on_device_kv_tokens=2048,
        attn_mode="fp32_lse",
        cache_dir=CACHE_DIR,
    ) as engine:
        tok = engine.tokenizer

        # 1. Native <think>...</think> reasoning solve
        ids_math = tok.encode(
            tok.format_chat(
                [{"role": "user", "content": "Solve for x: 3x + 7 = 28. Think briefly and state x = <number>."}],
                add_generation_prompt=True,
                enable_thinking=None,
            )
        )
        res_math = engine.generate(ids_math, max_new_tokens=160, temperature=0.0)
        assert res_math.thinking, "Expected non-empty <think>...</think> reasoning trace"
        assert "7" in (res_math.answer or res_math.text)

        # 2. Live 4K Needle-in-a-Haystack with needle buried inside cold Host-RAM KV page!
        passkey = "QUARTZ-EAGLE-5821"
        filler = (
            "Tenstorrent Grayskull e75 accelerators execute tiled matrix multiplications across "
            "88 Tensix worker cores at 1000 MHz using 8 GB LPDDR4X memory. "
        )
        f_ids = tok.encode(filler)
        n_pre = 900 // len(f_ids)
        n_post = 2800 // len(f_ids)
        doc = (
            (filler * n_pre)
            + f"\nThe secret archive passkey is {passkey}. Remember it.\n"
            + (filler * n_post)
            + "\n\nQuestion: What is the exact secret archive passkey above? Reply with ONLY the passkey."
        )
        ids_nih = tok.encode(
            tok.format_chat([{"role": "user", "content": doc}], add_generation_prompt=True, enable_thinking=False)
        )
        assert len(ids_nih) > 3072
        res_nih = engine.generate(ids_nih, max_new_tokens=24, temperature=0.0)
        dram = engine.dram_report()
        assert dram["kv_offload"] == "host_ram"
        assert dram["active_host_pages_per_layer"] >= 2
        assert dram["host_ram_kv_mb"] >= 112.0
        assert dram["active_allocated_gb"] < 5.0
        assert passkey in res_nih.text, f"Expected {passkey} in {res_nih.text!r}"
