"""Unit, parity, and HTTP bridge tests for Tenstorrent Grayskull e75 Qwen3 engine.

Run via:
  source ../env.sh
  pytest -v tests/test_e75_qwen3.py
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e75_server import E75InferenceBackend, create_server
from gguf_loader import (
    GGML_TYPE_F16,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    GGUFReader,
    Qwen3PyTorchReference,
    _dequantize_q4_k,
    _dequantize_q6_k,
    _dequantize_q8_0,
    resolve_ollama_model_blob,
)
from qwen3_e75_ttnn import GenerationResult, Qwen3E75Engine

CACHE_DIR = ROOT / ".tt_weight_cache"


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    a_c = af - af.mean()
    b_c = bf - bf.mean()
    return float((torch.dot(a_c, b_c) / (torch.linalg.norm(a_c) * torch.linalg.norm(b_c))).item())


# ---------------------------------------------------------------------------
# 1. GGUF Loader, Dequantizer & Tokenizer Unit Tests (CPU-only, fast)
# ---------------------------------------------------------------------------

def test_resolve_local_ollama_blobs() -> None:
    p06 = resolve_ollama_model_blob("qwen3:0.6b")
    p4b = resolve_ollama_model_blob("qwen3:4b-q4_K_M")
    assert p06.is_file() and p06.stat().st_size > 400_000_000
    assert p4b.is_file() and p4b.stat().st_size > 2_000_000_000


def test_q8_0_dequantizer_exact() -> None:
    # 1 block of 32 elements: scale d = 0.5 (f16), qs = int8(-16..15)
    d_bytes = np.array([0.5], dtype="<f2").tobytes()
    qs = np.arange(-16, 16, dtype=np.int8)
    raw = np.frombuffer(d_bytes + qs.tobytes(), dtype=np.uint8)
    out = _dequantize_q8_0(raw, 32)
    expected = 0.5 * qs.astype(np.float32)
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)


def test_q4_k_dequantizer_matches_scalar_reference() -> None:
    rng = np.random.default_rng(123)
    raw = bytearray(144)
    raw[0:2] = np.array([0.25], dtype="<f2").tobytes()
    raw[2:4] = np.array([0.125], dtype="<f2").tobytes()
    raw[4:16] = rng.integers(0, 256, size=12, dtype=np.uint8).tobytes()
    raw[16:144] = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
    vec = _dequantize_q4_k(np.frombuffer(raw, dtype=np.uint8), 256)

    # Scalar llama.cpp reference
    d = float(np.frombuffer(bytes(raw[0:2]), dtype="<f2")[0])
    dmin = float(np.frombuffer(bytes(raw[2:4]), dtype="<f2")[0])
    scales = list(raw[4:16])
    qs = list(raw[16:144])

    def get_sm(j: int) -> tuple[int, int]:
        if j < 4:
            return scales[j] & 63, scales[j + 4] & 63
        return (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)

    ref = np.zeros(256, dtype=np.float32)
    idx = 0
    for c in range(4):
        sc1, m1 = get_sm(2 * c)
        sc2, m2 = get_sm(2 * c + 1)
        d1, dm1 = d * sc1, dmin * m1
        d2, dm2 = d * sc2, dmin * m2
        for l in range(32):
            ref[idx + l] = d1 * (qs[c * 32 + l] & 0xF) - dm1
        for l in range(32):
            ref[idx + 32 + l] = d2 * (qs[c * 32 + l] >> 4) - dm2
        idx += 64

    np.testing.assert_allclose(vec, ref, rtol=1e-5, atol=1e-5)


def test_q6_k_dequantizer_matches_scalar_reference() -> None:
    rng = np.random.default_rng(456)
    raw = bytearray(210)
    raw[0:128] = rng.integers(0, 256, size=128, dtype=np.uint8).tobytes()
    raw[128:192] = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
    raw[192:208] = rng.integers(-64, 64, size=16, dtype=np.int8).view(np.uint8).tobytes()
    raw[208:210] = np.array([0.05], dtype="<f2").tobytes()
    vec = _dequantize_q6_k(np.frombuffer(raw, dtype=np.uint8), 256)

    ql = list(raw[0:128])
    qh = list(raw[128:192])
    sc = np.frombuffer(bytes(raw[192:208]), dtype=np.int8).astype(np.float32)
    d = float(np.frombuffer(bytes(raw[208:210]), dtype="<f2")[0])
    ref = np.zeros(256, dtype=np.float32)
    for half in range(2):
        ql_h = ql[half * 64 : (half + 1) * 64]
        qh_h = qh[half * 32 : (half + 1) * 32]
        sc_h = sc[half * 8 : (half + 1) * 8]
        base = half * 128
        for l in range(32):
            is_i = l // 16
            q1 = ((ql_h[l] & 0xF) | (((qh_h[l] >> 0) & 3) << 4)) - 32
            q2 = ((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4)) - 32
            q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) - 32
            q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) - 32
            ref[base + l + 0] = d * sc_h[is_i + 0] * q1
            ref[base + l + 32] = d * sc_h[is_i + 2] * q2
            ref[base + l + 64] = d * sc_h[is_i + 4] * q3
            ref[base + l + 96] = d * sc_h[is_i + 6] * q4

    np.testing.assert_allclose(vec, ref, rtol=1e-5, atol=1e-5)


def test_gguf_metadata_and_tokenizer_roundtrip() -> None:
    with GGUFReader("qwen3:4b-q4_K_M") as reader:
        cfg = reader.get_config()
        assert cfg.num_layers == 36
        assert cfg.hidden_size == 2560
        assert cfg.intermediate_size == 9728
        assert cfg.num_attention_heads == 32
        assert cfg.num_kv_heads == 8
        assert cfg.head_dim == 128
        assert cfg.vocab_size == 151936
        assert cfg.tie_word_embeddings is True

        tok = reader.build_tokenizer()
        sample = "<|im_start|>user\nWhat is 2 + 2? (127.0.0.1:11435)<|im_end|>\n<|im_start|>assistant\n"
        ids = tok.encode(sample)
        assert ids[0] == tok.im_start_id
        assert tok.im_end_id in ids
        decoded = tok.decode(ids, skip_special_tokens=False)
        assert decoded == sample


# ---------------------------------------------------------------------------
# 2. HTTP Server Schema & Port Safety Tests (no device needed)
# ---------------------------------------------------------------------------

def test_server_refuses_ollama_port_11434() -> None:
    with GGUFReader("qwen3:0.6b") as reader:
        tok = reader.build_tokenizer()
        cfg = reader.get_config()

    class _StubEngine:
        model_name = "qwen3:4b-q4_K_M"
        device_id = 1
        weight_profile = "bfp8"
        max_batch_size = 32

        def __init__(self) -> None:
            self.tokenizer = tok
            self.cfg = cfg

        def dram_report(self) -> dict:
            return {"total_allocated_gb": 4.13, "device_id": 1}

        def generate(self, prompt_ids, **kwargs):
            return GenerationResult(
                prompt_tokens=len(prompt_ids),
                completion_tokens=2,
                generated_ids=[19, tok.eos_token_id],
                text="4",
                prefill_ms=10.0,
                decode_ms=20.0,
                total_ms=30.0,
                decode_tok_s=50.0,
                prefill_tok_s=100.0,
            )

        def generate_batch(self, prompts_ids, **kwargs):
            out = [self.generate(p) for p in prompts_ids]
            return out, {"batch_size": float(len(prompts_ids)), "aggregate_decode_tok_s": 100.0}

    backend = E75InferenceBackend(_StubEngine())
    with pytest.raises(ValueError, match="11434"):
        create_server(backend, host="127.0.0.1", port=11434)

    srv = create_server(backend, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # /api/tags
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=5) as r:
            tags = json.loads(r.read().decode("utf-8"))
        assert tags["models"][0]["name"] == "qwen3:4b-q4_K_M"

        # /api/chat
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chat",
            data=json.dumps(
                {
                    "model": "qwen3:4b-q4_K_M",
                    "stream": False,
                    "options": {"temperature": 0.0, "seed": 42, "num_predict": 8},
                    "messages": [{"role": "user", "content": "What is 2 + 2?"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            chat = json.loads(r.read().decode("utf-8"))
        assert chat["message"]["content"] == "4"
        assert chat["prompt_eval_count"] > 0
        assert chat["eval_count"] == 2
        assert chat["done"] is True

        # /api/chat_batch
        breq = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/chat_batch",
            data=json.dumps(
                {
                    "options": {"temperature": 0.0, "num_predict": 8},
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
        assert len(batch["responses"]) == 2
        assert all(x["message"]["content"] == "4" for x in batch["responses"])
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 3. Live Grayskull e75 (`device_id=1`) Hardware Parity & Batching Tests
# ---------------------------------------------------------------------------

def test_live_e75_qwen3_06b_parity_and_batched_decode() -> None:
    """Verify live e75 (`device_id=1`, 11x8 grid) layer PCC, token parity, and B=8 batched decode."""
    prompt = "The capital of France is"
    with GGUFReader("qwen3:0.6b") as reader:
        tok = reader.build_tokenizer()
        formatted = tok.format_chat(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(formatted)
        ref = Qwen3PyTorchReference(reader, max_seq_len=128)
        ref_logits_all, _, ref_traces = ref.forward(
            torch.tensor([ids], dtype=torch.long), start_pos=0, return_layer_outputs=True
        )
        ref_last = ref_logits_all[0, -1, :].float()
        ref_gen = ref.generate_greedy(ids, max_new_tokens=10, stop_token_ids=tok.stop_token_ids)

    with Qwen3E75Engine(
        "qwen3:0.6b",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=32,
        max_seq_len=256,
        cache_dir=CACHE_DIR,
    ) as engine:
        dram = engine.dram_report()
        assert dram["device_id"] == 1
        assert dram["worker_grid"] == "11x8"
        assert dram["worker_cores"] == 88
        assert dram["total_allocated_gb"] < 8.0

        tt_logits, tt_traces = engine.prefill(ids, user_id=0, return_layer_outputs=True)
        final_pcc = _pcc(tt_traces["final_norm"], ref_traces["final_norm"])
        logits_pcc = _pcc(tt_logits[0], ref_last)
        assert final_pcc >= 0.95, f"Low final_norm PCC: {final_pcc}"
        assert logits_pcc >= 0.95, f"Low logits PCC: {logits_pcc}"
        assert int(torch.argmax(tt_logits[0]).item()) == int(torch.argmax(ref_last).item())

        # Single-user greedy parity
        res = engine.generate(ids, max_new_tokens=10, temperature=0.0)
        assert "Paris" in res.text
        assert res.generated_ids[:5] == ref_gen[:5]

        # Batched decode (B=8) produces identical deterministic outputs across identical prompts
        batch_res, summary = engine.generate_batch([ids] * 8, max_new_tokens=10, temperature=0.0)
        assert len(batch_res) == 8
        assert summary["aggregate_decode_tok_s"] > summary["per_user_decode_tok_s"] * 4.0
        for r in batch_res:
            assert "Paris" in r.text
            assert r.generated_ids == batch_res[0].generated_ids


def test_live_e75_qwen3_4b_end_to_end_generation() -> None:
    """Verify live `qwen3:4b-q4_K_M` fits in e75 8 GB DRAM and solves technical + math prompts."""
    with Qwen3E75Engine(
        "qwen3:4b-q4_K_M",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=512,
        cache_dir=CACHE_DIR,
    ) as engine:
        dram = engine.dram_report()
        assert dram["device_id"] == 1
        assert dram["worker_grid"] == "11x8"
        assert dram["total_allocated_gb"] < 6.0

        msgs = [
            {
                "role": "user",
                "content": (
                    "Starting a server on 127.0.0.1:11434 fails with 'bind: address already in use'. "
                    "Respond with ONLY ONE token: PORT_ALREADY_BOUND or DNS_RESOLUTION_FAILURE."
                ),
            }
        ]
        formatted = engine.tokenizer.format_chat(msgs, add_generation_prompt=True, enable_thinking=False)
        ids = engine.tokenizer.encode(formatted)
        res = engine.generate(ids, max_new_tokens=16, temperature=0.0)
        assert "PORT_ALREADY_BOUND" in res.text
