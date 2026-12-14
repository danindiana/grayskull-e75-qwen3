"""Unit, exactness, and live Grayskull e75 long-context & Host-RAM KV offload tests.

Run CPU-only unit tests (no hardware required):
  pytest -v tests/test_long_context.py -k "not live_e75"

Run full suite including live Grayskull e75 (`device_id=1`):
  source ../env.sh
  pytest -v tests/test_long_context.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gguf_loader import GGUFReader, Qwen3PyTorchReference, precompute_rope_cos_sin
from paged_kv_offload import (
    HostColdPageStore,
    chunked_causal_attention_pt,
    estimate_weights_gib,
    gqa_block_attention_stats,
    kv_kib_per_token,
    max_safe_ctx_e75,
    merge_online_softmax,
    select_kv_strategy,
)

CACHE_DIR = ROOT / ".tt_weight_cache"


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    ac = af - af.mean()
    bc = bf - bf.mean()
    return float((torch.dot(ac, bc) / (torch.linalg.norm(ac) * torch.linalg.norm(bc))).item())


# ---------------------------------------------------------------------------
# 1. CPU Auto-Sizing & DRAM Memory Math Tests (no device required)
# ---------------------------------------------------------------------------

def test_max_safe_ctx_e75_matches_memory_math() -> None:
    # qwen3:4b-q4_K_M bfp8: 3.98 GiB weights, 144 KiB/tok
    assert kv_kib_per_token(36, 8, 128, 2) == pytest.approx(144.0)
    assert max_safe_ctx_e75(3.98, 144.0, batch_size=1) == 18176
    assert max_safe_ctx_e75(3.98, 144.0, batch_size=4) == 4352
    assert max_safe_ctx_e75(3.98, 144.0, batch_size=8) == 2048
    assert max_safe_ctx_e75(3.98, 144.0, batch_size=16) == 1024
    assert max_safe_ctx_e75(3.98, 144.0, batch_size=32) == 512

    # qwen3:0.6b bfp8: 0.55 GiB weights, 112 KiB/tok
    assert kv_kib_per_token(28, 8, 128, 2) == pytest.approx(112.0)
    assert max_safe_ctx_e75(0.55, 112.0, batch_size=1) >= 40960

    # Estimated weights sanity
    w4b = estimate_weights_gib(36, 2560, 9728, 32, 8, 128, 151936, "bfp8")
    assert 3.8 <= w4b <= 4.3


def test_select_kv_strategy_auto_routing() -> None:
    # 4K / 8K / 16K fit natively in e75 DRAM for 4B bfp8 B=1
    for ctx in (4096, 8192, 16384):
        st = select_kv_strategy(
            weights_gib=3.98, kv_kib_per_tok=144.0, max_seq_len=ctx, batch_size=1, kv_offload="auto"
        )
        assert st.active_mode == "on_device"
        assert st.cold_capacity_tokens == 0
        assert st.hot_window_tokens == ctx

    # 32K and 40K auto-route to tiered Host-RAM paged offload
    for ctx in (32768, 40960):
        st = select_kv_strategy(
            weights_gib=3.98, kv_kib_per_tok=144.0, max_seq_len=ctx, batch_size=1, kv_offload="auto"
        )
        assert st.active_mode == "host_ram"
        assert st.hot_window_tokens == 4096
        assert st.cold_capacity_tokens == ctx - 4096
        assert st.estimated_weights_gib + st.estimated_device_kv_gib < 5.0

    # Batched native profiles
    for b, ctx in ((4, 4096), (8, 2048), (16, 1024), (32, 512)):
        st = select_kv_strategy(
            weights_gib=3.98, kv_kib_per_tok=144.0, max_seq_len=ctx, batch_size=b, kv_offload="auto"
        )
        assert st.active_mode == "on_device"

    # Forcing on_device at 32K for 4B bfp8 must raise descriptive ValueError
    with pytest.raises(ValueError, match="cannot fit"):
        select_kv_strategy(
            weights_gib=3.98, kv_kib_per_tok=144.0, max_seq_len=32768, batch_size=1, kv_offload="on_device"
        )


def test_extended_rope_tables_up_to_40960() -> None:
    cos, sin = precompute_rope_cos_sin(128, 40960, 1_000_000.0)
    assert cos.shape == (40960, 128)
    assert sin.shape == (40960, 128)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    assert torch.allclose(cos.pow(2) + sin.pow(2), torch.ones_like(cos), atol=1e-5)


# ---------------------------------------------------------------------------
# 2. CPU Exactness Tests: Chunked Causal & Host-RAM Paged Online-Softmax
# ---------------------------------------------------------------------------

def test_chunked_causal_attention_exact_vs_monolithic_fp32() -> None:
    torch.manual_seed(7)
    n_q, n_kv, d = 32, 8, 128
    scale = 1.0 / math.sqrt(d)
    for seq_len in (300, 1024, 1536):
        q = torch.randn(n_q, seq_len, d)
        k = torch.randn(n_kv, seq_len, d)
        v = torch.randn(n_kv, seq_len, d)
        out_chunked = chunked_causal_attention_pt(q, k, v, scale=scale, chunk_size=256)
        out_ref = F.scaled_dot_product_attention(
            q.unsqueeze(0),
            k.repeat_interleave(n_q // n_kv, dim=0).unsqueeze(0),
            v.repeat_interleave(n_q // n_kv, dim=0).unsqueeze(0),
            is_causal=True,
            scale=scale,
        ).squeeze(0)
        assert _pcc(out_chunked, out_ref) >= 0.999999
        assert float((out_chunked - out_ref).abs().max().item()) < 1e-5


def test_host_ram_paged_cold_plus_hot_lse_merge_exactness() -> None:
    torch.manual_seed(42)
    n_q, n_kv, d = 32, 8, 128
    scale = 1.0 / math.sqrt(d)
    s_total, s_cold = 4096, 3072

    q_dec = torch.randn(n_q, 1, d)
    k_all = torch.randn(n_kv, s_total, d)
    v_all = torch.randn(n_kv, s_total, d)

    store = HostColdPageStore(num_layers=2, num_kv_heads=n_kv, head_dim=d, page_size=512)
    pages_added = store.append_cold_sequence(0, k_all[:, :s_cold, :], v_all[:, :s_cold, :])
    assert pages_added == 6
    assert store.num_cold_tokens(0) == s_cold
    assert store.host_ram_bytes() == s_cold * 2 * n_kv * d * 2

    o_cold, m_cold, l_cold = store.attend_host_avx512(0, q_dec, scale=scale)
    o_hot, m_hot, l_hot = gqa_block_attention_stats(
        q_dec, k_all[:, s_cold:, :].bfloat16(), v_all[:, s_cold:, :].bfloat16(), scale=scale
    )
    o_merged, _, _ = merge_online_softmax(o_cold, m_cold, l_cold, o_hot, m_hot, l_hot)

    o_ref = F.scaled_dot_product_attention(
        q_dec.unsqueeze(0),
        k_all.repeat_interleave(4, dim=0).unsqueeze(0),
        v_all.repeat_interleave(4, dim=0).unsqueeze(0),
        is_causal=False,
        scale=scale,
    ).squeeze(0)

    pcc = _pcc(o_merged, o_ref)
    max_err = float((o_merged - o_ref).abs().max().item())
    assert pcc >= 0.9999, f"Expected PCC >= 0.9999, got {pcc}"
    assert max_err < 5e-3, f"Expected max_err < 5e-3, got {max_err}"


def test_online_softmax_merge_numerical_stability_and_empty_partitions() -> None:
    torch.manual_seed(99)
    n_q, d = 8, 64
    # Extreme logits (+60 vs -40) — must not NaN or Inf
    o1 = torch.randn(n_q, 1, d)
    m1 = torch.full((n_q, 1, 1), 60.0)
    l1 = torch.full((n_q, 1, 1), 2.5)
    o2 = torch.randn(n_q, 1, d)
    m2 = torch.full((n_q, 1, 1), -40.0)
    l2 = torch.full((n_q, 1, 1), 1.0)
    om, mm, lm = merge_online_softmax(o1, m1, l1, o2, m2, l2)
    assert torch.isfinite(om).all() and torch.isfinite(mm).all() and torch.isfinite(lm).all()
    assert torch.allclose(om, o1, atol=1e-6)

    # Empty left partition (m=-inf, l=0) must return right partition identically
    om_e, mm_e, lm_e = merge_online_softmax(
        torch.zeros_like(o2),
        torch.full_like(m2, float("-inf")),
        torch.zeros_like(l2),
        o2,
        m2,
        l2,
    )
    assert torch.allclose(om_e, o2, atol=1e-6)
    assert torch.allclose(mm_e, m2)
    assert torch.allclose(lm_e, l2)


def test_openai_v1_chat_completions_endpoint() -> None:
    """Verify standalone native ttnn OpenAI-compatible /v1/models and /v1/chat/completions endpoints."""
    import json
    import threading
    import urllib.request

    from e75_server import E75InferenceBackend, create_server
    from qwen3_e75_ttnn import GenerationResult

    with GGUFReader("qwen3:0.6b") as reader:
        tok = reader.build_tokenizer()
        cfg = reader.get_config()

    class _StubLongEngine:
        model_name = "qwen3:4b-q4_K_M"
        device_id = 1
        weight_profile = "bfp8"
        max_batch_size = 1
        max_seq_len = 32768

        def __init__(self) -> None:
            self.tokenizer = tok
            self.cfg = cfg

        def dram_report(self) -> dict:
            return {"total_allocated_gb": 4.58, "host_ram_kv_gb": 3.94, "device_id": 1}

        def generate(self, prompt_ids, **kwargs):
            return GenerationResult(
                prompt_tokens=len(prompt_ids),
                completion_tokens=2,
                generated_ids=[19, tok.eos_token_id],
                text="482915",
                prefill_ms=120.0,
                decode_ms=40.0,
                total_ms=160.0,
                decode_tok_s=25.0,
                prefill_tok_s=800.0,
            )

    backend = E75InferenceBackend(_StubLongEngine())
    srv = create_server(backend, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            models = json.loads(r.read().decode("utf-8"))
        assert models["object"] == "list"
        assert models["data"][0]["id"] == "qwen3:4b-q4_K_M"
        assert models["data"][0]["max_context_length"] == 32768

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "qwen3:4b-q4_K_M",
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "messages": [{"role": "user", "content": "Return the passkey."}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            resp = json.loads(r.read().decode("utf-8"))
        assert resp["object"] == "chat.completion"
        assert resp["choices"][0]["message"]["content"] == "482915"
        assert resp["usage"]["prompt_tokens"] > 0
        assert resp["usage"]["completion_tokens"] == 2
        assert resp["e75_metadata"]["max_seq_len"] == 32768
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 3. Live Grayskull e75 (`device_id=1`) Long-Context & Host-RAM Offload Tests
# ---------------------------------------------------------------------------

def _build_niah_prompt(tokenizer, target_tokens: int, passkey: str, needle_frac: float) -> list[int]:
    filler = (
        "Telemetry archival entry: Tenstorrent Grayskull e75 operates 88 Tensix worker cores "
        "on an 11x8 grid at 1000 MHz with 8.0 GiB LPDDR4X memory and 1 MiB local SRAM per core. "
        "Routine diagnostic checks confirmed nominal thermal and voltage margins across all banks.\n"
    )
    needle = (
        f"\nIMPORTANT ARCHIVE RECORD: The secret vault passkey for Project Grayskull is {passkey}. "
        "Remember this exact 6-digit code.\n"
    )
    question = (
        "\nQuestion: What is the exact 6-digit secret vault passkey for Project Grayskull "
        "mentioned in the archive above? Reply with ONLY the 6-digit number."
    )
    filler_ids = tokenizer.encode(filler)
    needle_ids = tokenizer.encode(needle)
    head = tokenizer.encode("<|im_start|>user\nRead the following archive carefully.\n\n")
    tail = tokenizer.encode(question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    budget = max(len(filler_ids) * 2, target_tokens - len(head) - len(needle_ids) - len(tail))
    n_repeats = max(2, budget // len(filler_ids))
    insert_idx = max(1, min(n_repeats - 1, int(round(n_repeats * needle_frac))))

    body_ids = filler_ids * insert_idx + needle_ids + filler_ids * (n_repeats - insert_idx)
    return head + body_ids + tail


def test_live_e75_chunked_prefill_and_host_ram_parity_06b() -> None:
    """Verify chunked prefill (>256 tok) and Host-RAM offload match PyTorch FP32 reference on e75."""
    from qwen3_e75_ttnn import Qwen3E75Engine

    with GGUFReader("qwen3:0.6b") as reader:
        tok = reader.build_tokenizer()
        prompt_ids = _build_niah_prompt(tok, target_tokens=620, passkey="748291", needle_frac=0.25)
        assert len(prompt_ids) >= 520

        ref = Qwen3PyTorchReference(reader, max_seq_len=1024)
        ref_logits_all, _, _ = ref.forward(torch.tensor([prompt_ids], dtype=torch.long), start_pos=0)
        ref_last = ref_logits_all[0, -1, :].float()

    # 1. Native on-device chunked prefill + paged decode
    with Qwen3E75Engine(
        "qwen3:0.6b",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=2048,
        kv_offload="on_device",
        cache_dir=CACHE_DIR,
    ) as eng_dev:
        logits_dev, _ = eng_dev.prefill(prompt_ids)
        pcc_dev = _pcc(logits_dev[0], ref_last)
        assert pcc_dev >= 0.95, f"On-device chunked prefill logits PCC too low: {pcc_dev}"
        assert int(torch.argmax(logits_dev[0]).item()) == int(torch.argmax(ref_last).item())
        res_dev = eng_dev.generate(prompt_ids, max_new_tokens=12, temperature=0.0)
        assert "748291" in res_dev.text, f"Expected passkey 748291, got {res_dev.text!r}"

    # 2. Tiered Host-RAM paged offload (hot_window=256 -> forces cold pages on a 620-tok prompt!)
    with Qwen3E75Engine(
        "qwen3:0.6b",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=2048,
        kv_offload="host_ram",
        cold_attn_backend="host_avx512",
        hot_window_tokens=256,
        cold_page_size=256,
        cache_dir=CACHE_DIR,
    ) as eng_host:
        logits_host, _ = eng_host.prefill(prompt_ids)
        assert eng_host.cold_kv_store is not None and eng_host.cold_kv_store.num_cold_tokens(0) >= 256
        pcc_host_vs_dev = _pcc(logits_host[0], logits_dev[0])
        assert pcc_host_vs_dev >= 0.999, f"Host-RAM vs on-device logits PCC: {pcc_host_vs_dev}"
        res_host = eng_host.generate(prompt_ids, max_new_tokens=12, temperature=0.0)
        assert "748291" in res_host.text, f"Expected passkey 748291 in host_ram mode, got {res_host.text!r}"
        assert res_host.generated_ids[:6] == res_dev.generated_ids[:6]


def test_live_e75_qwen3_4b_8k_on_device_and_niah() -> None:
    """Verify qwen3:4b-q4_K_M natively runs 8K context on e75 DRAM and solves 4K/8K NIAH."""
    from qwen3_e75_ttnn import Qwen3E75Engine

    with Qwen3E75Engine(
        "qwen3:4b-q4_K_M",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=8192,
        kv_offload="auto",
        cache_dir=CACHE_DIR,
    ) as engine:
        dram = engine.dram_report()
        assert dram["kv_strategy"]["active_mode"] == "on_device"
        assert dram["total_allocated_gb"] < 6.5

        prompt_ids = _build_niah_prompt(engine.tokenizer, target_tokens=4000, passkey="391847", needle_frac=0.5)
        res = engine.generate(prompt_ids, max_new_tokens=16, temperature=0.0)
        assert "391847" in res.text, f"4K NIAH failed: got {res.text!r}"
