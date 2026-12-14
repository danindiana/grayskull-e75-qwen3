"""Long-Context Chunked Prefill & Tiered Host-RAM KV Offload Benchmark Suite
for Tenstorrent Grayskull `e75` (`device_id=1`, `8.0 GB` DRAM + `61.95 GB` Host RAM).

Measures & records to `results/e75_long_context_benchmark.json`:
  1. Mathematical parity (`PCC` & `max_abs_err`) of chunked prefill + Host-RAM paged
     online-softmax attention vs monolithic PyTorch FP32 reference (both CPU & live `e75`).
  2. Cold-page decode backend shootout on live `e75` (`qwen3:4b-q4_K_M`, `bfp8`):
       - `host_avx512` (AVX-512 Host DDR5 RAM cold attention + exact FP32 LSE merge)
       - `pcie_stream` (streaming cold pages across PCIe Gen3 x4 onto `e75`)
     at `ctx = 8,192` and `ctx = 32,768`.
  3. Context-length scaling sweep (`ctx in {1024, 4096, 8192, 16384, 32768, 40960}`)
     on live `e75` (`qwen3:4b-q4_K_M`, `bfp8`) measuring prefill tok/s, decode ms/tok &
     tok/s, `e75` DRAM footprint, Host RAM KV footprint, and `tt-smi` loaded power,
     plus native batched `B=4, ctx=4096` verification.
  4. Live Needle-in-a-Haystack exact 6-digit passkey retrieval on `qwen3:4b-q4_K_M`
     on `e75` across `ctx in {2048, 4096, 8192, 16384, 32768}` x `{start, middle, end}`.
  5. Generates 300 DPI empirical diagrams:
       - `diagrams/long_context_scaling.png`
       - `diagrams/long_context_memory_and_niah.png`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from benchmark_e75_qwen3 import PowerMonitor, pearson_pcc
from gguf_loader import GGUFReader, Qwen3PyTorchReference
from paged_kv_offload import (
    HostColdPageStore,
    chunked_causal_attention_pt,
    gqa_block_attention_stats,
    kv_kib_per_token,
    max_safe_ctx_e75,
    merge_online_softmax,
    select_kv_strategy,
)

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".tt_weight_cache"
RESULTS_PATH = ROOT / "results" / "e75_qwen3_long_context_benchmark.json"
DIAG_DIR = ROOT / "diagrams"


# ---------------------------------------------------------------------------
# Helpers: NIAH Prompt Builder
# ---------------------------------------------------------------------------

FILLER_SENTENCES = [
    "Telemetry archive log: Grayskull e75 operates 88 Tensix worker cores on an 11x8 grid at 1000 MHz with 8.0 GiB LPDDR4X memory.",
    "Thermal verification check: board power remained within nominal envelope while host DDR5 bandwidth serviced cold KV page reads.",
    "Kernel dispatch notice: tile-aligned 32x32 matrix blocks preserve deterministic numerical parity across chunked prefill stages.",
    "System calibration note: RoPE rotary embeddings scaled cleanly with base frequency 1000000 across extended sequence offsets.",
    "Storage audit entry: persistent bfloat16 KV blocks avoid data-type conversion nondeterminism on Grayskull hardware.",
    "Diagnostics summary: PCIe Gen3 x4 link stability passed continuous DMA stress validation without corrected errors.",
]


def build_niah_prompt_ids(
    tokenizer: Any,
    target_tokens: int,
    passkey: str,
    needle_frac: float,
) -> List[int]:
    """Construct a prompt of approximately `target_tokens` containing a 6-digit passkey at `needle_frac`."""
    filler_block = "\n".join(FILLER_SENTENCES) + "\n"
    needle = (
        f"\nIMPORTANT ARCHIVE RECORD: The secret vault passkey for Project Grayskull is {passkey}. "
        "Remember this exact 6-digit code.\n"
    )
    question = (
        "\nQuestion: What is the exact 6-digit secret vault passkey for Project Grayskull "
        "mentioned in the archive above? Reply with ONLY the 6-digit number."
    )
    head = tokenizer.encode("<|im_start|>user\nRead the following technical archive carefully.\n\n")
    filler_ids = tokenizer.encode(filler_block)
    needle_ids = tokenizer.encode(needle)
    tail = tokenizer.encode(question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # Leave room for 24 decode tokens so prompt + completion fits within target_tokens!
    budget = max(len(filler_ids) * 2, (target_tokens - 32) - len(head) - len(needle_ids) - len(tail))
    n_repeats = max(2, budget // len(filler_ids))
    insert_idx = max(1, min(n_repeats - 1, int(round(n_repeats * needle_frac))))

    body = filler_ids * insert_idx + needle_ids + filler_ids * (n_repeats - insert_idx)
    out_ids = head + body + tail
    if len(out_ids) + 24 > target_tokens:
        raise ValueError(f"NIAH prompt too long ({len(out_ids)}) for target_tokens={target_tokens}")
    return out_ids


def build_synthetic_prompt_ids(tokenizer: Any, exact_tokens: int) -> List[int]:
    """Build a realistic prompt of exact length `exact_tokens` for throughput scaling."""
    filler_block = "\n".join(FILLER_SENTENCES) + "\n"
    head = tokenizer.encode("<|im_start|>user\nSummarize the hardware telemetry below.\n\n")
    filler_ids = tokenizer.encode(filler_block)
    tail = tokenizer.encode("\nProvide a one-sentence summary.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    need = max(1, exact_tokens - len(head) - len(tail))
    reps = math.ceil(need / len(filler_ids))
    body = (filler_ids * reps)[:need]
    return head + body + tail


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Parity (CPU Reference + Live e75)
# ---------------------------------------------------------------------------

def run_parity_checks() -> Dict[str, Any]:
    from qwen3_e75_ttnn import Qwen3E75Engine

    out: Dict[str, Any] = {}

    # 1a. CPU FP32 chunked causal vs monolithic SDPA
    torch.manual_seed(7)
    n_q, n_kv, d, s_len = 32, 8, 128, 1050
    scale = 1.0 / math.sqrt(d)
    q = torch.randn(n_q, s_len, d)
    k = torch.randn(n_kv, s_len, d)
    v = torch.randn(n_kv, s_len, d)
    out_chunked = chunked_causal_attention_pt(q, k, v, scale=scale, chunk_size=256)
    out_ref = F.scaled_dot_product_attention(
        q.unsqueeze(0),
        k.repeat_interleave(4, dim=0).unsqueeze(0),
        v.repeat_interleave(4, dim=0).unsqueeze(0),
        is_causal=True,
        scale=scale,
    ).squeeze(0)
    out["cpu_chunked_fp32_vs_monolithic"] = {
        "seq_len": s_len,
        "chunk_size": 256,
        "pcc": round(pearson_pcc(out_chunked, out_ref), 7),
        "max_abs_err": float(f"{(out_chunked - out_ref).abs().max().item():.3e}"),
    }

    # 1b. CPU hybrid HostColdPageStore (bf16 paged) + hot LSE merge vs monolithic FP32
    torch.manual_seed(42)
    s_tot, s_cold = 4096, 3072
    q_dec = torch.randn(n_q, 1, d)
    k_all = torch.randn(n_kv, s_tot, d)
    v_all = torch.randn(n_kv, s_tot, d)
    store = HostColdPageStore(num_layers=1, num_kv_heads=n_kv, head_dim=d, page_size=512)
    store.append_cold_sequence(0, k_all[:, :s_cold, :], v_all[:, :s_cold, :])
    o_cold, m_cold, l_cold = store.attend_host_avx512(0, q_dec, scale=scale)
    o_hot, m_hot, l_hot = gqa_block_attention_stats(
        q_dec, k_all[:, s_cold:, :].bfloat16(), v_all[:, s_cold:, :].bfloat16(), scale=scale
    )
    o_merged, _, _ = merge_online_softmax(o_cold, m_cold, l_cold, o_hot, m_hot, l_hot)
    o_mono = F.scaled_dot_product_attention(
        q_dec.unsqueeze(0),
        k_all.repeat_interleave(4, dim=0).unsqueeze(0),
        v_all.repeat_interleave(4, dim=0).unsqueeze(0),
        is_causal=False,
        scale=scale,
    ).squeeze(0)
    out["cpu_hybrid_host_ram_lse_vs_monolithic_fp32"] = {
        "total_tokens": s_tot,
        "cold_tokens": s_cold,
        "hot_tokens": s_tot - s_cold,
        "page_size": 512,
        "pcc": round(pearson_pcc(o_merged, o_mono), 7),
        "max_abs_err": float(f"{(o_merged - o_mono).abs().max().item():.3e}"),
    }

    # 1c. Live e75 parity on qwen3:0.6b (S=600 > 256 -> exercises chunked prefill + host_ram offload!)
    print("[parity] Running live e75 qwen3:0.6b chunked prefill & host_ram parity vs PyTorch FP32...")
    with GGUFReader("qwen3:0.6b") as reader:
        tok = reader.build_tokenizer()
        prompt_ids = build_niah_prompt_ids(tok, target_tokens=620, passkey="748291", needle_frac=0.25)
        ref = Qwen3PyTorchReference(reader, max_seq_len=1024)
        ref_logits_all, _, _ = ref.forward(torch.tensor([prompt_ids], dtype=torch.long), start_pos=0)
        ref_last = ref_logits_all[0, -1, :].float()
        del ref
        gc.collect()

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
        res_dev = eng_dev.generate(prompt_ids, max_new_tokens=10, temperature=0.0)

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
        cold_toks = eng_host.cold_kv_store.num_cold_tokens(0) if eng_host.cold_kv_store else 0
        res_host = eng_host.generate(prompt_ids, max_new_tokens=10, temperature=0.0)

    out["live_e75_06b_chunked_vs_fp32_ref"] = {
        "prompt_tokens": len(prompt_ids),
        "logits_pcc": round(pearson_pcc(logits_dev[0], ref_last), 6),
        "max_abs_err": round(float((logits_dev[0] - ref_last).abs().max().item()), 4),
        "top1_match": int(torch.argmax(logits_dev[0]).item()) == int(torch.argmax(ref_last).item()),
        "generated_text": res_dev.text,
        "passkey_exact_match": "748291" in res_dev.text,
    }
    out["live_e75_06b_host_ram_vs_on_device"] = {
        "prompt_tokens": len(prompt_ids),
        "cold_tokens": cold_toks,
        "hot_tokens": len(prompt_ids) - cold_toks,
        "logits_pcc": round(pearson_pcc(logits_host[0], logits_dev[0]), 6),
        "max_abs_err": round(float((logits_host[0] - logits_dev[0]).abs().max().item()), 4),
        "greedy_token_match": res_host.generated_ids[:6] == res_dev.generated_ids[:6],
        "generated_text": res_host.text,
        "passkey_exact_match": "748291" in res_host.text,
    }
    # 1d. Live e75 parity on qwen3:4b-q4_K_M (S=320 > 256 -> chunked prefill + host_ram offload vs PyTorch FP32!)
    print("[parity] Running live e75 qwen3:4b-q4_K_M chunked prefill & host_ram parity vs PyTorch FP32...")
    with GGUFReader("qwen3:4b-q4_K_M") as reader:
        tok4 = reader.build_tokenizer()
        prompt4 = build_niah_prompt_ids(tok4, target_tokens=512, passkey="583920", needle_frac=0.25)
        ref4 = Qwen3PyTorchReference(reader, max_seq_len=512)
        ref4_logits_all, _, _ = ref4.forward(torch.tensor([prompt4], dtype=torch.long), start_pos=0)
        ref4_last = ref4_logits_all[0, -1, :].float()
        del ref4
        gc.collect()

    with Qwen3E75Engine(
        "qwen3:4b-q4_K_M",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=1024,
        kv_offload="on_device",
        cache_dir=CACHE_DIR,
    ) as eng4_dev:
        logits4_dev, _ = eng4_dev.prefill(prompt4)
        res4_dev = eng4_dev.generate(prompt4, max_new_tokens=10, temperature=0.0)

    with Qwen3E75Engine(
        "qwen3:4b-q4_K_M",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=1024,
        kv_offload="host_ram",
        cold_attn_backend="host_avx512",
        hot_window_tokens=256,
        cold_page_size=256,
        cache_dir=CACHE_DIR,
    ) as eng4_host:
        logits4_host, _ = eng4_host.prefill(prompt4)
        cold4 = eng4_host.cold_kv_store.num_cold_tokens(0) if eng4_host.cold_kv_store else 0
        res4_host = eng4_host.generate(prompt4, max_new_tokens=10, temperature=0.0)

    out["live_e75_4b_chunked_vs_fp32_ref"] = {
        "prompt_tokens": len(prompt4),
        "logits_pcc": round(pearson_pcc(logits4_dev[0], ref4_last), 6),
        "max_abs_err": round(float((logits4_dev[0] - ref4_last).abs().max().item()), 4),
        "top1_match": int(torch.argmax(logits4_dev[0]).item()) == int(torch.argmax(ref4_last).item()),
        "generated_text": res4_dev.text,
        "passkey_exact_match": "583920" in res4_dev.text,
    }
    out["live_e75_4b_host_ram_vs_on_device"] = {
        "prompt_tokens": len(prompt4),
        "cold_tokens": cold4,
        "hot_tokens": len(prompt4) - cold4,
        "logits_pcc": round(pearson_pcc(logits4_host[0], logits4_dev[0]), 6),
        "max_abs_err": round(float((logits4_host[0] - logits4_dev[0]).abs().max().item()), 4),
        "greedy_token_match": res4_host.generated_ids[:6] == res4_dev.generated_ids[:6],
        "generated_text": res4_host.text,
        "passkey_exact_match": "583920" in res4_host.text,
    }
    print("[parity] Results:", json.dumps(out, indent=2))
    return out


# ---------------------------------------------------------------------------
# 2. Cold-Page Decode Backend Shootout: host_avx512 vs pcie_stream on e75
# ---------------------------------------------------------------------------

def run_cold_backend_shootout() -> Dict[str, Any]:
    """Empirically benchmark BOTH cold-page decode paths on live e75 (qwen3:4b-q4_K_M bfp8)."""
    from qwen3_e75_ttnn import Qwen3E75Engine

    print("\n[shootout] Benchmarking host_avx512 vs pcie_stream cold-page decode on live e75 (4B bfp8)...")
    results: Dict[str, Any] = {}

    with Qwen3E75Engine(
        "qwen3:4b-q4_K_M",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=32768,
        kv_offload="host_ram",
        cold_attn_backend="host_avx512",
        hot_window_tokens=4096,
        cold_page_size=512,
        cache_dir=CACHE_DIR,
    ) as engine:
        for ctx, n_steps_avx, n_steps_pcie in ((8192, 6, 4), (32768, 6, 2)):
            prompt_ids = build_synthetic_prompt_ids(engine.tokenizer, ctx - 16)
            print(f"  [shootout] Prefilling ctx={len(prompt_ids)} tokens (hot=4096, cold={len(prompt_ids)-4096})...")
            t_pre0 = time.perf_counter()
            first_logits, _ = engine.prefill(prompt_ids)
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
            first_tok = int(torch.argmax(first_logits[0]).item())
            cold_toks = engine.cold_kv_store.num_cold_tokens(0) if engine.cold_kv_store else 0
            host_gb = engine.cold_kv_store.host_ram_gb() if engine.cold_kv_store else 0.0

            # Warmup & measure host_avx512 (without mutating KV state across backends: use same cur_pos for 1-step parity!)
            from paged_kv_offload import KVStrategy
            base_st = engine.kv_strategy

            def _set_backend(b: str) -> None:
                engine.kv_strategy = KVStrategy(
                    **{**base_st.__dict__, "cold_attn_backend": b}
                )

            pos = len(prompt_ids)
            # 1-step parity between host_avx512 and pcie_stream at exact same position!
            _set_backend("host_avx512")
            logits_avx, _ = engine.decode_step([first_tok], cur_pos=pos)
            # Re-evaluate exact same cur_pos with pcie_stream (update_cache overwrites same slot idempotently!)
            _set_backend("pcie_stream")
            logits_pcie, _ = engine.decode_step([first_tok], cur_pos=pos)

            backend_pcc = pearson_pcc(logits_avx[0], logits_pcie[0])
            backend_max_err = float((logits_avx[0] - logits_pcie[0]).abs().max().item())
            top1_agree = int(torch.argmax(logits_avx[0]).item()) == int(torch.argmax(logits_pcie[0]).item())

            # Timed decode steps: host_avx512
            _set_backend("host_avx512")
            tok = int(torch.argmax(logits_avx[0]).item())
            t0 = time.perf_counter()
            for s_i in range(n_steps_avx):
                lg, _ = engine.decode_step([tok], cur_pos=pos + 1 + s_i)
                tok = int(torch.argmax(lg[0]).item())
            dt_avx_ms = (time.perf_counter() - t0) * 1000.0 / n_steps_avx

            # Timed decode steps: pcie_stream
            _set_backend("pcie_stream")
            t0 = time.perf_counter()
            for s_i in range(n_steps_pcie):
                lg, _ = engine.decode_step([tok], cur_pos=pos + 1 + n_steps_avx + s_i)
                tok = int(torch.argmax(lg[0]).item())
            dt_pcie_ms = (time.perf_counter() - t0) * 1000.0 / n_steps_pcie

            _set_backend("host_avx512")
            speedup = dt_pcie_ms / max(dt_avx_ms, 1e-6)
            entry = {
                "ctx_target": ctx,
                "prompt_tokens": len(prompt_ids),
                "cold_tokens": cold_toks,
                "hot_tokens": len(prompt_ids) - cold_toks,
                "host_ram_kv_gb": round(host_gb, 3),
                "prefill_ms": round(prefill_ms, 1),
                "host_avx512_ms_per_tok": round(dt_avx_ms, 2),
                "host_avx512_tok_s": round(1000.0 / dt_avx_ms, 3),
                "pcie_stream_ms_per_tok": round(dt_pcie_ms, 2),
                "pcie_stream_tok_s": round(1000.0 / dt_pcie_ms, 3),
                "avx512_speedup_over_pcie_stream": round(speedup, 2),
                "backend_logits_pcc": round(backend_pcc, 6),
                "backend_max_abs_err": round(backend_max_err, 4),
                "backend_top1_agree": top1_agree,
                "winner": "host_avx512" if dt_avx_ms < dt_pcie_ms else "pcie_stream",
            }
            results[f"ctx_{ctx}"] = entry
            print(
                f"  [shootout ctx={ctx}] host_avx512={dt_avx_ms:.1f} ms/tok ({1000/dt_avx_ms:.2f} tok/s) vs "
                f"pcie_stream={dt_pcie_ms:.1f} ms/tok ({1000/dt_pcie_ms:.2f} tok/s) | "
                f"speedup={speedup:.2f}x | PCC={backend_pcc:.5f} | top1_agree={top1_agree}"
            )
    return results


# ---------------------------------------------------------------------------
# 3. Context-Length Scaling Sweep + NIAH (qwen3:4b-q4_K_M bfp8 on e75)
# ---------------------------------------------------------------------------

def run_scaling_and_niah() -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    from qwen3_e75_ttnn import Qwen3E75Engine

    scaling: Dict[str, Any] = {}
    niah_results: List[Dict[str, Any]] = []
    batched_4k: Dict[str, Any] = {}

    # Deterministic unique passkeys per (ctx, depth)
    passkey_table = {
        (2048, "start"): "482915",
        (2048, "middle"): "739104",
        (2048, "end"): "518426",
        (4096, "start"): "904271",
        (4096, "middle"): "391847",
        (4096, "end"): "625038",
        (8192, "start"): "274961",
        (8192, "middle"): "840519",
        (8192, "end"): "163827",
        (16384, "start"): "619384",
        (16384, "middle"): "407295",
        (16384, "end"): "852173",
        (32768, "start"): "538912",
        (32768, "middle"): "294608",
        (32768, "end"): "716459",
    }
    depth_fracs = [("start", 0.10), ("middle", 0.50), ("end", 0.90)]

    # --- Phase A: Native On-Device e75 Engine (max_seq_len = 16384) ---
    print("\n[scaling] Opening native on-device e75 engine (qwen3:4b-q4_K_M, bfp8, max_seq_len=16384)...")
    with Qwen3E75Engine(
        "qwen3:4b-q4_K_M",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=16384,
        kv_offload="auto",
        cache_dir=CACHE_DIR,
    ) as eng16:
        dram16 = eng16.dram_report()
        print("[scaling] 16K on-device DRAM report:", json.dumps(dram16, indent=2))
        # Warmup kernels once
        warm_ids = build_synthetic_prompt_ids(eng16.tokenizer, 300)
        _ = eng16.generate(warm_ids, max_new_tokens=3, temperature=0.0)

        # Compute exact per-ctx DRAM numbers (weights are identical; KV scales linearly at 144 KiB/tok)
        weights_mb = (
            dram16["breakdown_mb"]["attention_weights"]
            + dram16["breakdown_mb"]["mlp_weights"]
            + dram16["breakdown_mb"]["lm_head_weights"]
            + dram16["breakdown_mb"]["norm_and_rope"]
        )
        kv_kib = kv_kib_per_token(eng16.cfg.num_layers, eng16.cfg.num_kv_heads, eng16.cfg.head_dim, 2)

        for ctx in (1024, 2048, 4096, 8192, 16384):
            prompt_ids = build_synthetic_prompt_ids(eng16.tokenizer, ctx - 24)
            pmon = PowerMonitor(interval_s=0.4)
            pmon.start()
            res = eng16.generate(prompt_ids, max_new_tokens=16, temperature=0.0)
            pwr = pmon.stop()

            dec_steps = max(1, res.completion_tokens - 1)
            dec_ms_tok = res.decode_ms / dec_steps if res.decode_ms > 0 else 0.0
            # Exact e75 DRAM for a dedicated engine allocated at `max_seq_len = ctx` (+ 36 MB tail buffer)
            dedicated_kv_gb = (ctx * kv_kib / 1024.0 + 36.0) / 1024.0
            dedicated_tot_gb = weights_mb / 1024.0 + dedicated_kv_gb
            scaling[f"ctx_{ctx}"] = {
                "ctx_target": ctx,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "mode": "on_device",
                "cold_backend": "none",
                "prefill_ms": round(res.prefill_ms, 1),
                "prefill_tok_s": round(res.prefill_tok_s, 2),
                "decode_ms_per_tok": round(dec_ms_tok, 2),
                "decode_tok_s": round(res.decode_tok_s, 3),
                "e75_dram_gb_dedicated": round(dedicated_tot_gb, 3),
                "e75_dram_gb_active_engine": dram16["total_allocated_gb"],
                "e75_kv_gb_dedicated": round(dedicated_kv_gb, 3),
                "e75_headroom_gb_dedicated": round(8.0 - dedicated_tot_gb, 3),
                "host_ram_kv_gb": 0.0,
                "telemetry": pwr,
            }
            print(
                f"  [on_device ctx={ctx:5d}] prefill={res.prefill_tok_s:6.1f} tok/s ({res.prefill_ms:7.1f} ms) | "
                f"decode={res.decode_tok_s:5.2f} tok/s ({dec_ms_tok:6.1f} ms/tok) | "
                f"e75 DRAM={dedicated_tot_gb:.2f} GB | P={pwr.get('mean_power_w', 0):.1f} W"
            )

        # Live NIAH across 2K, 4K, 8K, 16K x {start, middle, end}
        print("\n[niah] Running live Needle-in-a-Haystack on e75 (qwen3:4b-q4_K_M, bfp8) for 2K..16K...")
        for ctx in (2048, 4096, 8192, 16384):
            for depth_name, frac in depth_fracs:
                pk = passkey_table[(ctx, depth_name)]
                p_ids = build_niah_prompt_ids(eng16.tokenizer, ctx, pk, frac)
                res = eng16.generate(p_ids, max_new_tokens=16, temperature=0.0)
                hit = pk in res.text
                rec = {
                    "ctx": ctx,
                    "mode": "on_device",
                    "depth": depth_name,
                    "needle_frac": frac,
                    "prompt_tokens": res.prompt_tokens,
                    "expected_passkey": pk,
                    "response_text": res.text.strip(),
                    "exact_match": hit,
                    "prefill_ms": round(res.prefill_ms, 1),
                    "prefill_tok_s": round(res.prefill_tok_s, 1),
                    "decode_tok_s": round(res.decode_tok_s, 2),
                }
                niah_results.append(rec)
                print(
                    f"  [NIAH ctx={ctx:5d} {depth_name:6s}] expected={pk} got={res.text.strip()!r:14s} "
                    f"-> {'PASS' if hit else 'FAIL'} ({res.prefill_tok_s:.0f} prefill tok/s)"
                )

    gc.collect()

    # --- Phase B: Tiered Host-RAM Engine (max_seq_len = 32768) ---
    print("\n[scaling] Opening tiered Host-RAM e75 engine (qwen3:4b-q4_K_M, bfp8, max_seq_len=32768)...")
    with Qwen3E75Engine(
        "qwen3:4b-q4_K_M",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=32768,
        kv_offload="auto",
        cold_attn_backend="host_avx512",
        hot_window_tokens=4096,
        cold_page_size=512,
        cache_dir=CACHE_DIR,
    ) as eng32:
        dram32 = eng32.dram_report()
        print("[scaling] 32K host_ram DRAM report:", json.dumps(dram32, indent=2))
        warm_ids = build_synthetic_prompt_ids(eng32.tokenizer, 300)
        _ = eng32.generate(warm_ids, max_new_tokens=2, temperature=0.0)

        # Also benchmark 16K in host_ram offload mode for apples-to-apples on_device vs host_ram comparison
        prompt_ids_16k_h = build_synthetic_prompt_ids(eng32.tokenizer, 16384 - 24)
        pmon16h = PowerMonitor(interval_s=0.5)
        pmon16h.start()
        res16h = eng32.generate(prompt_ids_16k_h, max_new_tokens=10, temperature=0.0)
        pwr16h = pmon16h.stop()
        dec_steps16h = max(1, res16h.completion_tokens - 1)
        dec_ms16h = res16h.decode_ms / dec_steps16h if res16h.decode_ms > 0 else 0.0
        host_gb16h = eng32.cold_kv_store.host_ram_gb() if eng32.cold_kv_store else 0.0
        scaling["ctx_16384_host_ram"] = {
            "ctx_target": 16384,
            "prompt_tokens": res16h.prompt_tokens,
            "completion_tokens": res16h.completion_tokens,
            "mode": "host_ram",
            "cold_backend": "host_avx512",
            "hot_window_tokens": eng32.kv_strategy.hot_window_tokens,
            "cold_tokens": eng32.cold_kv_store.num_cold_tokens(0) if eng32.cold_kv_store else 0,
            "prefill_ms": round(res16h.prefill_ms, 1),
            "prefill_tok_s": round(res16h.prefill_tok_s, 2),
            "decode_ms_per_tok": round(dec_ms16h, 2),
            "decode_tok_s": round(res16h.decode_tok_s, 3),
            "e75_dram_gb_dedicated": dram32["total_allocated_gb"],
            "e75_dram_gb_active_engine": dram32["total_allocated_gb"],
            "e75_kv_gb_dedicated": round(dram32["breakdown_mb"]["kv_cache"] / 1024.0, 3),
            "e75_headroom_gb_dedicated": dram32["headroom_gb"],
            "host_ram_kv_gb": round(host_gb16h, 3),
            "telemetry": pwr16h,
        }
        print(
            f"  [host_ram  ctx=16384] prefill={res16h.prefill_tok_s:6.1f} tok/s ({res16h.prefill_ms:7.1f} ms) | "
            f"decode={res16h.decode_tok_s:5.2f} tok/s ({dec_ms16h:6.1f} ms/tok) | "
            f"e75 DRAM={dram32['total_allocated_gb']:.2f} GB + Host RAM={host_gb16h:.2f} GB"
        )

        # Scaling measurement at 32K
        prompt_ids_32k = build_synthetic_prompt_ids(eng32.tokenizer, 32768 - 24)
        pmon = PowerMonitor(interval_s=0.5)
        pmon.start()
        res32 = eng32.generate(prompt_ids_32k, max_new_tokens=10, temperature=0.0)
        pwr32 = pmon.stop()
        dec_steps32 = max(1, res32.completion_tokens - 1)
        dec_ms32 = res32.decode_ms / dec_steps32 if res32.decode_ms > 0 else 0.0
        host_gb32 = eng32.cold_kv_store.host_ram_gb() if eng32.cold_kv_store else 0.0
        scaling["ctx_32768"] = {
            "ctx_target": 32768,
            "prompt_tokens": res32.prompt_tokens,
            "completion_tokens": res32.completion_tokens,
            "mode": "host_ram",
            "cold_backend": "host_avx512",
            "hot_window_tokens": eng32.kv_strategy.hot_window_tokens,
            "cold_tokens": eng32.cold_kv_store.num_cold_tokens(0) if eng32.cold_kv_store else 0,
            "prefill_ms": round(res32.prefill_ms, 1),
            "prefill_tok_s": round(res32.prefill_tok_s, 2),
            "decode_ms_per_tok": round(dec_ms32, 2),
            "decode_tok_s": round(res32.decode_tok_s, 3),
            "e75_dram_gb_dedicated": dram32["total_allocated_gb"],
            "e75_dram_gb_active_engine": dram32["total_allocated_gb"],
            "e75_kv_gb_dedicated": round(dram32["breakdown_mb"]["kv_cache"] / 1024.0, 3),
            "e75_headroom_gb_dedicated": dram32["headroom_gb"],
            "host_ram_kv_gb": round(host_gb32, 3),
            "telemetry": pwr32,
        }
        print(
            f"  [host_ram  ctx=32768] prefill={res32.prefill_tok_s:6.1f} tok/s ({res32.prefill_ms:7.1f} ms) | "
            f"decode={res32.decode_tok_s:5.2f} tok/s ({dec_ms32:6.1f} ms/tok) | "
            f"e75 DRAM={dram32['total_allocated_gb']:.2f} GB + Host RAM={host_gb32:.2f} GB | "
            f"P={pwr32.get('mean_power_w', 0):.1f} W"
        )

        # Live NIAH at 32K x {start, middle, end}
        print("\n[niah] Running live 32K Needle-in-a-Haystack on e75 (Host-RAM paged KV offload)...")
        for depth_name, frac in depth_fracs:
            pk = passkey_table[(32768, depth_name)]
            p_ids = build_niah_prompt_ids(eng32.tokenizer, 32768, pk, frac)
            res = eng32.generate(p_ids, max_new_tokens=16, temperature=0.0)
            hit = pk in res.text
            rec = {
                "ctx": 32768,
                "mode": "host_ram",
                "depth": depth_name,
                "needle_frac": frac,
                "prompt_tokens": res.prompt_tokens,
                "expected_passkey": pk,
                "response_text": res.text.strip(),
                "exact_match": hit,
                "prefill_ms": round(res.prefill_ms, 1),
                "prefill_tok_s": round(res.prefill_tok_s, 1),
                "decode_tok_s": round(res.decode_tok_s, 2),
            }
            niah_results.append(rec)
            print(
                f"  [NIAH ctx=32768 {depth_name:6s}] expected={pk} got={res.text.strip()!r:14s} "
                f"-> {'PASS' if hit else 'FAIL'} ({res.prefill_tok_s:.0f} prefill tok/s)"
            )

    gc.collect()

    # --- Phase C: Full 40,960-token Native Qwen3-4B Ceiling Verification ---
    print("\n[scaling] Verifying full 40,960-token native Qwen3-4B ceiling via Host-RAM paged offload...")
    with Qwen3E75Engine(
        "qwen3:4b-q4_K_M",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=1,
        max_seq_len=40960,
        kv_offload="auto",
        cold_attn_backend="host_avx512",
        hot_window_tokens=4096,
        cold_page_size=512,
        cache_dir=CACHE_DIR,
    ) as eng40:
        dram40 = eng40.dram_report()
        p40 = build_niah_prompt_ids(eng40.tokenizer, 40960, "914268", 0.15)
        pmon = PowerMonitor(interval_s=0.5)
        pmon.start()
        res40 = eng40.generate(p40, max_new_tokens=10, temperature=0.0)
        pwr40 = pmon.stop()
        dec_steps40 = max(1, res40.completion_tokens - 1)
        dec_ms40 = res40.decode_ms / dec_steps40 if res40.decode_ms > 0 else 0.0
        host_gb40 = eng40.cold_kv_store.host_ram_gb() if eng40.cold_kv_store else 0.0
        scaling["ctx_40960"] = {
            "ctx_target": 40960,
            "prompt_tokens": res40.prompt_tokens,
            "completion_tokens": res40.completion_tokens,
            "mode": "host_ram",
            "cold_backend": "host_avx512",
            "hot_window_tokens": eng40.kv_strategy.hot_window_tokens,
            "cold_tokens": eng40.cold_kv_store.num_cold_tokens(0) if eng40.cold_kv_store else 0,
            "prefill_ms": round(res40.prefill_ms, 1),
            "prefill_tok_s": round(res40.prefill_tok_s, 2),
            "decode_ms_per_tok": round(dec_ms40, 2),
            "decode_tok_s": round(res40.decode_tok_s, 3),
            "e75_dram_gb_dedicated": dram40["total_allocated_gb"],
            "e75_dram_gb_active_engine": dram40["total_allocated_gb"],
            "e75_kv_gb_dedicated": round(dram40["breakdown_mb"]["kv_cache"] / 1024.0, 3),
            "e75_headroom_gb_dedicated": dram40["headroom_gb"],
            "host_ram_kv_gb": round(host_gb40, 3),
            "niah_40k_expected": "914268",
            "niah_40k_response": res40.text.strip(),
            "niah_40k_exact_match": "914268" in res40.text,
            "telemetry": pwr40,
        }
        print(
            f"  [host_ram  ctx=40960] prefill={res40.prefill_tok_s:6.1f} tok/s | "
            f"decode={res40.decode_tok_s:5.2f} tok/s ({dec_ms40:6.1f} ms/tok) | "
            f"e75 DRAM={dram40['total_allocated_gb']:.2f} GB + Host RAM={host_gb40:.2f} GB | "
            f"40K NIAH(15%)={'PASS' if '914268' in res40.text else 'FAIL'} ({res40.text.strip()!r})"
        )

    gc.collect()

    # --- Phase D: Native Batched Long-Context Verification (B=4, ctx=4096) ---
    print("\n[batched] Verifying native on-device B=4, max_seq_len=4096 on e75 (4B bfp8)...")
    with Qwen3E75Engine(
        "qwen3:4b-q4_K_M",
        device_id=1,
        weight_profile="bfp8",
        max_batch_size=4,
        max_seq_len=4096,
        kv_offload="auto",
        cache_dir=CACHE_DIR,
    ) as eng_b4:
        dram_b4 = eng_b4.dram_report()
        p_b4 = [
            build_niah_prompt_ids(eng_b4.tokenizer, 1024, pk, 0.4)
            for pk in ("112233", "445566", "778899", "314159")
        ]
        res_b4, summ_b4 = eng_b4.generate_batch(p_b4, max_new_tokens=12, temperature=0.0)
        b4_hits = [pk in r.text for pk, r in zip(("112233", "445566", "778899", "314159"), res_b4)]
        batched_4k = {
            "batch_size": 4,
            "max_seq_len": 4096,
            "dram_report": dram_b4,
            "summary": summ_b4,
            "exact_matches": b4_hits,
            "all_passed": all(b4_hits),
        }
        print(
            f"  [B=4, ctx=4096] e75 DRAM={dram_b4['total_allocated_gb']:.2f} GB | "
            f"agg_decode={summ_b4['aggregate_decode_tok_s']:.2f} tok/s | NIAH 4/4={all(b4_hits)}"
        )

    return scaling, niah_results, batched_4k


# ---------------------------------------------------------------------------
# 4. Publication-Grade 300 DPI Empirical Plots
# ---------------------------------------------------------------------------

def generate_plots(data: Dict[str, Any]) -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cccccc",
        }
    )

    scaling = data["context_scaling"]
    shootout = data.get("cold_backend_comparison", {})
    niah = data.get("niah", [])

    # --- Plot 1: diagrams/long_context_scaling.png ---
    fig, (ax_pre, ax_dec, ax_cmp) = plt.subplots(
        1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.1, 1.1, 1.0]}
    )

    ctx_order = [1024, 2048, 4096, 8192, 16384, 32768, 40960]
    present = [c for c in ctx_order if f"ctx_{c}" in scaling]
    labels = [f"{c // 1024}K" for c in present]
    x = np.arange(len(present))
    modes = [scaling[f"ctx_{c}"]["mode"] for c in present]
    bar_cols = ["#1f77b4" if m == "on_device" else "#7b2cbf" for m in modes]

    pre_tps = [scaling[f"ctx_{c}"]["prefill_tok_s"] for c in present]
    bars_pre = ax_pre.bar(x, pre_tps, width=0.58, color=bar_cols, edgecolor="white", linewidth=0.8)
    for b, val in zip(bars_pre, pre_tps):
        ax_pre.text(b.get_x() + b.get_width() / 2, val + max(pre_tps) * 0.025, f"{val:.0f}",
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax_pre.set_xticks(x)
    ax_pre.set_xticklabels(labels)
    ax_pre.set_ylabel("Prefill Throughput (tok/s)")
    ax_pre.set_xlabel("Context Window (Qwen3-4B BFP8, B=1)")
    ax_pre.set_title("Chunked Prefill Throughput (C=256)")
    ax_pre.set_ylim(0, max(pre_tps) * 1.18)

    # Legend patches
    import matplotlib.patches as mpatches
    p_dev = mpatches.Patch(color="#1f77b4", label="Native e75 DRAM (on_device)")
    p_host = mpatches.Patch(color="#7b2cbf", label="Tiered Host-RAM Offload (host_ram)")
    ax_pre.legend(handles=[p_dev, p_host], loc="upper right", fontsize=8.2)

    dec_ms = [scaling[f"ctx_{c}"]["decode_ms_per_tok"] for c in present]
    dec_tps = [scaling[f"ctx_{c}"]["decode_tok_s"] for c in present]
    bars_dec = ax_dec.bar(x, dec_ms, width=0.58, color=bar_cols, edgecolor="white", linewidth=0.8)
    for b, ms, tps in zip(bars_dec, dec_ms, dec_tps):
        ax_dec.text(
            b.get_x() + b.get_width() / 2, ms + max(dec_ms) * 0.02,
            f"{ms:.0f} ms\n({tps:.2f} t/s)", ha="center", va="bottom", fontsize=7.8, fontweight="bold"
        )
    ax_dec.set_xticks(x)
    ax_dec.set_xticklabels(labels)
    ax_dec.set_ylabel("Decode Latency (ms / token)")
    ax_dec.set_xlabel("Context Window (Qwen3-4B BFP8, B=1)")
    ax_dec.set_title("Decode Latency & Throughput Scaling")
    ax_dec.set_ylim(0, max(dec_ms) * 1.24)

    # Panel 3: Cold-page backend shootout (host_avx512 vs pcie_stream)
    cmp_keys = [k for k in ("ctx_8192", "ctx_32768") if k in shootout]
    if cmp_keys:
        cx = np.arange(len(cmp_keys))
        w = 0.34
        avx_vals = [shootout[k]["host_avx512_ms_per_tok"] for k in cmp_keys]
        pcie_vals = [shootout[k]["pcie_stream_ms_per_tok"] for k in cmp_keys]
        b1 = ax_cmp.bar(cx - w / 2, avx_vals, width=w, color="#2ca02c", label="AVX-512 Host-RAM + LSE Merge")
        b2 = ax_cmp.bar(cx + w / 2, pcie_vals, width=w, color="#d62728", label="PCIe Gen3 x4 Stream-to-e75")
        max_v = max(avx_vals + pcie_vals)
        for b, v in zip(b1, avx_vals):
            ax_cmp.text(b.get_x() + b.get_width() / 2, v + max_v * 0.02, f"{v:.0f} ms",
                        ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1b6e1b")
        for b, v in zip(b2, pcie_vals):
            ax_cmp.text(b.get_x() + b.get_width() / 2, v + max_v * 0.02, f"{v:.0f} ms",
                        ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#991b1b")
        for i, k in enumerate(cmp_keys):
            sp = shootout[k]["avx512_speedup_over_pcie_stream"]
            ax_cmp.text(i, max(avx_vals[i], pcie_vals[i]) + max_v * 0.12, f"{sp:.1f}x faster",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e293b",
                        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef3c7", edgecolor="#f59e0b"))
        ax_cmp.set_xticks(cx)
        ax_cmp.set_xticklabels([f"{shootout[k]['ctx_target']//1024}K\n({shootout[k]['cold_tokens']//1024}K cold)" for k in cmp_keys])
        ax_cmp.set_ylabel("Decode Latency (ms / token, lower is better)")
        ax_cmp.set_title("Cold-KV Path: Host AVX-512 vs PCIe Stream")
        ax_cmp.set_ylim(0, max_v * 1.32)
        ax_cmp.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "Tenstorrent Grayskull e75 (device_id=1, 8 GB DRAM) — Qwen3-4B BFP8 Long-Context & Host-RAM KV Offload Scaling",
        fontsize=12.5, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "long_context_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: diagrams/long_context_memory_and_niah.png ---
    fig, (ax_mem, ax_niah) = plt.subplots(
        1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.2, 1.0]}
    )

    mem_labels = [f"{c // 1024}K\n({'Dev' if scaling[f'ctx_{c}']['mode']=='on_device' else 'Host'})" for c in present]
    w_gb = [scaling[f"ctx_{c}"]["e75_dram_gb_dedicated"] - scaling[f"ctx_{c}"]["e75_kv_gb_dedicated"] for c in present]
    dev_kv = [scaling[f"ctx_{c}"]["e75_kv_gb_dedicated"] for c in present]
    host_kv = [scaling[f"ctx_{c}"]["host_ram_kv_gb"] for c in present]

    if data.get("batched_4k", {}).get("dram_report"):
        b4_d = data["batched_4k"]["dram_report"]
        b4_kv = b4_d["breakdown_mb"]["kv_cache"] / 1024.0
        b4_w = b4_d["total_allocated_gb"] - b4_kv
        mem_labels.append("B=4, 4K\n(Dev)")
        w_gb.append(b4_w)
        dev_kv.append(b4_kv)
        host_kv.append(0.0)

    mx = np.arange(len(mem_labels))
    w_arr = np.array(w_gb)
    dk_arr = np.array(dev_kv)
    hk_arr = np.array(host_kv)

    ax_mem.bar(mx, w_arr, width=0.58, color="#1f77b4", label="e75 Resident BFP8 Weights (~4.0 GB)")
    ax_mem.bar(mx, dk_arr, bottom=w_arr, width=0.58, color="#2ca02c", label="e75 On-Device Hot BF16 KV Cache")
    ax_mem.bar(mx, hk_arr, bottom=w_arr + dk_arr, width=0.58, color="#7b2cbf", hatch="//", edgecolor="white",
               label="Host DDR5 RAM Cold Paged KV (System VRAM)")
    ax_mem.axhline(8.0, color="#dc2626", linestyle="--", linewidth=1.9, label="Grayskull e75 8.0 GB DRAM Ceiling")

    for i, (wt, dk, hk) in enumerate(zip(w_arr, dk_arr, hk_arr)):
        tot = wt + dk + hk
        if hk > 0:
            ax_mem.text(i, tot + 0.16, f"Dev {wt+dk:.2f}G\n+Host {hk:.2f}G",
                        ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#4c1d95")
        else:
            ax_mem.text(i, tot + 0.16, f"{tot:.2f} GB", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax_mem.set_xticks(mx)
    ax_mem.set_xticklabels(mem_labels, fontsize=8.6)
    ax_mem.set_ylabel("Memory Footprint (GB)")
    ax_mem.set_ylim(0, max(w_arr + dk_arr + hk_arr) * 1.24)
    ax_mem.set_title("Tiered Memory Architecture: e75 8 GB DRAM + Host DDR5 RAM")
    ax_mem.legend(loc="upper left", fontsize=8.0)

    # Panel 2: Live NIAH Heatmap (ctx x depth)
    niah_ctxs = [2048, 4096, 8192, 16384, 32768]
    depths = ["start", "middle", "end"]
    depth_labels = ["Start (10%)", "Middle (50%)", "End (90%)"]
    grid_vals = np.full((len(depths), len(niah_ctxs)), np.nan)
    cell_txt = [["" for _ in niah_ctxs] for _ in depths]
    for rec in niah:
        if rec["ctx"] in niah_ctxs and rec["depth"] in depths:
            ci = niah_ctxs.index(rec["ctx"])
            di = depths.index(rec["depth"])
            grid_vals[di, ci] = 1.0 if rec["exact_match"] else 0.0
            cell_txt[di][ci] = f"{'PASS' if rec['exact_match'] else 'FAIL'}\n{rec['expected_passkey']}"

    cmap = matplotlib.colors.ListedColormap(["#fca5a5", "#86efac"])
    ax_niah.imshow(grid_vals, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for di in range(len(depths)):
        for ci in range(len(niah_ctxs)):
            if cell_txt[di][ci]:
                passed = grid_vals[di, ci] == 1.0
                ax_niah.text(
                    ci, di, cell_txt[di][ci], ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color="#14532d" if passed else "#7f1d1d"
                )
    ax_niah.set_xticks(np.arange(len(niah_ctxs)))
    ax_niah.set_xticklabels([f"{c//1024}K\n({'Dev' if c<=16384 else 'Host'})" for c in niah_ctxs])
    ax_niah.set_yticks(np.arange(len(depths)))
    ax_niah.set_yticklabels(depth_labels)
    ax_niah.set_xlabel("Context Window (Qwen3-4B BFP8 on Live e75)")
    ax_niah.set_ylabel("Needle Placement Depth")
    ax_niah.grid(False)
    for edge in np.arange(-0.5, len(niah_ctxs), 1):
        ax_niah.axvline(edge, color="white", linewidth=2.2)
    for edge in np.arange(-0.5, len(depths), 1):
        ax_niah.axhline(edge, color="white", linewidth=2.2)
    n_pass = sum(1 for r in niah if r["exact_match"])
    ax_niah.set_title(f"Live Needle-in-a-Haystack Passkey Retrieval ({n_pass}/{len(niah)} Exact)")

    fig.suptitle(
        "Grayskull e75 Long-Context Memory Footprint & Live 2K–32K Needle-in-a-Haystack Verification",
        fontsize=12.5, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "long_context_memory_and_niah.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 3: diagrams/e75_long_context_offload.png (2x2 Executive Summary) ---
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16.0, 10.6))

    # Top-left: Prefill throughput scaling
    b_pre = ax1.bar(x, pre_tps, width=0.58, color=bar_cols, edgecolor="white", linewidth=0.8)
    for b, val in zip(b_pre, pre_tps):
        ax1.text(b.get_x() + b.get_width() / 2, val + max(pre_tps) * 0.025, f"{val:.0f}",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_xlabel("Context Window (Qwen3-4B BFP8, B=1)")
    ax1.set_title("A. Chunked FlashAttention-2 Prefill (C=256)")
    ax1.set_ylim(0, max(pre_tps) * 1.18)
    ax1.legend(handles=[p_dev, p_host], loc="upper right", fontsize=8.2)

    # Top-right: Decode latency & Cold-KV shootout inset
    b_dec = ax2.bar(x, dec_ms, width=0.58, color=bar_cols, edgecolor="white", linewidth=0.8)
    for b, ms, tps in zip(b_dec, dec_ms, dec_tps):
        ax2.text(b.get_x() + b.get_width() / 2, ms + max(dec_ms) * 0.02, f"{ms:.0f} ms\n({tps:.2f} t/s)",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Decode Latency (ms / token)")
    ax2.set_xlabel("Context Window (Qwen3-4B BFP8, B=1)")
    ax2.set_title("B. Decode Latency Scaling (On-Device vs Host-RAM AVX-512)")
    ax2.set_ylim(0, max(dec_ms) * 1.25)

    # Bottom-left: Stacked memory footprint
    ax3.bar(mx, w_arr, width=0.58, color="#1f77b4", label="e75 BFP8 Weights (~4.0 GB)")
    ax3.bar(mx, dk_arr, bottom=w_arr, width=0.58, color="#2ca02c", label="e75 Hot BF16 KV Cache")
    ax3.bar(mx, hk_arr, bottom=w_arr + dk_arr, width=0.58, color="#7b2cbf", hatch="//", edgecolor="white",
            label="Host DDR5 Cold Paged KV")
    ax3.axhline(8.0, color="#dc2626", linestyle="--", linewidth=1.8, label="e75 8.0 GB DRAM Limit")
    for i, (wt, dk, hk) in enumerate(zip(w_arr, dk_arr, hk_arr)):
        tot = wt + dk + hk
        lbl_t = f"Dev {wt+dk:.2f}G\n+{hk:.2f}G" if hk > 0 else f"{tot:.2f}G"
        ax3.text(i, tot + 0.16, lbl_t, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax3.set_xticks(mx)
    ax3.set_xticklabels(mem_labels, fontsize=8.3)
    ax3.set_ylabel("Memory Footprint (GB)")
    ax3.set_ylim(0, max(w_arr + dk_arr + hk_arr) * 1.25)
    ax3.set_title("C. Tiered Memory Budget (8 GB e75 DRAM + 62 GB Host RAM)")
    ax3.legend(loc="upper left", fontsize=8.0)

    # Bottom-right: Live NIAH Heatmap
    ax4.imshow(grid_vals, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for di in range(len(depths)):
        for ci in range(len(niah_ctxs)):
            if cell_txt[di][ci]:
                passed = grid_vals[di, ci] == 1.0
                ax4.text(ci, di, cell_txt[di][ci], ha="center", va="center",
                         fontsize=8.6, fontweight="bold", color="#14532d" if passed else "#7f1d1d")
    ax4.set_xticks(np.arange(len(niah_ctxs)))
    ax4.set_xticklabels([f"{c//1024}K\n({'Dev' if c<=16384 else 'Host'})" for c in niah_ctxs])
    ax4.set_yticks(np.arange(len(depths)))
    ax4.set_yticklabels(depth_labels)
    ax4.set_xlabel("Context Window (Qwen3-4B BFP8 on Live e75)")
    ax4.set_ylabel("Needle Placement Depth")
    ax4.grid(False)
    for edge in np.arange(-0.5, len(niah_ctxs), 1):
        ax4.axvline(edge, color="white", linewidth=2.2)
    for edge in np.arange(-0.5, len(depths), 1):
        ax4.axhline(edge, color="white", linewidth=2.2)
    ax4.set_title(f"D. Live Needle-in-a-Haystack Retrieval ({n_pass}/{len(niah)} Exact)")

    fig.suptitle(
        "Tenstorrent Grayskull e75 (device_id=1) — Qwen3-4B Long-Context (2K–40K) & Host-RAM KV Offload Summary",
        fontsize=13.5, fontweight="bold", y=0.995
    )
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "e75_long_context_offload.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        f"[plots] Saved {DIAG_DIR / 'long_context_scaling.png'}, "
        f"{DIAG_DIR / 'long_context_memory_and_niah.png'}, and {DIAG_DIR / 'e75_long_context_offload.png'}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark long-context & Host-RAM KV offload on Grayskull e75.")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate plots from existing JSON.")
    parser.add_argument("--out", default=str(RESULTS_PATH))
    args = parser.parse_args()

    out_path = Path(args.out)
    if args.plot_only:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        generate_plots(data)
        return 0

    t_start = time.perf_counter()
    parity = run_parity_checks()
    shootout = run_cold_backend_shootout()
    scaling, niah, batched_4k = run_scaling_and_niah()

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "hardware": {
            "device": "Tenstorrent Grayskull e75 (device_id=1, 11x8 = 88 worker cores, 1000 MHz, 8.0 GB LPDDR4X)",
            "host_cpu": "AMD Ryzen 7 7700 (8C/16T, AVX-512 + AVX-512 BF16)",
            "host_ram_gb": 61.95,
            "pcie_link": "PCIe Gen3 x4 (~3.2 GB/s peak)",
        },
        "model": "qwen3:4b-q4_K_M",
        "weight_profile": "bfp8",
        "auto_sizing_profiles_4b_bfp8": {
            f"B={b}": max_safe_ctx_e75(3.98, 144.0, batch_size=b) for b in (1, 4, 8, 16, 32)
        },
        "parity": parity,
        "cold_backend_comparison": shootout,
        "context_scaling": scaling,
        "niah": niah,
        "niah_summary": {
            "passed": sum(1 for r in niah if r["exact_match"]),
            "total": len(niah),
            "accuracy_pct": round(100.0 * sum(1 for r in niah if r["exact_match"]) / max(1, len(niah)), 1),
        },
        "batched_4k": batched_4k,
        "total_benchmark_wall_s": round(time.perf_counter() - t_start, 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[done] Wrote {out_path} in {payload['total_benchmark_wall_s']:.1f}s")
    generate_plots(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
