"""Comprehensive verification, numerical fidelity, reasoning parity, batched throughput,
long-context chunked prefill, Host-RAM paged KV offloading, Needle-in-a-Haystack recall,
and live `tt-smi` power/energy benchmark for DeepSeek-R1-Distill-Qwen-7B
(`deepseek-r1:7b-qwen-distill-q8_0`) on Tenstorrent Grayskull e75 (`device_id=1`).

Saves structured JSON to `results/e75_deepseek_r1_7b_benchmark.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = REPO_ROOT.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from deepseek_r1_7b_e75_ttnn import (
    DeepSeekR1E75Engine,
    cpu_block_lse_attention,
    online_lse_merge,
)
from qwen2_gguf import (
    DEFAULT_DEEPSEEK_MODEL,
    DeepSeekR1Tokenizer,
    GGUFReader,
    parse_deepseek_response,
    streaming_pytorch_fp32_reference,
)

TT_SMI_BIN = WORKSPACE_ROOT / "tools-venv" / "bin" / "tt-smi"
DEFAULT_CACHE_DIR = SCRIPT_DIR / ".tt_weight_cache"
DEFAULT_OUT_JSON = SCRIPT_DIR / "results" / "e75_deepseek_r1_7b_benchmark.json"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"


# ---------------------------------------------------------------------------
# Helpers: PCC, Live tt-smi Telemetry, Live Ollama Client
# ---------------------------------------------------------------------------

def pearson_pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    if af.numel() < 2:
        return 1.0
    a_c = af - af.mean()
    b_c = bf - bf.mean()
    denom = torch.linalg.norm(a_c) * torch.linalg.norm(b_c)
    if float(denom.item()) < 1e-12:
        return 1.0 if torch.allclose(af, bf, atol=1e-5) else 0.0
    return float((torch.dot(a_c, b_c) / denom).item())


def sample_e75_telemetry() -> Optional[Dict[str, Any]]:
    cmd = [str(TT_SMI_BIN) if TT_SMI_BIN.is_file() else "tt-smi", "-s"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if proc.returncode != 0:
            return None
        data = json.loads(proc.stdout)
        devs = data.get("device_info", [])
        target = None
        for idx, d in enumerate(devs):
            bt = str(d.get("board_info", {}).get("board_type", "")).lower()
            if "e75" in bt:
                target = (idx, d)
                break
        if target is None and len(devs) > 1:
            target = (1, devs[1])
        if target is None:
            return None
        idx, d = target
        tel = d.get("telemetry", {})
        return {
            "pci_index": idx,
            "board_type": d.get("board_info", {}).get("board_type", "e75"),
            "power_w": float(str(tel.get("power", "0")).strip()),
            "voltage_v": float(str(tel.get("voltage", "0")).strip()),
            "current_a": float(str(tel.get("current", "0")).strip()),
            "aiclk_mhz": float(str(tel.get("aiclk", "0")).strip()),
            "asic_temp_c": float(str(tel.get("asic_temperature", "0")).strip()),
        }
    except Exception:
        return None


class PowerMonitor:
    def __init__(self, interval_s: float = 0.4):
        self.interval_s = interval_s
        self.samples: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            s = sample_e75_telemetry()
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if not self.samples:
            s = sample_e75_telemetry()
            if s is not None:
                self.samples.append(s)
        if not self.samples:
            return {"n_samples": 0}
        powers = [s["power_w"] for s in self.samples]
        temps = [s["asic_temp_c"] for s in self.samples]
        clks = [s["aiclk_mhz"] for s in self.samples]
        currents = [s["current_a"] for s in self.samples]
        volts = [s["voltage_v"] for s in self.samples]
        return {
            "n_samples": len(self.samples),
            "mean_power_w": round(float(np.mean(powers)), 2),
            "peak_power_w": round(float(np.max(powers)), 2),
            "min_power_w": round(float(np.min(powers)), 2),
            "mean_current_a": round(float(np.mean(currents)), 2),
            "mean_voltage_v": round(float(np.mean(volts)), 3),
            "max_aiclk_mhz": round(float(np.max(clks)), 1),
            "mean_temp_c": round(float(np.mean(temps)), 2),
            "peak_temp_c": round(float(np.max(temps)), 2),
        }


def query_ollama_deepseek(
    *,
    model: str,
    user_prompt: str,
    num_predict: int = 320,
    timeout_s: float = 240.0,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_predict": num_predict,
        },
        "messages": [{"role": "user", "content": user_prompt}],
    }
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    msg = raw.get("message", {})
    content = str(msg.get("content", ""))
    thinking, answer = parse_deepseek_response(content)
    p_cnt = int(raw.get("prompt_eval_count", 0))
    e_cnt = int(raw.get("eval_count", 0))
    p_ns = int(raw.get("prompt_eval_duration", 0))
    e_ns = int(raw.get("eval_duration", 0))
    return {
        "raw_content": content,
        "thinking": thinking,
        "answer": answer if answer else content,
        "prompt_eval_count": p_cnt,
        "eval_count": e_cnt,
        "prompt_eval_ms": round(p_ns / 1e6, 2) if p_ns else None,
        "eval_ms": round(e_ns / 1e6, 2) if e_ns else None,
        "prefill_tok_s": round(p_cnt / (p_ns / 1e9), 2) if p_ns > 0 else None,
        "decode_tok_s": round(e_cnt / (e_ns / 1e9), 2) if e_ns > 0 else None,
        "wall_ms": round(wall_ms, 2),
    }


# ---------------------------------------------------------------------------
# 0. Exact Online-Softmax LSE Mathematical Equivalence Verification (CPU FP32)
# ---------------------------------------------------------------------------

def verify_online_lse_mathematical_equivalence() -> Dict[str, Any]:
    """Prove paged online-softmax LSE matches monolithic causal attention with PCC >= 0.999999."""
    print("\n=== [0. Online-Softmax LSE Mathematical Equivalence] ===")
    torch.manual_seed(1234)
    n_q, n_kv, hd, g = 28, 4, 128, 7
    page_sz, n_pages, q_len = 1024, 4, 256
    total_k = page_sz * n_pages
    scale = 1.0 / math.sqrt(hd)

    # Simulate Qwen2-like large Q/K magnitudes (including outlier scores!)
    q = torch.randn(1, n_q, q_len, hd, dtype=torch.float32) * 8.0
    k_all = torch.randn(n_kv, total_k, hd, dtype=torch.bfloat16) * 8.0
    v_all = torch.randn(n_kv, total_k, hd, dtype=torch.bfloat16) * 1.5

    # Monolithic causal reference: Q corresponds to last 256 positions of total_k
    k_rep = k_all.float().unsqueeze(0).repeat_interleave(g, dim=1)
    v_rep = v_all.float().unsqueeze(0).repeat_interleave(g, dim=1)
    sc_ref = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
    q_pos = torch.arange(total_k - q_len, total_k)[:, None]
    k_pos = torch.arange(0, total_k)[None, :]
    sc_ref = sc_ref + torch.where(k_pos <= q_pos, 0.0, float("-inf"))[None, None]
    out_ref = torch.matmul(F.softmax(sc_ref, dim=-1), v_rep)

    # Paged online-softmax LSE over 4 x 1024-token pages (3 full past + 1 tail with causal suffix)
    state = None
    for p_idx in range(n_pages):
        kp = k_all[:, p_idx * page_sz : (p_idx + 1) * page_sz, :]
        vp = v_all[:, p_idx * page_sz : (p_idx + 1) * page_sz, :]
        if p_idx < n_pages - 1:
            m_b, l_b, o_b = cpu_block_lse_attention(q, kp, vp, scale=scale, num_kv_groups=g)
        else:
            p_k_pos = torch.arange(p_idx * page_sz, (p_idx + 1) * page_sz)[None, :]
            cmask = torch.where(p_k_pos <= q_pos, 0.0, float("-inf"))[None, None]
            m_b, l_b, o_b = cpu_block_lse_attention(
                q, kp, vp, scale=scale, num_kv_groups=g, causal_mask=cmask
            )
        state = online_lse_merge(state, m_b, l_b, o_b)
    assert state is not None
    out_paged = state[2] / state[1]
    pcc = pearson_pcc(out_paged, out_ref)
    max_abs = float(torch.max(torch.abs(out_paged - out_ref)).item())
    print(f"  4-page (4096 tok) online-softmax LSE vs monolithic FP32: PCC={pcc:.8f}, max_abs={max_abs:.2e}")
    return {
        "total_kv_tokens": total_k,
        "page_size": page_sz,
        "num_pages": n_pages,
        "query_chunk_size": q_len,
        "pcc_vs_monolithic_fp32": round(pcc, 8),
        "max_abs_err": float(f"{max_abs:.3e}"),
        "exact_equivalence_passed": pcc >= 0.999999,
    }


# ---------------------------------------------------------------------------
# 1. Layer-by-Layer PCC vs Exact PyTorch FP32 Reference
# ---------------------------------------------------------------------------

def run_pytorch_parity_suite(
    model_name: str,
    cache_dir: Path,
) -> Dict[str, Any]:
    print(f"\n=== [1. Parity vs PyTorch FP32] {model_name} ===")
    prompt = "What is 17 * 23? Think briefly and give the final integer."

    with GGUFReader(model_name) as reader:
        tok = DeepSeekR1Tokenizer.from_gguf_metadata(reader.metadata)
        formatted = tok.format_chat(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=None,
        )
        prompt_ids = tok.encode(formatted)
        print(f"  Prompt tokens ({len(prompt_ids)}), running exact streaming PyTorch FP32 reference...")
        t_ref0 = time.perf_counter()
        ref_logits_all, ref_traces = streaming_pytorch_fp32_reference(
            reader, prompt_ids, return_layer_outputs=True
        )
        ref_last_logits = ref_logits_all[0, -1, :].float()
        ref_time_s = time.perf_counter() - t_ref0
        ref_top1 = int(torch.argmax(ref_last_logits).item())
        ref_top5 = set(torch.topk(ref_last_logits, 5).indices.tolist())
        print(f"  PyTorch FP32 ref done in {ref_time_s:.1f}s | top1={ref_top1} ({tok.decode([ref_top1])!r})")

    del ref_logits_all
    gc.collect()

    # Compare 4 exact configurations transparently:
    #   1. bfp4_mlp + on_device (native e75 SDPA)
    #   2. bfp4_mlp + fp32_lse  (e75 GEMMs + exact FP32 LSE attention — default B=1 long-context mode)
    #   3. bfp8     + on_device (B=1 full-BFP8 ablation, native SDPA)
    #   4. bfp8     + fp32_lse  (B=1 full-BFP8 ablation, exact FP32 LSE attention)
    configs = [
        ("bfp4_mlp_on_device", "bfp4_mlp", "on_device"),
        ("bfp4_mlp_fp32_lse", "bfp4_mlp", "fp32_lse"),
        ("bfp8_on_device", "bfp8", "on_device"),
        ("bfp8_fp32_lse", "bfp8", "fp32_lse"),
    ]
    profile_results: Dict[str, Any] = {}
    for key, prof, amode in configs:
        print(f"  Testing e75 config={key} (profile={prof}, attn_mode={amode})...")
        with DeepSeekR1E75Engine(
            model_name,
            device_id=1,
            weight_profile=prof,
            max_batch_size=1,
            max_seq_len=512,
            kv_offload="on_device",
            attn_mode=amode,
            cache_dir=cache_dir,
        ) as engine:
            tt_logits, tt_traces = engine.prefill(
                prompt_ids, user_id=0, return_layer_outputs=True
            )
            tt_last_logits = tt_logits[0].float()

            layer_pccs: Dict[str, float] = {}
            for k, ref_t in ref_traces.items():
                if k in tt_traces:
                    layer_pccs[k] = round(pearson_pcc(tt_traces[k], ref_t), 6)

            transformer_layer_pccs = [
                v for k, v in layer_pccs.items() if k.startswith("layer_")
            ]
            logits_pcc = pearson_pcc(tt_last_logits, ref_last_logits)
            logits_max_abs = float(torch.max(torch.abs(tt_last_logits - ref_last_logits)).item())
            logits_mae = float(torch.mean(torch.abs(tt_last_logits - ref_last_logits)).item())
            tt_top1 = int(torch.argmax(tt_last_logits).item())
            tt_top5 = set(torch.topk(tt_last_logits, 5).indices.tolist())

            profile_results[key] = {
                "weight_profile": prof,
                "attn_mode": amode,
                "dram_report": engine.dram_report(),
                "embed_pcc": layer_pccs.get("embed"),
                "layer_0_pcc": layer_pccs.get("layer_0"),
                "mid_layer_pcc": layer_pccs.get(f"layer_{engine.cfg.num_layers // 2}"),
                "last_layer_pcc": layer_pccs.get(f"layer_{engine.cfg.num_layers - 1}"),
                "min_layer_pcc": round(min(transformer_layer_pccs), 6),
                "mean_layer_pcc": round(float(np.mean(transformer_layer_pccs)), 6),
                "final_norm_pcc": layer_pccs.get("final_norm"),
                "logits_pcc": round(logits_pcc, 6),
                "logits_mae": round(logits_mae, 5),
                "logits_max_abs_err": round(logits_max_abs, 5),
                "top1_match": tt_top1 == ref_top1,
                "ref_top1_id": ref_top1,
                "tt_top1_id": tt_top1,
                "ref_top1_token": tok.decode([ref_top1]),
                "tt_top1_token": tok.decode([tt_top1]),
                "ref_top1_in_tt_top5": ref_top1 in tt_top5,
                "top5_overlap": round(len(ref_top5 & tt_top5) / 5.0, 3),
                "layer_pccs": layer_pccs,
            }
            print(
                f"    {key}: mean_layer={profile_results[key]['mean_layer_pcc']:.5f}, "
                f"final_norm={layer_pccs.get('final_norm'):.5f}, logits={logits_pcc:.5f}, "
                f"top1={tt_top1 == ref_top1}, top5={profile_results[key]['top5_overlap']:.2f}"
            )

    return {
        "model": model_name,
        "prompt": prompt,
        "prompt_tokens": len(prompt_ids),
        "ref_top1_id": ref_top1,
        "ref_top1_token": tok.decode([ref_top1]),
        "profiles": profile_results,
    }


# ---------------------------------------------------------------------------
# 2. Live Behavioral & Reasoning Parity vs CPU Ollama
# ---------------------------------------------------------------------------

REASONING_SUITE = [
    {
        "id": "math_mul_17x23",
        "category": "arithmetic reasoning",
        "user": "What is 17 * 23? Think concisely in 2 sentences and end with the final integer.",
        "expected_substr": "391",
        "max_tokens": 256,
    },
    {
        "id": "math_algebra_linear",
        "category": "algebraic reasoning",
        "user": "Solve for x: 3x + 7 = 28. Think concisely in 2 sentences and state x = <number>.",
        "expected_substr": "7",
        "max_tokens": 256,
    },
    {
        "id": "sys_eaddrinuse",
        "category": "systems diagnostic",
        "user": (
            "Starting a local server on 127.0.0.1:11434 fails with `bind: address already in use`. "
            "Think in 1 short sentence, then reply with ONLY ONE token: "
            "PORT_ALREADY_BOUND or DNS_RESOLUTION_FAILURE."
        ),
        "expected_substr": "PORT_ALREADY_BOUND",
        "max_tokens": 384,
    },
    {
        "id": "hw_l1_oom",
        "category": "hardware diagnostic",
        "user": (
            "A Tensix kernel aborts with `Out of Memory: Not enough space to allocate 1638400 B L1 buffer` "
            "on a core with 1 MB L1 SRAM. Think in 1 short sentence, then reply with ONLY ONE token: "
            "TILE_CHUNKING or INCREASE_TCP_BACKLOG."
        ),
        "expected_substr": "TILE_CHUNKING",
        "max_tokens": 384,
    },
    {
        "id": "sec_sql_injection",
        "category": "security diagnostic",
        "user": (
            "A web handler builds SQL via `f\"SELECT * FROM users WHERE name = '{user_input}'\"`. "
            "Which fix prevents SQL injection? Think in 1 short sentence, then reply with ONLY ONE token: "
            "PARAMETERIZED_QUERY or BASE64_ENCODE."
        ),
        "expected_substr": "PARAMETERIZED_QUERY",
        "max_tokens": 384,
    },
    {
        "id": "algo_dict_complexity",
        "category": "algorithms",
        "user": (
            "What is the average-case lookup time complexity of a Python dict? "
            "Think in 1 short sentence, then reply with ONLY ONE token: O(1) or O(N_LOG_N)."
        ),
        "expected_substr": "O(1)",
        "max_tokens": 384,
    },
]


def run_ollama_behavioral_parity(
    engine: DeepSeekR1E75Engine,
    model_name: str = DEFAULT_DEEPSEEK_MODEL,
) -> Dict[str, Any]:
    print(f"\n=== [2. Behavioral & Reasoning Parity vs Live Ollama] {model_name} ({engine.weight_profile}/{engine.attn_mode}) ===")
    rows: List[Dict[str, Any]] = []
    e75_correct_cnt = 0
    ol_correct_cnt = 0
    agree_cnt = 0
    ptok_match_cnt = 0
    think_trace_cnt = 0
    ollama_decode_speeds: List[float] = []
    ollama_prefill_speeds: List[float] = []

    for item in REASONING_SUITE:
        usr_p = item["user"]
        max_t = int(item["max_tokens"])

        formatted = engine.tokenizer.format_chat(
            [{"role": "user", "content": usr_p}],
            add_generation_prompt=True,
            enable_thinking=None,
        )
        ids = engine.tokenizer.encode(formatted)

        e75_res = engine.generate(ids, max_new_tokens=max_t, temperature=0.0)
        e75_ans = e75_res.answer if e75_res.answer else e75_res.text

        try:
            ol_res = query_ollama_deepseek(
                model=model_name,
                user_prompt=usr_p,
                num_predict=max_t,
            )
            ol_ans = ol_res["answer"]
            ol_ok = True
        except Exception as exc:
            ol_res = {"error": str(exc)}
            ol_ans = ""
            ol_ok = False

        exp = item["expected_substr"]
        e75_correct = (exp in e75_res.answer) or (not e75_res.answer and exp in e75_res.text)
        ol_correct = (exp in ol_ans) if ol_ok else False
        agree = (e75_correct and ol_correct) or (ol_ok and e75_ans.strip() == ol_ans.strip())
        ptok_match = ol_ok and (e75_res.prompt_tokens == ol_res.get("prompt_eval_count"))
        has_think = bool(e75_res.thinking)

        e75_correct_cnt += int(e75_correct)
        ol_correct_cnt += int(ol_correct)
        agree_cnt += int(agree)
        ptok_match_cnt += int(ptok_match)
        think_trace_cnt += int(has_think)
        if ol_ok and ol_res.get("decode_tok_s"):
            ollama_decode_speeds.append(float(ol_res["decode_tok_s"]))
        if ol_ok and ol_res.get("prefill_tok_s"):
            ollama_prefill_speeds.append(float(ol_res["prefill_tok_s"]))

        row = {
            "id": item["id"],
            "category": item["category"],
            "expected": exp,
            "e75_prompt_tokens": e75_res.prompt_tokens,
            "e75_completion_tokens": e75_res.completion_tokens,
            "e75_has_thinking": has_think,
            "e75_closed_think": bool(e75_res.answer),
            "e75_thinking_preview": e75_res.thinking[:260],
            "e75_answer": e75_ans[:260],
            "e75_correct": e75_correct,
            "e75_total_ms": round(e75_res.total_ms, 2),
            "e75_decode_tok_s": round(e75_res.decode_tok_s, 2),
            "ollama_prompt_tokens": ol_res.get("prompt_eval_count") if ol_ok else None,
            "ollama_completion_tokens": ol_res.get("eval_count") if ol_ok else None,
            "ollama_has_thinking": bool(ol_res.get("thinking")) if ol_ok else None,
            "ollama_answer": ol_ans[:260] if ol_ok else None,
            "ollama_correct": ol_correct if ol_ok else None,
            "ollama_decode_tok_s": ol_res.get("decode_tok_s") if ol_ok else None,
            "ollama_prefill_tok_s": ol_res.get("prefill_tok_s") if ol_ok else None,
            "ollama_wall_ms": ol_res.get("wall_ms") if ol_ok else None,
            "prompt_token_count_match": ptok_match,
            "behavioral_agreement": agree,
        }
        rows.append(row)
        print(
            f"  [{item['id']}] e75_ok={e75_correct} (think={has_think}, closed={bool(e75_res.answer)}, "
            f"ptok={e75_res.prompt_tokens}) | ol_ok={ol_correct} (ptok={row['ollama_prompt_tokens']}) | agree={agree}"
        )

    n = len(REASONING_SUITE)
    return {
        "n_prompts": n,
        "e75_accuracy": round(e75_correct_cnt / n, 4),
        "ollama_accuracy": round(ol_correct_cnt / n, 4),
        "behavioral_agreement_rate": round(agree_cnt / n, 4),
        "prompt_token_exact_match_rate": round(ptok_match_cnt / n, 4),
        "thinking_trace_rate": round(think_trace_cnt / n, 4),
        "ollama_mean_decode_tok_s": round(float(np.mean(ollama_decode_speeds)), 2) if ollama_decode_speeds else None,
        "ollama_mean_prefill_tok_s": round(float(np.mean(ollama_prefill_speeds)), 2) if ollama_prefill_speeds else None,
        "cases": rows,
    }


# ---------------------------------------------------------------------------
# 3. Prefill, B=1 & Batched Decode Throughput + Live Power Telemetry
# ---------------------------------------------------------------------------

def run_throughput_and_power_benchmark(
    model_name: str,
    cache_dir: Path,
    *,
    measure_power: bool = True,
) -> Dict[str, Any]:
    print(f"\n=== [3. Throughput, Batched Decode & Power] {model_name} (bfp4_mlp) ===")
    idle_tel = sample_e75_telemetry() if measure_power else None
    if idle_tel:
        print(f"  e75 idle telemetry: {idle_tel}")

    out: Dict[str, Any] = {
        "model": model_name,
        "profile": "bfp4_mlp",
        "idle_telemetry": idle_tel,
    }

    # --- Part A: Single-user short-prompt prefill & B=1 decode (`on_device` fast path) ---
    with DeepSeekR1E75Engine(
        model_name,
        device_id=1,
        weight_profile="bfp4_mlp",
        max_batch_size=1,
        max_seq_len=1024,
        kv_offload="on_device",
        attn_mode="on_device",
        cache_dir=cache_dir,
    ) as eng_b1:
        out["dram_b1_ctx1024"] = eng_b1.dram_report()
        tok = eng_b1.tokenizer
        base_ids = tok.encode(
            "Tenstorrent Grayskull e75 executes DeepSeek-R1-Distill-Qwen-7B with mixed-precision BFP8 attention and BFP4 MLP across 88 Tensix cores. "
        )
        prefill_bench: Dict[str, Any] = {}
        for seq_len in (32, 128, 256):
            p_ids = (base_ids * ((seq_len // len(base_ids)) + 2))[:seq_len]
            _ = eng_b1.prefill(p_ids, user_id=0)
            times_ms: List[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                _ = eng_b1.prefill(p_ids, user_id=0)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            med_ms = float(np.median(times_ms))
            prefill_bench[str(seq_len)] = {
                "seq_len": seq_len,
                "median_ms": round(med_ms, 2),
                "tok_s": round(seq_len / (med_ms / 1000.0), 2),
                "runs_ms": [round(x, 2) for x in times_ms],
            }
            print(f"  Prefill S={seq_len}: {med_ms:.2f} ms ({prefill_bench[str(seq_len)]['tok_s']:.1f} tok/s)")
        out["prefill"] = prefill_bench

        # B=1 decode (32 steps after S=32 prefill)
        p32 = (base_ids * 4)[:32]
        _ = eng_b1.generate(p32, max_new_tokens=6, temperature=0.0)
        logits, _ = eng_b1.prefill(p32, user_id=0)
        cur_tok = int(torch.argmax(logits[0]).item())
        mon_b1 = PowerMonitor(interval_s=0.4) if measure_power else None
        if mon_b1:
            mon_b1.start()
        t_d0 = time.perf_counter()
        n_steps = 32
        for step in range(n_steps):
            logits, _ = eng_b1.decode_step([cur_tok], cur_pos=32 + step)
            cur_tok = int(torch.argmax(logits[0]).item())
        b1_ms = (time.perf_counter() - t_d0) * 1000.0
        b1_pwr = mon_b1.stop() if mon_b1 else {}
        b1_tok_s = n_steps / (b1_ms / 1000.0)
        b1_j_tok = (b1_pwr["mean_power_w"] / b1_tok_s) if b1_pwr.get("mean_power_w") and b1_tok_s > 0 else None
        out["decode_b1"] = {
            "batch_size": 1,
            "decode_steps": n_steps,
            "total_ms": round(b1_ms, 2),
            "ms_per_step": round(b1_ms / n_steps, 2),
            "per_user_tok_s": round(b1_tok_s, 2),
            "aggregate_tok_s": round(b1_tok_s, 2),
            "power_telemetry": b1_pwr,
            "joules_per_token": round(b1_j_tok, 3) if b1_j_tok is not None else None,
            "tok_s_per_watt": round(b1_tok_s / b1_pwr["mean_power_w"], 4) if b1_pwr.get("mean_power_w") else None,
        }
        print(
            f"  Decode B=1 (on_device): {b1_ms / n_steps:.2f} ms/tok ({b1_tok_s:.2f} tok/s), "
            f"power={b1_pwr.get('mean_power_w')} W (peak {b1_pwr.get('peak_power_w')} W)"
        )

    # --- Part B: Behavioral & Reasoning Parity vs Live Ollama (`bfp4_mlp` + `fp32_lse`) ---
    with DeepSeekR1E75Engine(
        model_name,
        device_id=1,
        weight_profile="bfp4_mlp",
        max_batch_size=1,
        max_seq_len=1024,
        kv_offload="on_device",
        attn_mode="fp32_lse",
        cache_dir=cache_dir,
    ) as eng_beh:
        out["ollama_behavioral_parity"] = run_ollama_behavioral_parity(eng_beh, model_name=model_name)

    # --- Part C: Batched decode (`max_batch_size=32, max_seq_len=512`, `group_attn_matmul`) ---
    with DeepSeekR1E75Engine(
        model_name,
        device_id=1,
        weight_profile="bfp4_mlp",
        max_batch_size=32,
        max_seq_len=512,
        kv_offload="on_device",
        attn_mode="on_device",
        cache_dir=cache_dir,
    ) as eng_b32:
        out["dram_b32_ctx512"] = eng_b32.dram_report()
        print(
            f"  DRAM B=32, ctx=512: {out['dram_b32_ctx512']['total_allocated_gb']:.3f} GiB / 8.0 GiB "
            f"(headroom {out['dram_b32_ctx512']['headroom_gb']:.3f} GiB)"
        )
        tok = eng_b32.tokenizer
        base_ids = tok.encode(
            "Tenstorrent Grayskull e75 executes DeepSeek-R1-Distill-Qwen-7B with mixed-precision BFP8 attention and BFP4 MLP across 88 Tensix cores. "
        )
        p32 = (base_ids * 4)[:32]
        _ = eng_b32.prefill(p32, user_id=0)
        _ = eng_b32.decode_step([p32[-1]], cur_pos=32)

        batched_results: Dict[str, Any] = {}
        for bsz in (1, 8, 16, 32):
            t_p0 = time.perf_counter()
            first_toks: List[int] = []
            for u in range(bsz):
                lg, _ = eng_b32.prefill(p32, user_id=u)
                first_toks.append(int(torch.argmax(lg[0]).item()))
            pre_ms = (time.perf_counter() - t_p0) * 1000.0

            cur_toks = list(first_toks)
            for w in range(2):
                lg, _ = eng_b32.decode_step(cur_toks, cur_pos=32 + w)
                cur_toks = [int(torch.argmax(lg[u]).item()) for u in range(bsz)]

            mon = PowerMonitor(interval_s=0.35) if (measure_power and bsz in (8, 16, 32)) else None
            if mon:
                mon.start()
            t_d0 = time.perf_counter()
            n_steps = 32
            for step in range(n_steps):
                lg, _ = eng_b32.decode_step(cur_toks, cur_pos=34 + step)
                cur_toks = [int(torch.argmax(lg[u]).item()) for u in range(bsz)]
            dec_ms = (time.perf_counter() - t_d0) * 1000.0
            pwr = mon.stop() if mon else {}

            per_user_tps = n_steps / (dec_ms / 1000.0)
            agg_tps = (n_steps * bsz) / (dec_ms / 1000.0)
            j_tok = (pwr["mean_power_w"] / agg_tps) if pwr.get("mean_power_w") and agg_tps > 0 else None
            batched_results[str(bsz)] = {
                "batch_size": bsz,
                "decode_steps": n_steps,
                "prefill_batch_ms": round(pre_ms, 2),
                "decode_total_ms": round(dec_ms, 2),
                "ms_per_step": round(dec_ms / n_steps, 2),
                "per_user_tok_s": round(per_user_tps, 2),
                "aggregate_tok_s": round(agg_tps, 2),
                "power_telemetry": pwr if pwr else None,
                "joules_per_token": round(j_tok, 4) if j_tok is not None else None,
                "tok_s_per_watt": round(agg_tps / pwr["mean_power_w"], 3) if pwr.get("mean_power_w") else None,
            }
            print(
                f"  Batched B={bsz:2d}: {dec_ms / n_steps:.2f} ms/step | "
                f"per-user={per_user_tps:.2f} tok/s | aggregate={agg_tps:.2f} tok/s"
                + (
                    f" | power={pwr.get('mean_power_w')}W (peak {pwr.get('peak_power_w')}W, {j_tok:.3f} J/tok)"
                    if pwr
                    else ""
                )
            )
        out["decode_batched"] = batched_results

    return out


# ---------------------------------------------------------------------------
# 4. Long-Context Chunked Prefill, Host-RAM Paged KV Offload & Needle Recall
# ---------------------------------------------------------------------------

def _build_needle_prompt(
    tok: DeepSeekR1Tokenizer,
    target_tokens: int,
    passkey: str,
    depth_frac: float = 0.25,
) -> Tuple[List[int], int]:
    """Build a diverse, non-repeating numbered technical log haystack with a buried passkey."""
    subsystems = [
        "thermal-controller", "pcie-gen4-link", "dram-bank-arbiter", "noc-router-north",
        "tensix-unpacker", "sfpu-scheduler", "l1-circular-buffer", "arc-telemetry-bus",
        "host-dma-channel", "clock-pll-monitor", "voltage-regulator", "power-cap-governor",
    ]
    needle = (
        f"\n[CRITICAL ARCHIVE RECORD]: The secret verification passkey is {passkey}. "
        f"Record {passkey} exactly.\n"
    )
    question = (
        "\n\nQuestion: What is the exact secret verification passkey listed in the "
        "CRITICAL ARCHIVE RECORD above? Reply with ONLY the passkey."
    )

    def _entry(idx: int) -> str:
        sub = subsystems[idx % len(subsystems)]
        val = 100 + ((idx * 37) % 899)
        temp = 34 + (idx % 23)
        return (
            f"[LOG-{idx:04d}] subsystem={sub} sample_id={val} temp_c={temp} "
            f"status=NOMINAL checksum={(idx * 9973) % 65535:04x}.\n"
        )

    sample_len = len(tok.encode(_entry(1)))
    n_ids = tok.encode(needle)
    q_ids = tok.encode(question)
    overhead = len(n_ids) + len(q_ids) + 20
    budget = max(256, target_tokens - overhead)
    n_total = max(2, budget // max(1, sample_len))
    n_pre = max(1, int(n_total * depth_frac))
    n_post = max(1, n_total - n_pre)

    pre_txt = "".join(_entry(i) for i in range(1, n_pre + 1))
    post_txt = "".join(_entry(i) for i in range(n_pre + 1, n_pre + n_post + 1))
    doc = pre_txt + needle + post_txt + question
    formatted = tok.format_chat(
        [{"role": "user", "content": doc}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(formatted)
    needle_pos_est = len(tok.encode(pre_txt))
    return ids, needle_pos_est


def run_long_context_and_offload_benchmark(
    model_name: str,
    cache_dir: Path,
    *,
    measure_power: bool = True,
) -> Dict[str, Any]:
    print(f"\n=== [4. Long-Context Chunked Prefill, Host-RAM KV Offload & Needle-in-a-Haystack] ===")
    results: Dict[str, Any] = {
        "dram_capacity_checks": {},
        "needle_in_a_haystack": [],
        "ultra_long_decode_scaling": [],
    }

    # Verify DRAM allocations across 16K/32K native on-device and 64K auto-offload
    for label, seq_len, offload_mode in [
        ("b1_ctx16384_on_device", 16384, "on_device"),
        ("b1_ctx32768_on_device", 32768, "on_device"),
        ("b1_ctx65536_auto_offload", 65536, "auto"),
    ]:
        with DeepSeekR1E75Engine(
            model_name,
            device_id=1,
            weight_profile="bfp4_mlp",
            max_batch_size=1,
            max_seq_len=seq_len,
            kv_offload=offload_mode,
            attn_mode="fp32_lse",
            cache_dir=cache_dir,
        ) as eng_chk:
            rep = eng_chk.dram_report()
            results["dram_capacity_checks"][label] = rep
            print(
                f"  Config {label}: mode={rep['kv_offload']}, on_dev_kv={rep['on_device_kv_tokens']}, "
                f"peak_e75={rep['total_allocated_gb']:.3f} GiB (headroom {rep['headroom_gb']:.3f} GiB)"
            )

    # Live Needle-in-a-Haystack tiers: 4K (on_device), 4K (host_ram offload), 8K (on_device), 16K (host_ram offload)
    tiers = [
        {
            "label": "4K_on_device",
            "target_tokens": 3840,
            "max_seq_len": 8192,
            "kv_offload": "on_device",
            "on_device_kv_tokens": None,
            "passkey": "BLUE-FALCON-7492",
            "depth_frac": 0.25,
        },
        {
            "label": "4K_host_ram_offload",
            "target_tokens": 3840,
            "max_seq_len": 8192,
            "kv_offload": "host_ram",
            "on_device_kv_tokens": 2048,
            "passkey": "CRIMSON-ORBIT-4096",
            "depth_frac": 0.25,
        },
        {
            "label": "8K_on_device",
            "target_tokens": 7936,
            "max_seq_len": 8192,
            "kv_offload": "on_device",
            "on_device_kv_tokens": None,
            "passkey": "SILVER-COMET-3815",
            "depth_frac": 0.25,
        },
        {
            "label": "16K_host_ram_offload",
            "target_tokens": 15872,
            "max_seq_len": 16384,
            "kv_offload": "host_ram",
            "on_device_kv_tokens": 4096,
            "passkey": "AMBER-PHOENIX-9264",
            "depth_frac": 0.20,
        },
    ]

    for tier in tiers:
        print(
            f"\n  --- Long-Context Tier: {tier['label']} "
            f"(target~{tier['target_tokens']} tok, offload={tier['kv_offload']}) ---"
        )
        with DeepSeekR1E75Engine(
            model_name,
            device_id=1,
            weight_profile="bfp4_mlp",
            max_batch_size=1,
            max_seq_len=tier["max_seq_len"],
            kv_offload=tier["kv_offload"],
            on_device_kv_tokens=tier["on_device_kv_tokens"],
            attn_mode="fp32_lse",
            cache_dir=cache_dir,
        ) as eng:
            warm_ids = eng.tokenizer.encode("Warmup prompt. " * 20)
            _ = eng.generate(warm_ids[:256], max_new_tokens=2, temperature=0.0)

            ids, needle_pos = _build_needle_prompt(
                eng.tokenizer,
                tier["target_tokens"],
                tier["passkey"],
                depth_frac=tier["depth_frac"],
            )
            mon = PowerMonitor(interval_s=0.5) if measure_power else None
            if mon:
                mon.start()
            res = eng.generate(ids, max_new_tokens=36, temperature=0.0)
            pwr = mon.stop() if mon else {}
            dram = eng.dram_report()
            passed = tier["passkey"] in res.text

            rec = {
                "label": tier["label"],
                "prompt_tokens": len(ids),
                "needle_position_est": needle_pos,
                "passkey": tier["passkey"],
                "retrieved_text": res.text.strip(),
                "retrieval_passed": passed,
                "kv_offload": dram["kv_offload"],
                "on_device_kv_tokens": dram["on_device_kv_tokens"],
                "active_dev_pages_per_layer": dram["active_dev_pages_per_layer"],
                "active_host_pages_per_layer": dram["active_host_pages_per_layer"],
                "e75_active_dram_gb": dram["active_allocated_gb"],
                "e75_peak_dram_gb": dram["total_allocated_gb"],
                "host_ram_kv_mb": dram["host_ram_kv_mb"],
                "prefill_ms": round(res.prefill_ms, 2),
                "prefill_tok_s": round(res.prefill_tok_s, 2),
                "decode_ms": round(res.decode_ms, 2),
                "decode_tok_s": round(res.decode_tok_s, 2),
                "completion_tokens": res.completion_tokens,
                "power_telemetry": pwr if pwr else None,
            }
            results["needle_in_a_haystack"].append(rec)
            print(
                f"  [{tier['label']}] prompt={len(ids)} tok (needle@{needle_pos}) | "
                f"dev_pages={dram['active_dev_pages_per_layer']}, host_pages={dram['active_host_pages_per_layer']} "
                f"(e75={dram['active_allocated_gb']:.2f} GiB, host_KV={dram['host_ram_kv_mb']:.0f} MB) | "
                f"prefill={res.prefill_tok_s:.1f} tok/s ({res.prefill_ms/1000:.1f}s), "
                f"decode={res.decode_tok_s:.2f} tok/s | pass={passed} ({res.text.strip()!r})"
            )

    # Live 32K & 64K Host-RAM Paged Decode Scaling (populated pages + timed live e75 decode steps!)
    print("\n  --- Ultra-Long Context Decode Scaling (32K & 64K Host-RAM Paged KV on e75) ---")
    with DeepSeekR1E75Engine(
        model_name,
        device_id=1,
        weight_profile="bfp4_mlp",
        max_batch_size=1,
        max_seq_len=65536,
        kv_offload="host_ram",
        on_device_kv_tokens=4096,
        attn_mode="fp32_lse",
        cache_dir=cache_dir,
    ) as eng64:
        # Warmup decode kernels
        _ = eng64.prefill(eng64.tokenizer.encode("Hello"), user_id=0)
        _ = eng64.decode_step([100], cur_pos=1)

        for ctx_len in (32768, 65536):
            eng64.reset_kv_cache()
            n_total_pages = ctx_len // eng64.kv_page_size  # 32 or 64 pages
            n_host_pages = n_total_pages - 1  # keep active tail on e75 + (n_total - 1) cold pages in Host RAM
            for layer_i in range(eng64.cfg.num_layers):
                for _ in range(n_host_pages):
                    kp = torch.randn(eng64.cfg.num_kv_heads, eng64.kv_page_size, eng64.cfg.head_dim, dtype=torch.bfloat16) * 0.1
                    vp = torch.randn(eng64.cfg.num_kv_heads, eng64.kv_page_size, eng64.cfg.head_dim, dtype=torch.bfloat16) * 0.1
                    eng64.host_kv_pages[layer_i].append((kp, vp))
                eng64._host_tail_k[layer_i] = torch.zeros(
                    (eng64.cfg.num_kv_heads, eng64.kv_page_size, eng64.cfg.head_dim), dtype=torch.bfloat16
                )
                eng64._host_tail_v[layer_i] = torch.zeros(
                    (eng64.cfg.num_kv_heads, eng64.kv_page_size, eng64.cfg.head_dim), dtype=torch.bfloat16
                )
            start_pos = n_host_pages * eng64.kv_page_size
            # Warm 1 step, then time 8 live decode steps over the full 32K / 64K paged KV cache!
            _ = eng64.decode_step([100], cur_pos=start_pos)
            mon = PowerMonitor(interval_s=0.4) if measure_power else None
            if mon:
                mon.start()
            t0 = time.perf_counter()
            n_steps = 8
            cur = 100
            for st in range(n_steps):
                lg, _ = eng64.decode_step([cur], cur_pos=start_pos + 1 + st)
                cur = int(torch.argmax(lg[0]).item())
            dec_ms = (time.perf_counter() - t0) * 1000.0
            pwr = mon.stop() if mon else {}
            dram = eng64.dram_report()
            rec_u = {
                "context_tokens": ctx_len,
                "decode_steps": n_steps,
                "ms_per_step": round(dec_ms / n_steps, 2),
                "decode_tok_s": round(n_steps / (dec_ms / 1000.0), 3),
                "e75_active_dram_gb": dram["active_allocated_gb"],
                "host_ram_kv_mb": dram["host_ram_kv_mb"],
                "active_host_pages_per_layer": dram["active_host_pages_per_layer"],
                "power_telemetry": pwr if pwr else None,
            }
            results["ultra_long_decode_scaling"].append(rec_u)
            print(
                f"  [Decode @{ctx_len:,} tok] {rec_u['ms_per_step']:.1f} ms/tok ({rec_u['decode_tok_s']:.2f} tok/s) | "
                f"e75={dram['active_allocated_gb']:.2f} GiB, host_KV={dram['host_ram_kv_mb']:.0f} MB, "
                f"power={pwr.get('mean_power_w')} W"
            )
            eng64.reset_kv_cache()

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Full verification, parity, throughput, long-context & Host-RAM KV offload benchmark for DeepSeek-R1-7B on Grayskull e75."
    )
    parser.add_argument("--model", default=DEFAULT_DEEPSEEK_MODEL)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--out", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--skip-long-context", action="store_true")
    parser.add_argument("--only-long-context", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(8)
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.only_long_context and out_path.is_file():
        results: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
        results["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    else:
        results = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "architecture": {
                "family": "qwen2",
                "params_billion": 7.62,
                "num_layers": 28,
                "hidden_size": 3584,
                "intermediate_size": 18944,
                "num_attention_heads": 28,
                "num_kv_heads": 4,
                "head_dim": 128,
                "vocab_size": 152064,
                "rope_theta": 10000.0,
                "rms_norm_eps": 1e-6,
                "has_qkv_bias": True,
                "has_qk_norm": False,
                "tie_word_embeddings": False,
                "kv_kib_per_token_bf16": 56.0,
                "gguf_source_quant": "Q8_0 (8.10 GB)",
            },
            "hardware": {
                "board": "Tenstorrent Grayskull e75",
                "device_id": 1,
                "worker_grid": "11x8",
                "worker_cores": 88,
                "aiclk_fmax_mhz": 1000,
                "dram_gb": 8.0,
                "host_ram_gb": 61.95,
                "dram_type": "LPDDR4X-3200",
                "tdp_w": 56.0,
                "tt_metal_version": "v0.55.0",
            },
        }

    def _save() -> None:
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if not args.only_long_context:
        results["online_lse_cpu_equivalence"] = verify_online_lse_mathematical_equivalence()
        _save()
        results["pytorch_parity"] = run_pytorch_parity_suite(args.model, cache_dir)
        _save()
        results["throughput_and_power"] = {
            "bfp4_mlp": run_throughput_and_power_benchmark(args.model, cache_dir, measure_power=True)
        }
        _save()
    if not args.skip_long_context:
        results["long_context_and_host_ram_offload"] = run_long_context_and_offload_benchmark(
            args.model, cache_dir, measure_power=True
        )
        _save()

    print(f"\nSaved complete DeepSeek-R1-7B benchmark results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
