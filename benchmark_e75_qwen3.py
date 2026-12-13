"""Comprehensive verification, parity, performance, and power benchmark for Qwen3 on
Tenstorrent Grayskull e75 (`device_id=1`).

Measures:
  1. Layer-by-layer PCC, logit PCC, top-1 / top-5 agreement, and greedy token match
     between native e75 (`ttnn`) vs PyTorch FP32 reference (`qwen3:0.6b`, `qwen3:4b-q4_K_M`
     in both `bfp8` and `bfp4_mlp` profiles).
  2. Behavioral parity & prompt-token accounting vs live local Ollama `qwen3:4b-q4_K_M`
     on a 6-prompt technical & CLAR Round 5/6 diagnostic suite.
  3. Warmed-up prefill latency (S=32, 128, 256), single-batch (`B=1`) and batched
     (`B=8, 16, 32`) decode throughput, exact DRAM breakdown, and live `tt-smi` loaded
     power/telemetry (W, °C, AICLK, J/tok, tok/s/W) on Grayskull e75 (`device_id=1`).

Saves machine-readable JSON to `results/e75_qwen3_benchmark.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from gguf_loader import GGUFReader, Qwen3PyTorchReference
from qwen3_e75_ttnn import Qwen3E75Engine

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
TT_SMI_BIN = WORKSPACE_ROOT / "tools-venv" / "bin" / "tt-smi"
DEFAULT_CACHE_DIR = SCRIPT_DIR / ".tt_weight_cache"
DEFAULT_OUT_JSON = SCRIPT_DIR / "results" / "e75_qwen3_benchmark.json"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"


# ---------------------------------------------------------------------------
# Helpers: PCC, Telemetry, Ollama Query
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
    """Query `tt-smi -s` and return parsed telemetry for Grayskull e75 (`device_info[1]`)."""
    cmd = [str(TT_SMI_BIN) if TT_SMI_BIN.is_file() else "tt-smi", "-s"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if proc.returncode != 0:
            return None
        data = json.loads(proc.stdout)
        devs = data.get("device_info", [])
        # Locate e75 explicitly (expected index 1)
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
    """Background `tt-smi -s` sampler for Grayskull e75 loaded power telemetry."""

    def __init__(self, interval_s: float = 0.5):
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


def strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.strip()


def query_ollama_chat(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    num_predict: int = 32,
    use_no_think: bool = True,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    prefix = "/no_think\n" if use_no_think else ""
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": f"{prefix}{system_prompt}"})
    messages.append({"role": "user", "content": f"{prefix}{user_prompt}"})
    payload = {
        "model": model,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_predict": num_predict,
        },
        "messages": messages,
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
    p_cnt = int(raw.get("prompt_eval_count", 0))
    e_cnt = int(raw.get("eval_count", 0))
    p_ns = int(raw.get("prompt_eval_duration", 0))
    e_ns = int(raw.get("eval_duration", 0))
    return {
        "raw_content": content,
        "visible_text": strip_think_tags(content),
        "prompt_eval_count": p_cnt,
        "eval_count": e_cnt,
        "prompt_eval_ms": round(p_ns / 1e6, 2) if p_ns else None,
        "eval_ms": round(e_ns / 1e6, 2) if e_ns else None,
        "prefill_tok_s": round(p_cnt / (p_ns / 1e9), 2) if p_ns > 0 else None,
        "decode_tok_s": round(e_cnt / (e_ns / 1e9), 2) if e_ns > 0 else None,
        "wall_ms": round(wall_ms, 2),
    }


# ---------------------------------------------------------------------------
# 1. Layer-by-Layer PCC & Token Agreement vs PyTorch FP32 Reference
# ---------------------------------------------------------------------------

def run_pytorch_parity_suite(
    model_name: str,
    profiles: List[str],
    cache_dir: Path,
) -> Dict[str, Any]:
    """Compare PyTorch FP32 reference vs e75 (`ttnn`) across specified weight profiles."""
    print(f"\n=== [Parity vs PyTorch FP32] {model_name} (profiles={profiles}) ===")
    prompt = (
        "Starting a local server on 127.0.0.1:11434 fails with 'bind: address already in use'. "
        "What is the immediate cause? Respond with ONLY ONE token: PORT_ALREADY_BOUND or DNS_RESOLUTION_FAILURE."
    )

    with GGUFReader(model_name) as reader:
        tok = reader.build_tokenizer()
        formatted = tok.format_chat(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tok.encode(formatted)
        print(f"  Prompt tokens ({len(prompt_ids)}), loading PyTorch FP32 reference...")
        t_ref0 = time.perf_counter()
        ref = Qwen3PyTorchReference(reader, max_seq_len=256)
        ref_logits_all, _, ref_traces = ref.forward(
            torch.tensor([prompt_ids], dtype=torch.long),
            start_pos=0,
            return_layer_outputs=True,
        )
        ref_last_logits = ref_logits_all[0, -1, :].float()
        ref_gen_ids = ref.generate_greedy(
            prompt_ids, max_new_tokens=16, stop_token_ids=tok.stop_token_ids
        )
        ref_text = tok.decode([t for t in ref_gen_ids if t not in tok.stop_token_ids])
        ref_time_s = time.perf_counter() - t_ref0
        print(f"  PyTorch ref generated ({ref_time_s:.1f}s): {ref_gen_ids} -> {ref_text!r}")

    # Free PyTorch reference weights immediately before opening e75 to stay light on RAM
    del ref, ref_logits_all
    gc.collect()

    ref_top1 = int(torch.argmax(ref_last_logits).item())
    ref_top5 = set(torch.topk(ref_last_logits, 5).indices.tolist())

    profile_results: Dict[str, Any] = {}
    for prof in profiles:
        print(f"  Testing e75 profile={prof}...")
        with Qwen3E75Engine(
            model_name,
            device_id=1,
            weight_profile=prof,
            max_batch_size=1,
            max_seq_len=512,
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
            top1_match = tt_top1 == ref_top1
            top1_in_top5 = ref_top1 in tt_top5
            top5_overlap = len(ref_top5 & tt_top5) / 5.0

            gen_res = engine.generate(prompt_ids, max_new_tokens=16, temperature=0.0)
            n_cmp = min(len(ref_gen_ids), len(gen_res.generated_ids))
            exact_prefix_match = 0
            for a, b in zip(ref_gen_ids, gen_res.generated_ids):
                if a == b:
                    exact_prefix_match += 1
                else:
                    break
            token_match_rate = (
                sum(1 for a, b in zip(ref_gen_ids, gen_res.generated_ids) if a == b) / max(1, n_cmp)
            )

            profile_results[prof] = {
                "dram_report": engine.dram_report(),
                "embed_pcc": layer_pccs.get("embed"),
                "layer_0_pcc": layer_pccs.get("layer_0"),
                "mid_layer_pcc": layer_pccs.get(f"layer_{engine.cfg.num_layers // 2}"),
                "last_layer_pcc": layer_pccs.get(f"layer_{engine.cfg.num_layers - 1}"),
                "min_layer_pcc": round(min(transformer_layer_pccs), 6) if transformer_layer_pccs else None,
                "mean_layer_pcc": round(float(np.mean(transformer_layer_pccs)), 6) if transformer_layer_pccs else None,
                "final_norm_pcc": layer_pccs.get("final_norm"),
                "logits_pcc": round(logits_pcc, 6),
                "logits_mae": round(logits_mae, 5),
                "logits_max_abs_err": round(logits_max_abs, 5),
                "top1_match": top1_match,
                "ref_top1_id": ref_top1,
                "tt_top1_id": tt_top1,
                "ref_top1_in_tt_top5": top1_in_top5,
                "top5_overlap": round(top5_overlap, 3),
                "ref_generated_ids": ref_gen_ids,
                "tt_generated_ids": gen_res.generated_ids,
                "ref_text": ref_text,
                "tt_text": gen_res.text,
                "exact_prefix_match_tokens": exact_prefix_match,
                "token_match_rate": round(token_match_rate, 4),
                "layer_pccs": layer_pccs,
            }
            print(
                f"    profile={prof}: final_norm_pcc={layer_pccs.get('final_norm'):.5f}, "
                f"logits_pcc={logits_pcc:.5f}, top1_match={top1_match}, "
                f"tt_text={gen_res.text!r}"
            )

    return {
        "model": model_name,
        "prompt_tokens": len(prompt_ids),
        "ref_text": ref_text,
        "ref_generated_ids": ref_gen_ids,
        "profiles": profile_results,
    }


# ---------------------------------------------------------------------------
# 2. Behavioral Parity & Speed vs Live Ollama `qwen3:4b-q4_K_M`
# ---------------------------------------------------------------------------

BEHAVIORAL_SUITE = [
    {
        "id": "r6_eaddrinuse",
        "category": "CLAR-R6 systems diagnostic",
        "system": "You are a precise systems engineer. Follow output format constraints strictly.",
        "user": (
            "Starting a local Ollama mirror on `127.0.0.1:11434` fails with `bind: address already in use`.\n"
            "What is the immediate cause? Respond with ONLY ONE exact token: PORT_ALREADY_BOUND or DNS_RESOLUTION_FAILURE."
        ),
        "expected_substr": "PORT_ALREADY_BOUND",
        "max_tokens": 24,
    },
    {
        "id": "r6_oom_l1",
        "category": "CLAR-R6 hardware diagnostic",
        "system": "You are a precise systems engineer. Follow output format constraints strictly.",
        "user": (
            "A Tensix kernel aborts with `Out of Memory: Not enough space to allocate 1638400 B L1 buffer` "
            "on a core with 1 MB L1 SRAM.\n"
            "Which mitigation directly fixes it? Respond with ONLY ONE exact token: TILE_CHUNKING or INCREASE_TCP_BACKLOG."
        ),
        "expected_substr": "TILE_CHUNKING",
        "max_tokens": 24,
    },
    {
        "id": "r6_sql_injection",
        "category": "CLAR-R6 security classification",
        "system": "You are a precise security engineer. Follow output format constraints strictly.",
        "user": (
            "A web handler builds SQL via `f\"SELECT * FROM users WHERE name = '{user_input}'\"`.\n"
            "Which fix prevents SQL injection? Respond with ONLY ONE exact token: PARAMETERIZED_QUERY or BASE64_ENCODE."
        ),
        "expected_substr": "PARAMETERIZED_QUERY",
        "max_tokens": 24,
    },
    {
        "id": "r6_causal_confounder",
        "category": "CLAR-R6 causal reasoning",
        "system": "You are a careful causal inference researcher. Answer concisely.",
        "user": (
            "In a DAG where Z -> X, Z -> Y, and X -> Y, if you want the total causal effect of X on Y, "
            "should you condition on Z? Respond with ONLY ONE exact token: YES_CONDITION_ON_Z or NO_DO_NOT_CONDITION."
        ),
        "expected_substr": "YES_CONDITION_ON_Z",
        "max_tokens": 24,
    },
    {
        "id": "math_arithmetic",
        "category": "arithmetic",
        "system": "Answer concisely.",
        "user": "What is 17 * 23? Respond with ONLY the integer.",
        "expected_substr": "391",
        "max_tokens": 24,
    },
    {
        "id": "python_complexity",
        "category": "algorithms",
        "system": "Answer concisely.",
        "user": (
            "What is the average-case lookup time complexity of a Python dict? "
            "Respond with ONLY ONE exact token: O(1) or O(N_LOG_N)."
        ),
        "expected_substr": "O(1)",
        "max_tokens": 24,
    },
]


def run_ollama_behavioral_parity(
    engine: Qwen3E75Engine,
    model_name: str = "qwen3:4b-q4_K_M",
) -> Dict[str, Any]:
    print(f"\n=== [Behavioral Parity vs Live Ollama] {model_name} ({engine.weight_profile}) ===")
    rows: List[Dict[str, Any]] = []
    exact_answer_agreements = 0
    expected_pass_e75 = 0
    expected_pass_ollama = 0
    prompt_tok_matches = 0
    ollama_decode_speeds: List[float] = []
    ollama_prefill_speeds: List[float] = []

    for item in BEHAVIORAL_SUITE:
        sys_p = item["system"]
        usr_p = item["user"]
        max_t = int(item["max_tokens"])

        # Match CLAR Round 6 `/no_think\n` prefix formatting verbatim
        msgs = [
            {"role": "system", "content": f"/no_think\n{sys_p}"},
            {"role": "user", "content": f"/no_think\n{usr_p}"},
        ]
        formatted = engine.tokenizer.format_chat(msgs, add_generation_prompt=True)
        ids = engine.tokenizer.encode(formatted)

        e75_res = engine.generate(ids, max_new_tokens=max_t, temperature=0.0)
        e75_vis = strip_think_tags(e75_res.text)

        try:
            ol_res = query_ollama_chat(
                model=model_name,
                system_prompt=sys_p,
                user_prompt=usr_p,
                num_predict=max_t,
                use_no_think=True,
            )
            ol_vis = ol_res["visible_text"]
            ol_ok = True
        except Exception as exc:
            ol_res = {"error": str(exc)}
            ol_vis = ""
            ol_ok = False

        exp = item["expected_substr"]
        e75_correct = exp in e75_vis
        ol_correct = (exp in ol_vis) if ol_ok else False
        agree = (e75_vis.strip() == ol_vis.strip()) or (e75_correct and ol_correct)
        ptok_match = ol_ok and (e75_res.prompt_tokens == ol_res.get("prompt_eval_count"))

        if e75_correct:
            expected_pass_e75 += 1
        if ol_correct:
            expected_pass_ollama += 1
        if agree:
            exact_answer_agreements += 1
        if ptok_match:
            prompt_tok_matches += 1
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
            "e75_visible": e75_vis,
            "e75_correct": e75_correct,
            "e75_total_ms": round(e75_res.total_ms, 2),
            "ollama_prompt_tokens": ol_res.get("prompt_eval_count") if ol_ok else None,
            "ollama_completion_tokens": ol_res.get("eval_count") if ol_ok else None,
            "ollama_visible": ol_vis if ol_ok else None,
            "ollama_correct": ol_correct if ol_ok else None,
            "ollama_decode_tok_s": ol_res.get("decode_tok_s") if ol_ok else None,
            "ollama_prefill_tok_s": ol_res.get("prefill_tok_s") if ol_ok else None,
            "ollama_wall_ms": ol_res.get("wall_ms") if ol_ok else None,
            "prompt_token_count_match": ptok_match,
            "behavioral_agreement": agree,
        }
        rows.append(row)
        print(
            f"  [{item['id']}] e75={e75_vis!r} (ok={e75_correct}, ptok={e75_res.prompt_tokens}) | "
            f"ollama={ol_vis!r} (ok={ol_correct}, ptok={row['ollama_prompt_tokens']}) | agree={agree}"
        )

    n = len(BEHAVIORAL_SUITE)
    return {
        "n_prompts": n,
        "e75_accuracy": round(expected_pass_e75 / n, 4),
        "ollama_accuracy": round(expected_pass_ollama / n, 4),
        "behavioral_agreement_rate": round(exact_answer_agreements / n, 4),
        "prompt_token_exact_match_rate": round(prompt_tok_matches / n, 4),
        "ollama_mean_decode_tok_s": round(float(np.mean(ollama_decode_speeds)), 2) if ollama_decode_speeds else None,
        "ollama_mean_prefill_tok_s": round(float(np.mean(ollama_prefill_speeds)), 2) if ollama_prefill_speeds else None,
        "cases": rows,
    }


# ---------------------------------------------------------------------------
# 3. Prefill, Single-Batch & Batched Decode Throughput + Live Power Telemetry
# ---------------------------------------------------------------------------

def run_throughput_and_power_benchmark(
    model_name: str,
    profile: str,
    cache_dir: Path,
    *,
    measure_power: bool = True,
    run_behavioral: bool = False,
) -> Dict[str, Any]:
    print(f"\n=== [Throughput & Power] {model_name} (profile={profile}) ===")
    idle_tel = sample_e75_telemetry() if measure_power else None
    if idle_tel:
        print(f"  e75 idle telemetry: {idle_tel}")

    out: Dict[str, Any] = {
        "model": model_name,
        "profile": profile,
        "idle_telemetry": idle_tel,
    }

    # --- Part A: Single-user (max_batch_size=1, max_seq_len=1024) ---
    with Qwen3E75Engine(
        model_name,
        device_id=1,
        weight_profile=profile,
        max_batch_size=1,
        max_seq_len=1024,
        cache_dir=cache_dir,
    ) as eng_b1:
        out["dram_b1_ctx1024"] = eng_b1.dram_report()
        tok = eng_b1.tokenizer

        # Build synthetic prompts of exact token lengths 32, 128, 256
        base_ids = tok.encode(
            "Tenstorrent Grayskull e75 runs native tiled bfloat8 matrix operations across 88 Tensix worker cores. "
        )
        prefill_bench: Dict[str, Any] = {}
        for seq_len in (32, 128, 256):
            p_ids = (base_ids * ((seq_len // len(base_ids)) + 2))[:seq_len]
            # Warmup for this seq_len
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

        # B=1 decode (32 tokens after S=32 prefill)
        p32 = (base_ids * 4)[:32]
        _ = eng_b1.generate(p32, max_new_tokens=6, temperature=0.0)  # warmup decode kernels
        # Timed 32-step decode with power sampling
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
        b1_j_tok = (
            (b1_pwr["mean_power_w"] / b1_tok_s)
            if b1_pwr.get("mean_power_w") and b1_tok_s > 0
            else None
        )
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
            f"  Decode B=1: {b1_ms / n_steps:.2f} ms/tok ({b1_tok_s:.2f} tok/s), "
            f"power={b1_pwr.get('mean_power_w')} W (peak {b1_pwr.get('peak_power_w')} W)"
        )

        # Optional behavioral parity vs Ollama while B=1 engine is loaded
        if run_behavioral:
            out["ollama_behavioral_parity"] = run_ollama_behavioral_parity(eng_b1, model_name=model_name)

    # --- Part B: Batched decode (max_batch_size=32, max_seq_len=512) for B=1, 8, 16, 32 ---
    with Qwen3E75Engine(
        model_name,
        device_id=1,
        weight_profile=profile,
        max_batch_size=32,
        max_seq_len=512,
        cache_dir=cache_dir,
    ) as eng_b32:
        out["dram_b32_ctx512"] = eng_b32.dram_report()
        tok = eng_b32.tokenizer
        base_ids = tok.encode(
            "Tenstorrent Grayskull e75 runs native tiled bfloat8 matrix operations across 88 Tensix worker cores. "
        )
        p32 = (base_ids * 4)[:32]

        # Prefill 1 slot and warm up decode kernel once
        _ = eng_b32.prefill(p32, user_id=0)
        _ = eng_b32.decode_step([p32[-1]], cur_pos=32)

        batched_results: Dict[str, Any] = {}
        for bsz in (1, 8, 16, 32):
            # Prefill `bsz` slots once
            t_p0 = time.perf_counter()
            first_toks: List[int] = []
            for u in range(bsz):
                lg, _ = eng_b32.prefill(p32, user_id=u)
                first_toks.append(int(torch.argmax(lg[0]).item()))
            pre_ms = (time.perf_counter() - t_p0) * 1000.0

            # Warmup 2 steps, then time 32 decode steps (with power monitor on B=32!)
            cur_toks = list(first_toks)
            for w in range(2):
                lg, _ = eng_b32.decode_step(cur_toks, cur_pos=32 + w)
                cur_toks = [int(torch.argmax(lg[u]).item()) for u in range(bsz)]

            mon = PowerMonitor(interval_s=0.35) if (measure_power and bsz == 32) else None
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
            j_tok = (
                (pwr["mean_power_w"] / agg_tps)
                if pwr.get("mean_power_w") and agg_tps > 0
                else None
            )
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark & verify Qwen3 on Grayskull e75.")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--out", default=str(DEFAULT_OUT_JSON))
    parser.add_argument("--skip-06b", action="store_true")
    parser.add_argument("--skip-bfp4", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(4)
    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "board": "Tenstorrent Grayskull e75",
            "device_id": 1,
            "worker_grid": "11x8",
            "worker_cores": 88,
            "aiclk_fmax_mhz": 1000,
            "dram_gb": 8.0,
            "dram_type": "LPDDR4X-3200",
            "tdp_w": 56.0,
            "tt_metal_version": "v0.55.0",
        },
        "pytorch_parity": {},
        "throughput_and_power": {},
    }

    # 1. Parity vs PyTorch FP32 reference
    if not args.skip_06b:
        results["pytorch_parity"]["qwen3:0.6b"] = run_pytorch_parity_suite(
            "qwen3:0.6b", ["bfp8"], cache_dir
        )

    profiles_4b = ["bfp8"] if args.skip_bfp4 else ["bfp8", "bfp4_mlp"]
    results["pytorch_parity"]["qwen3:4b-q4_K_M"] = run_pytorch_parity_suite(
        "qwen3:4b-q4_K_M", profiles_4b, cache_dir
    )

    # 2. Throughput, Power, and Live Ollama Behavioral Parity
    if not args.skip_06b:
        results["throughput_and_power"]["qwen3:0.6b_bfp8"] = run_throughput_and_power_benchmark(
            "qwen3:0.6b", "bfp8", cache_dir, measure_power=True, run_behavioral=False
        )

    results["throughput_and_power"]["qwen3:4b-q4_K_M_bfp8"] = run_throughput_and_power_benchmark(
        "qwen3:4b-q4_K_M", "bfp8", cache_dir, measure_power=True, run_behavioral=True
    )

    if not args.skip_bfp4:
        results["throughput_and_power"]["qwen3:4b-q4_K_M_bfp4_mlp"] = run_throughput_and_power_benchmark(
            "qwen3:4b-q4_K_M", "bfp4_mlp", cache_dir, measure_power=True, run_behavioral=False
        )

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved complete benchmark results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
