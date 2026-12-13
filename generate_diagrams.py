"""Generate publication-grade 300 DPI matplotlib diagrams directly from
`results/e75_qwen3_benchmark.json`.

Outputs inside `diagrams/`:
  1. e75_qwen3_architecture.png   — Native Grayskull e75 Qwen3 dataflow & DRAM layout
  2. throughput_and_latency.png   — Prefill & decode tok/s across B=1,8,16,32 vs CPU Ollama
  3. layer_pcc_and_parity.png     — Layer-by-layer PCC (bfp8 vs bfp4_mlp vs 0.6b) & parity
  4. power_and_energy.png         — Loaded tt-smi power (W), Joules/token & tok/s/W efficiency
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent
BENCH_JSON = ROOT / "results" / "e75_qwen3_benchmark.json"
DIAG_DIR = ROOT / "diagrams"

# Clean publication styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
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

COLORS = {
    "bfp8": "#1f77b4",
    "bfp4": "#ff7f0e",
    "q06b": "#2ca02c",
    "ollama": "#6c757d",
    "accent": "#d62728",
    "purple": "#7b2cbf",
    "teal": "#008080",
}


def plot_architecture(data: Dict[str, Any]) -> None:
    """Diagram 1: Native Grayskull e75 Qwen3 Dataflow & 8 GB DRAM Layout."""
    fig, (ax_flow, ax_mem) = plt.subplots(
        1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # --- Left: Native ttnn Execution Pipeline ---
    ax_flow.set_xlim(0, 10.6)
    ax_flow.set_ylim(0, 10)
    ax_flow.axis("off")
    ax_flow.set_title("Native Grayskull e75 (device_id=1, 88 Cores) Qwen3-4B Pipeline", pad=12)

    boxes = [
        (0.2, 8.7, 8.6, 0.9, "#e8f4fd", "#1f77b4",
         "Host: Local GGUF v3 Reader (Q4_K/Q6_K/F16/F32) + BPE Tokenizer + BF16 Embed Lookup"),
        (0.2, 7.4, 8.6, 0.9, "#dff6ea", "#2ca02c",
         "Input RMSNorm (ttnn.rms_norm)  ->  Fused QKV Matmul [H=2560 -> 6144] (BFP8, HiFi2)"),
        (0.2, 6.1, 8.6, 0.9, "#fff3cd", "#d97706",
         "nlp_create_qkv_heads (32Q / 8KV, hd=128)  ->  Qwen3 QK-Norm (per-head rms_norm)  ->  RoPE"),
        (0.2, 4.7, 8.6, 1.0, "#fde8e8", "#c81e1e",
         "Persistent BF16 KV Cache (fill_cache / update_cache, #12931)\n"
         "Prefill: GQA Causal SDPA (PCC 0.9994)  |  Decode B=1..32: group_attn_matmul + softmax"),
        (0.2, 3.4, 8.6, 0.9, "#dff6ea", "#2ca02c",
         "nlp_concat_heads  ->  O-Proj Matmul [4096 -> 2560]  ->  Residual Add"),
        (0.2, 2.0, 8.6, 1.0, "#ede9fe", "#6d28d9",
         "Post-Attn RMSNorm  ->  SwiGLU MLP [2560 -> 9728 -> 2560] (BFP8 or BFP4_MLP)\n"
         "Fused matmul(W_gate, activation='silu') * matmul(W_up) -> matmul(W_down) + Residual"),
        (0.2, 0.6, 8.6, 1.0, "#e2e8f0", "#334155",
         "Final RMSNorm  ->  4-Chunk LM Head [2560 -> 4 x 37,984 = 151,936 Vocab] (BFP8)\n"
         "HTTP Bridge: 127.0.0.1:11435 (/api/chat & /api/chat_batch)"),
    ]

    for (x, y, w, h, fc, ec, txt) in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax_flow.add_patch(rect)
        ax_flow.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.4, fontweight="medium")

    # Arrows between boxes
    ys = [8.7, 7.4, 6.1, 4.7, 3.4, 2.0]
    y_next = [8.3, 7.0, 5.7, 4.3, 3.0, 1.6]
    for y_top, y_bot in zip(ys, y_next):
        ax_flow.annotate(
            "", xy=(4.5, y_bot), xytext=(4.5, y_top),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.6)
        )

    # Layer loop bracket on right
    ax_flow.plot([9.05, 9.25, 9.25, 9.05], [8.25, 8.25, 2.05, 2.05], color="#64748b", lw=1.8)
    ax_flow.text(
        9.92, 5.15, "x36 Layers\n(4B)\nx28 (0.6B)\n100% On-Device",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f1f5f9", edgecolor="#94a3b8")
    )

    # --- Right: Measured 8 GB e75 DRAM Breakdown ---
    tp = data["throughput_and_power"]
    configs = []
    labels = []
    if "qwen3:4b-q4_K_M_bfp8" in tp:
        configs.append(tp["qwen3:4b-q4_K_M_bfp8"]["dram_b1_ctx1024"])
        labels.append("4B BFP8\nB=1, ctx=1024")
        configs.append(tp["qwen3:4b-q4_K_M_bfp8"]["dram_b32_ctx512"])
        labels.append("4B BFP8\nB=32, ctx=512")
    if "qwen3:4b-q4_K_M_bfp4_mlp" in tp:
        configs.append(tp["qwen3:4b-q4_K_M_bfp4_mlp"]["dram_b32_ctx512"])
        labels.append("4B BFP4-MLP\nB=32, ctx=512")
    if "qwen3:0.6b_bfp8" in tp:
        configs.append(tp["qwen3:0.6b_bfp8"]["dram_b32_ctx512"])
        labels.append("0.6B BFP8\nB=32, ctx=512")

    x_pos = np.arange(len(configs))
    buckets = [
        ("attention_weights", "Attention Weights", "#1f77b4"),
        ("mlp_weights", "MLP Weights", "#7b2cbf"),
        ("lm_head_weights", "LM Head (4-chunk)", "#ff7f0e"),
        ("kv_cache", "BF16 KV Cache", "#2ca02c"),
        ("norm_and_rope", "Norms + RoPE", "#94a3b8"),
    ]
    bottom = np.zeros(len(configs))
    for key, lbl, col in buckets:
        vals = np.array([c["breakdown_mb"].get(key, 0.0) / 1024.0 for c in configs])
        ax_mem.bar(x_pos, vals, bottom=bottom, width=0.58, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        bottom += vals

    ax_mem.axhline(8.0, color="#dc2626", linestyle="--", linewidth=1.8, label="e75 8.0 GB DRAM Limit")
    for i, tot in enumerate(bottom):
        ax_mem.text(i, tot + 0.14, f"{tot:.2f} GB", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax_mem.set_xticks(x_pos)
    ax_mem.set_xticklabels(labels, fontsize=8.8)
    ax_mem.set_ylabel("Device DRAM Allocated (GB)")
    ax_mem.set_ylim(0, 9.2)
    ax_mem.set_title("Measured Grayskull e75 DRAM Budget (8 GB Total)", pad=12)
    ax_mem.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "e75_qwen3_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_throughput_and_latency(data: Dict[str, Any]) -> None:
    """Diagram 2: Decode throughput scaling (B=1..32) + Prefill throughput vs CPU Ollama."""
    tp = data["throughput_and_power"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    # --- Panel A: Aggregate Decode tok/s across Batch Sizes ---
    ax = axes[0]
    batches = [1, 8, 16, 32]
    x = np.arange(len(batches))
    width = 0.26

    series = [
        ("qwen3:4b-q4_K_M_bfp8", "Qwen3-4B (e75 BFP8)", COLORS["bfp8"]),
        ("qwen3:4b-q4_K_M_bfp4_mlp", "Qwen3-4B (e75 BFP4-MLP)", COLORS["bfp4"]),
        ("qwen3:0.6b_bfp8", "Qwen3-0.6B (e75 BFP8)", COLORS["q06b"]),
    ]
    active_series = [(k, lbl, col) for (k, lbl, col) in series if k in tp]
    offsets = np.linspace(-width, width, len(active_series)) if len(active_series) > 1 else [0.0]

    for off, (k, lbl, col) in zip(offsets, active_series):
        vals = [tp[k]["decode_batched"][str(b)]["aggregate_tok_s"] for b in batches]
        bars = ax.bar(x + off, vals, width=width * 0.92, label=lbl, color=col, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # CPU Ollama reference line if measured
    ol_dec = (
        tp.get("qwen3:4b-q4_K_M_bfp8", {})
        .get("ollama_behavioral_parity", {})
        .get("ollama_mean_decode_tok_s")
    )
    if ol_dec:
        ax.axhline(ol_dec, color=COLORS["ollama"], linestyle="--", linewidth=1.8, label=f"CPU Ollama 4B B=1 ({ol_dec:.1f} tok/s)")

    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in batches])
    ax.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax.set_title("Batched Decode Throughput Scaling (e75)")
    ax.legend(fontsize=8.0, loc="upper left")

    # --- Panel B: Step Latency (ms/step) across Batch Sizes ---
    ax = axes[1]
    for k, lbl, col in active_series:
        lat = [tp[k]["decode_batched"][str(b)]["ms_per_step"] for b in batches]
        ax.plot(batches, lat, marker="o", linewidth=2.2, markersize=6, label=lbl, color=col)
        y_off = -15 if "bfp4" in k else 8
        for bx, ly in zip(batches, lat):
            ax.annotate(f"{ly:.0f}ms", (bx, ly), textcoords="offset points", xytext=(0, y_off), ha="center", fontsize=8, color=col, fontweight="bold")

    ax.set_xticks(batches)
    ax.set_xlabel("Concurrent Batch Size (B)")
    ax.set_ylabel("Decode Step Latency (ms / step)")
    ax.set_title("Nearly Flat Step Latency Across B=1..32")
    ax.set_ylim(0, 330)
    ax.legend(fontsize=8.2, loc="lower right")

    # --- Panel C: Prefill Throughput (S=32, 128, 256) ---
    ax = axes[2]
    seq_lens = [32, 128, 256]
    xs = np.arange(len(seq_lens))
    for off, (k, lbl, col) in zip(offsets, active_series):
        pvals = [tp[k]["prefill"][str(s)]["tok_s"] for s in seq_lens]
        bars = ax.bar(xs + off, pvals, width=width * 0.92, label=lbl, color=col, edgecolor="white")
        for bar, v in zip(bars, pvals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 5.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ol_pre = (
        tp.get("qwen3:4b-q4_K_M_bfp8", {})
        .get("ollama_behavioral_parity", {})
        .get("ollama_mean_prefill_tok_s")
    )
    if ol_pre:
        ax.axhline(ol_pre, color=COLORS["ollama"], linestyle="--", linewidth=1.8, label=f"CPU Ollama 4B Prefill ({ol_pre:.0f} tok/s)")

    ax.set_xticks(xs)
    ax.set_xticklabels([f"S={s}" for s in seq_lens])
    ax.set_ylabel("Prefill Throughput (tok/s)")
    ax.set_title("Prompt Prefill Throughput (Native Causal SDPA)")
    ax.legend(fontsize=8.0, loc="upper left")

    fig.suptitle("Tenstorrent Grayskull e75 Qwen3 — Measured Throughput & Latency", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "throughput_and_latency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_layer_pcc_and_parity(data: Dict[str, Any]) -> None:
    """Diagram 3: Layer-by-layer PCC vs PyTorch FP32 + Behavioral Parity Summary."""
    par = data["pytorch_parity"]
    fig, (ax_pcc, ax_bar) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # --- Left: Layer-by-Layer PCC Curves ---
    if "qwen3:4b-q4_K_M" in par:
        profs = par["qwen3:4b-q4_K_M"]["profiles"]
        for pname, label, col, marker in [
            ("bfp8", "Qwen3-4B e75 (BFP8, HiFi2)", COLORS["bfp8"], "o"),
            ("bfp4_mlp", "Qwen3-4B e75 (BFP4-MLP)", COLORS["bfp4"], "s"),
        ]:
            if pname not in profs:
                continue
            lp = profs[pname]["layer_pccs"]
            layers = sorted(
                [(int(k.split("_")[1]), v) for k, v in lp.items() if k.startswith("layer_")]
            )
            xs = [i for i, _ in layers]
            ys = [v for _, v in layers]
            ax_pcc.plot(xs, ys, marker=marker, markersize=4.2, linewidth=2.0, label=label, color=col)
            # Mark final_norm & logits
            fn = profs[pname]["final_norm_pcc"]
            lg = profs[pname]["logits_pcc"]
            ax_pcc.scatter([len(xs)], [fn], color=col, marker="^", s=70, zorder=5)
            ax_pcc.scatter([len(xs) + 1], [lg], color=col, marker="*", s=110, zorder=5)

    if "qwen3:0.6b" in par and "bfp8" in par["qwen3:0.6b"]["profiles"]:
        lp06 = par["qwen3:0.6b"]["profiles"]["bfp8"]["layer_pccs"]
        layers06 = sorted(
            [(int(k.split("_")[1]), v) for k, v in lp06.items() if k.startswith("layer_")]
        )
        xs06 = [i for i, _ in layers06]
        ys06 = [v for _, v in layers06]
        ax_pcc.plot(xs06, ys06, marker="d", markersize=3.8, linewidth=1.8, linestyle="--",
                    label="Qwen3-0.6B e75 (BFP8, 28L)", color=COLORS["q06b"])

    ax_pcc.axhline(0.95, color="#16a34a", linestyle=":", linewidth=1.5, label="Verified Parity Floor (PCC >= 0.95)")
    ax_pcc.set_xlabel("Transformer Layer Index (▲ = Final Norm, ★ = Output Logits)")
    ax_pcc.set_ylabel("Pearson Correlation Coefficient (PCC vs PyTorch FP32)")
    ax_pcc.set_title("Layer-by-Layer Numerical Fidelity on Grayskull e75")
    ax_pcc.set_ylim(0.80, 1.008)
    ax_pcc.legend(fontsize=8.3, loc="lower left")

    # --- Right: Summary Parity Bars (Logit PCC, Top-1-in-Top-5, Behavioral Agreement, Token Count Match) ---
    beh = data["throughput_and_power"].get("qwen3:4b-q4_K_M_bfp8", {}).get("ollama_behavioral_parity", {})
    p4_bfp8 = par.get("qwen3:4b-q4_K_M", {}).get("profiles", {}).get("bfp8", {})
    p4_bfp4 = par.get("qwen3:4b-q4_K_M", {}).get("profiles", {}).get("bfp4_mlp", {})

    metrics = [
        ("Logits PCC\n(4B BFP8)", p4_bfp8.get("logits_pcc", 0.0), COLORS["bfp8"]),
        ("Logits PCC\n(4B BFP4-MLP)", p4_bfp4.get("logits_pcc", 0.0) if p4_bfp4 else 0.0, COLORS["bfp4"]),
        ("Top-1 Match\n(4B BFP8)", 1.0 if p4_bfp8.get("top1_match") else 0.0, COLORS["teal"]),
        ("Behavioral Agree\nvs Ollama (6 tasks)", beh.get("behavioral_agreement_rate", 0.0), COLORS["q06b"]),
        ("Prompt Token\nExact Match", beh.get("prompt_token_exact_match_rate", 0.0), COLORS["purple"]),
    ]
    if not p4_bfp4:
        metrics = [m for m in metrics if "BFP4" not in m[0]]

    xm = np.arange(len(metrics))
    vals = [m[1] for m in metrics]
    cols = [m[2] for m in metrics]
    bars = ax_bar.bar(xm, vals, width=0.58, color=cols, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax_bar.set_xticks(xm)
    ax_bar.set_xticklabels([m[0] for m in metrics], fontsize=8.3)
    ax_bar.set_ylim(0, 1.13)
    ax_bar.set_ylabel("Score / Match Rate (0.0 – 1.0)")
    ax_bar.set_title("End-to-End Logit, Token & Ollama Behavioral Parity")

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "layer_pcc_and_parity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_power_and_energy(data: Dict[str, Any]) -> None:
    """Diagram 4: Live tt-smi Power (W), Joules/Token, and Tok/s/W Efficiency on e75."""
    tp = data["throughput_and_power"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))

    # --- Panel A: Power Draw (Idle vs B=1 vs B=32 Loaded) ---
    ax = axes[0]
    p_labels: List[str] = []
    p_means: List[float] = []
    p_peaks: List[float] = []
    p_cols: List[str] = []

    b8 = tp.get("qwen3:4b-q4_K_M_bfp8", {})
    if b8.get("idle_telemetry"):
        clk = int(round(b8["idle_telemetry"].get("aiclk_mhz", 250)))
        p_labels.append(f"e75 Standby\n({clk} MHz)")
        p_means.append(b8["idle_telemetry"]["power_w"])
        p_peaks.append(b8["idle_telemetry"]["power_w"])
        p_cols.append("#94a3b8")

    entries = [
        ("qwen3:4b-q4_K_M_bfp8", "decode_b1", "4B BFP8\nDecode B=1", COLORS["bfp8"]),
        ("qwen3:4b-q4_K_M_bfp8", "b32", "4B BFP8\nDecode B=32", "#0f4c81"),
        ("qwen3:4b-q4_K_M_bfp4_mlp", "b32", "4B BFP4-MLP\nDecode B=32", COLORS["bfp4"]),
        ("qwen3:0.6b_bfp8", "b32", "0.6B BFP8\nDecode B=32", COLORS["q06b"]),
    ]
    for k, mode, lbl, col in entries:
        if k not in tp:
            continue
        rec = tp[k]["decode_b1"] if mode == "decode_b1" else tp[k]["decode_batched"]["32"]
        pt = rec.get("power_telemetry") or {}
        if pt.get("mean_power_w"):
            p_labels.append(lbl)
            p_means.append(pt["mean_power_w"])
            p_peaks.append(pt.get("peak_power_w", pt["mean_power_w"]))
            p_cols.append(col)

    xp = np.arange(len(p_labels))
    bars = ax.bar(xp, p_means, width=0.55, color=p_cols, edgecolor="white", label="Mean Power (W)")
    ax.scatter(xp, p_peaks, color="#dc2626", marker="D", s=45, zorder=5, label="Peak Power (W)")
    for i, (m, pk) in enumerate(zip(p_means, p_peaks)):
        ax.text(i, max(m, pk) + 1.5, f"{m:.1f}W\n(pk {pk:.0f}W)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(56.0, color="#dc2626", linestyle="--", linewidth=1.4, label="e75 TDP Limit (56 W)")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_labels, fontsize=8.2)
    ax.set_ylabel("Board Power (Watts, tt-smi)")
    ax.set_ylim(0, 65)
    ax.set_title("Live Grayskull e75 Board Power")
    ax.legend(fontsize=7.8, loc="upper left")

    # --- Panel B: Energy per Token (Joules / token, lower is better) ---
    ax = axes[1]
    e_labels: List[str] = []
    e_vals: List[float] = []
    e_cols: List[str] = []
    for k, mode, lbl, col in entries:
        if k not in tp:
            continue
        rec = tp[k]["decode_b1"] if mode == "decode_b1" else tp[k]["decode_batched"]["32"]
        jt = rec.get("joules_per_token")
        if jt is not None:
            e_labels.append(lbl)
            e_vals.append(jt)
            e_cols.append(col)

    xe = np.arange(len(e_labels))
    bars = ax.bar(xe, e_vals, width=0.55, color=e_cols, edgecolor="white")
    for bar, v in zip(bars, e_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(e_vals) * 0.02, f"{v:.3f} J", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xe)
    ax.set_xticklabels(e_labels, fontsize=8.2)
    ax.set_ylabel("Energy per Generated Token (Joules / tok)  ↓")
    ax.set_title("Energy Cost per Token (Batching Slashes J/tok)")

    # --- Panel C: Throughput Efficiency (tok/s per Watt, higher is better) ---
    ax = axes[2]
    w_labels: List[str] = []
    w_vals: List[float] = []
    w_cols: List[str] = []
    for k, mode, lbl, col in entries:
        if k not in tp:
            continue
        rec = tp[k]["decode_b1"] if mode == "decode_b1" else tp[k]["decode_batched"]["32"]
        tpw = rec.get("tok_s_per_watt")
        if tpw is not None:
            w_labels.append(lbl)
            w_vals.append(tpw)
            w_cols.append(col)

    xw = np.arange(len(w_labels))
    bars = ax.bar(xw, w_vals, width=0.55, color=w_cols, edgecolor="white")
    for bar, v in zip(bars, w_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(w_vals) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xw)
    ax.set_xticklabels(w_labels, fontsize=8.2)
    ax.set_ylabel("Efficiency (tok/s / Watt)  ↑")
    ax.set_title("Decode Throughput per Watt on e75")

    fig.suptitle("Grayskull e75 Live Telemetry (tt-smi) — Power & Energy Efficiency", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "power_and_energy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if not BENCH_JSON.is_file():
        raise FileNotFoundError(f"Missing benchmark JSON at {BENCH_JSON}. Run benchmark_e75_qwen3.py first.")
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    plot_architecture(data)
    plot_throughput_and_latency(data)
    plot_layer_pcc_and_parity(data)
    plot_power_and_energy(data)
    for png in sorted(DIAG_DIR.glob("*.png")):
        print(f"Generated {png} ({png.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
