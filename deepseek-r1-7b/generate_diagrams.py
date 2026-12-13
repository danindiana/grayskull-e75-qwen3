"""Generate publication-grade 300 DPI matplotlib diagrams directly from
`results/e75_deepseek_r1_7b_benchmark.json`.

Outputs inside `diagrams/`:
  1. deepseek_e75_architecture.png        — Native e75 Qwen2/DeepSeek-R1-7B dataflow & 8 GiB DRAM layout
  2. deepseek_throughput_and_latency.png  — Prefill & decode tok/s across B=1,8,16,32 vs CPU Ollama
  3. deepseek_layer_pcc_and_parity.png    — Layer-by-layer PCC (bfp8 vs bfp4_mlp, SDPA vs FP32-LSE) & parity
  4. deepseek_power_and_energy.png        — Loaded tt-smi power (W), Joules/token & tok/s/W efficiency
  5. deepseek_long_context_offload.png    — 4K/8K/16K/32K chunked prefill, Host-RAM KV offload & Needle recall
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
BENCH_JSON = ROOT / "results" / "e75_deepseek_r1_7b_benchmark.json"
DIAG_DIR = ROOT / "diagrams"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.6,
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
    "bfp8_sdpa": "#6baed6",
    "bfp4_lse": "#ff7f0e",
    "bfp4_sdpa": "#d62728",
    "ollama": "#6c757d",
    "green": "#2ca02c",
    "purple": "#7b2cbf",
    "teal": "#008080",
    "navy": "#0f4c81",
}


def plot_architecture(data: Dict[str, Any]) -> None:
    """Diagram 1: Native Grayskull e75 DeepSeek-R1-7B (Qwen2) Dataflow & 8 GiB DRAM Layout."""
    fig, (ax_flow, ax_mem) = plt.subplots(
        1, 2, figsize=(15.5, 7.0), gridspec_kw={"width_ratios": [1.45, 1.05]}
    )

    ax_flow.set_xlim(0, 10.7)
    ax_flow.set_ylim(0, 10)
    ax_flow.axis("off")
    ax_flow.set_title(
        "Native Grayskull e75 (device_id=1, 88 Cores) DeepSeek-R1-Distill-Qwen-7B Pipeline",
        pad=12,
    )

    boxes = [
        (0.2, 8.7, 8.6, 0.92, "#e8f4fd", "#1f77b4",
         "Host: Local Ollama Q8_0 GGUF (8.10 GB) + DeepSeek-R1 BPE + BF16 Embed Lookup (0 GB DRAM)"),
        (0.2, 7.4, 8.6, 0.92, "#dff6ea", "#2ca02c",
         "Input RMSNorm (eps=1e-6)  ->  Fused QKV Linear [3584 -> 4608] + Qwen2 QKV Bias (BFP8, HiFi2)"),
        (0.2, 6.1, 8.6, 0.92, "#fff3cd", "#d97706",
         "nlp_create_qkv_heads (28Q / 4KV, hd=128, NO QK-Norm)  ->  RoPE (theta=10,000, up to 64K)"),
        (0.2, 4.7, 8.6, 1.02, "#fde8e8", "#c81e1e",
         "Paged BF16 KV Cache (56 KiB/tok = 2.57x smaller than Qwen3-4B) + Host-RAM Cold Offload\n"
         "Chunked Prefill (C=256) + Exact Online-Softmax LSE | Batched B=1..32: group_attn_matmul"),
        (0.2, 3.4, 8.6, 0.92, "#dff6ea", "#2ca02c",
         "nlp_concat_heads  ->  O-Proj Matmul [3584 -> 3584] (BFP8)  ->  Residual Add"),
        (0.2, 2.0, 8.6, 1.02, "#ede9fe", "#6d28d9",
         "Post-Attn RMSNorm  ->  SwiGLU MLP [3584 -> 18,944 -> 3584] (BFP4_B: 2.99 GiB vs 5.64 GiB BFP8)\n"
         "Fused matmul(W_gate, activation='silu') * matmul(W_up) -> matmul(W_down) + Residual"),
        (0.2, 0.55, 8.6, 1.05, "#e2e8f0", "#334155",
         "Final RMSNorm  ->  Untied 4-Chunk LM Head [3584 -> 4 x 38,016 = 152,064 Vocab] (BFP8)\n"
         "<think>...</think> Parser + Ollama-Compatible HTTP Server on 127.0.0.1:11436"),
    ]

    for (x, y, w, h, fc, ec, txt) in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax_flow.add_patch(rect)
        ax_flow.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.2, fontweight="medium")

    ys = [8.7, 7.4, 6.1, 4.7, 3.4, 2.0]
    y_next = [8.32, 7.02, 5.72, 4.32, 3.02, 1.6]
    for y_top, y_bot in zip(ys, y_next):
        ax_flow.annotate(
            "", xy=(4.5, y_bot), xytext=(4.5, y_top),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.6),
        )

    ax_flow.plot([9.05, 9.25, 9.25, 9.05], [8.25, 8.25, 2.05, 2.05], color="#64748b", lw=1.8)
    ax_flow.text(
        9.96, 5.15, "x28 Layers\n7.62B Params\nQwen2 Arch\n100% Weights\nOn-Device",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f1f5f9", edgecolor="#94a3b8"),
    )

    # --- Right: Measured 8 GiB e75 DRAM Breakdown across key configs ---
    tp = data["throughput_and_power"]["bfp4_mlp"]
    lc_chk = data.get("long_context_and_host_ram_offload", {}).get("dram_capacity_checks", {})
    par_profs = data.get("pytorch_parity", {}).get("profiles", {})

    configs: List[Dict[str, Any]] = []
    labels: List[str] = []

    if "dram_b1_ctx1024" in tp:
        configs.append(tp["dram_b1_ctx1024"])
        labels.append("bfp4_mlp\nB=1, 1K")
    if "b1_ctx16384_on_device" in lc_chk:
        configs.append(lc_chk["b1_ctx16384_on_device"])
        labels.append("bfp4_mlp\nB=1, 16K\n(on-dev)")
    if "b1_ctx32768_on_device" in lc_chk:
        configs.append(lc_chk["b1_ctx32768_on_device"])
        labels.append("bfp4_mlp\nB=1, 32K\n(on-dev)")
    if "dram_b32_ctx512" in tp:
        configs.append(tp["dram_b32_ctx512"])
        labels.append("bfp4_mlp\nB=32, 512")
    if "bfp8_fp32_lse" in par_profs and "dram_report" in par_profs["bfp8_fp32_lse"]:
        configs.append(par_profs["bfp8_fp32_lse"]["dram_report"])
        labels.append("bfp8\nB=1, 512\n(ablation)")

    x_pos = np.arange(len(configs))
    buckets = [
        ("attention_weights", "Attention Weights (BFP8)", "#1f77b4"),
        ("mlp_weights", "MLP Weights (BFP4 / BFP8)", "#7b2cbf"),
        ("lm_head_weights", "Untied LM Head (4-chunk)", "#ff7f0e"),
        ("kv_cache", "BF16 KV Cache (56 KiB/tok)", "#2ca02c"),
        ("norm_bias_and_rope", "Norms + QKV Bias + RoPE", "#94a3b8"),
    ]
    bottom = np.zeros(len(configs))
    for key, lbl, col in buckets:
        vals = np.array([c["breakdown_mb"].get(key, 0.0) / 1024.0 for c in configs])
        ax_mem.bar(x_pos, vals, bottom=bottom, width=0.58, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        bottom += vals

    ax_mem.axhline(8.0, color="#dc2626", linestyle="--", linewidth=1.8, label="e75 8.0 GiB DRAM Limit")
    for i, tot in enumerate(bottom):
        ax_mem.text(i, tot + 0.14, f"{tot:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    ax_mem.set_xticks(x_pos)
    ax_mem.set_xticklabels(labels, fontsize=8.2)
    ax_mem.set_ylabel("Device DRAM Allocated (GiB)")
    ax_mem.set_ylim(0, 9.4)
    ax_mem.set_title("Measured Grayskull e75 DRAM Budget (8.0 GiB Total)", pad=12)
    ax_mem.legend(loc="upper left", fontsize=7.8, framealpha=0.93)

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "deepseek_e75_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_throughput_and_latency(data: Dict[str, Any]) -> None:
    """Diagram 2: Prefill & Decode Throughput Scaling (B=1..32) vs Live CPU Ollama."""
    tp = data["throughput_and_power"]["bfp4_mlp"]
    beh = tp.get("ollama_behavioral_parity", {})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    batches = [1, 8, 16, 32]
    x = np.arange(len(batches))

    # --- Panel A: Aggregate Decode tok/s ---
    ax = axes[0]
    vals = [tp["decode_batched"][str(b)]["aggregate_tok_s"] for b in batches]
    bar_cols = [COLORS["bfp4_lse"], "#e66c00", "#c95300", COLORS["navy"]]
    bars = ax.bar(x, vals, width=0.56, color=bar_cols, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(vals) * 0.025,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ol_dec = beh.get("ollama_mean_decode_tok_s")
    if ol_dec:
        ax.axhline(
            ol_dec,
            color=COLORS["ollama"],
            linestyle="--",
            linewidth=1.9,
            label=f"CPU Ollama 7B Q8_0 B=1 ({ol_dec:.2f} tok/s)",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in batches])
    ax.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax.set_ylim(0, max(vals) * 1.24)
    ax.set_title("Batched Decode Scaling (bfp4_mlp, e75)")
    ax.legend(fontsize=8.2, loc="upper left")

    # --- Panel B: Step Latency (ms/step) ---
    ax = axes[1]
    lat = [tp["decode_batched"][str(b)]["ms_per_step"] for b in batches]
    b1_solo = tp["decode_b1"]["ms_per_step"]
    ax.plot(
        batches,
        lat,
        marker="o",
        linewidth=2.3,
        markersize=7,
        color=COLORS["bfp4_lse"],
        label="Batched Engine (group_attn_matmul)",
    )
    ax.scatter(
        [1],
        [b1_solo],
        color=COLORS["bfp8"],
        marker="s",
        s=75,
        zorder=5,
        label=f"Single-User Engine B=1 ({b1_solo:.0f} ms)",
    )
    for bx, ly in zip(batches, lat):
        ax.annotate(
            f"{ly:.0f} ms",
            (bx, ly),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.4,
            color="#b45309",
            fontweight="bold",
        )
    ax.set_xticks(batches)
    ax.set_xlabel("Concurrent Batch Size (B)")
    ax.set_ylabel("Decode Step Latency (ms / step)")
    ax.set_ylim(0, max(lat) * 1.32)
    ax.set_title("Nearly Flat Step Latency Across B=1..32")
    ax.legend(fontsize=8.2, loc="lower right")

    # --- Panel C: Prefill Throughput (S=32, 128, 256) ---
    ax = axes[2]
    seq_lens = [32, 128, 256]
    xs = np.arange(len(seq_lens))
    pvals = [tp["prefill"][str(s)]["tok_s"] for s in seq_lens]
    p_cols = [COLORS["teal"], "#0d9488", COLORS["green"]]
    bars = ax.bar(xs, pvals, width=0.52, color=p_cols, edgecolor="white")
    for bar, v in zip(bars, pvals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(pvals) * 0.025,
            f"{v:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ol_pre = beh.get("ollama_mean_prefill_tok_s")
    if ol_pre:
        ax.axhline(
            ol_pre,
            color=COLORS["ollama"],
            linestyle="--",
            linewidth=1.9,
            label=f"CPU Ollama 7B Q8_0 Prefill ({ol_pre:.1f} tok/s)",
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([f"S={s}" for s in seq_lens])
    ax.set_ylabel("Prefill Throughput (tok/s)")
    ax.set_ylim(0, max(pvals) * 1.24)
    ax.set_title("Prompt Prefill Throughput (GQA 28Q/4KV SDPA)")
    ax.legend(fontsize=8.2, loc="upper left")

    fig.suptitle(
        "Tenstorrent Grayskull e75 DeepSeek-R1-Distill-Qwen-7B — Measured Throughput & Latency",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "deepseek_throughput_and_latency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_layer_pcc_and_parity(data: Dict[str, Any]) -> None:
    """Diagram 3: Layer-by-layer PCC vs PyTorch FP32 + End-to-End Parity Summary."""
    par_profs = data["pytorch_parity"]["profiles"]
    beh = data["throughput_and_power"]["bfp4_mlp"].get("ollama_behavioral_parity", {})
    fig, (ax_pcc, ax_bar) = plt.subplots(
        1, 2, figsize=(15.2, 5.6), gridspec_kw={"width_ratios": [1.45, 1.05]}
    )

    min_y = 0.85
    specs = [
        ("bfp8_fp32_lse", "BFP8 + FP32-LSE (B=1 ablation)", COLORS["bfp8"], "o", "-"),
        ("bfp8_on_device", "BFP8 + On-Device SDPA (B=1)", COLORS["bfp8_sdpa"], "v", "--"),
        ("bfp4_mlp_fp32_lse", "BFP4-MLP + FP32-LSE (default B=1)", COLORS["bfp4_lse"], "s", "-"),
        ("bfp4_mlp_on_device", "BFP4-MLP + On-Device SDPA", COLORS["bfp4_sdpa"], "^", "--"),
    ]
    for pname, label, col, marker, ls in specs:
        prof = par_profs.get(pname)
        if not prof or "layer_pccs" not in prof:
            continue
        lp = prof["layer_pccs"]
        layers = sorted(
            [(int(k.split("_")[1]), v) for k, v in lp.items() if k.startswith("layer_")]
        )
        xs = [i for i, _ in layers]
        ys = [v for _, v in layers]
        fn = prof["final_norm_pcc"]
        lg = prof["logits_pcc"]
        min_y = min(min_y, min(ys + [fn, lg]))
        ax_pcc.plot(xs, ys, marker=marker, markersize=4.0, linewidth=1.9, linestyle=ls, label=label, color=col)
        ax_pcc.scatter([len(xs)], [fn], color=col, marker="^", s=68, zorder=5)
        ax_pcc.scatter([len(xs) + 1], [lg], color=col, marker="*", s=115, zorder=5)

    ax_pcc.axhline(0.95, color="#16a34a", linestyle=":", linewidth=1.4, label="PCC = 0.95 Reference")
    ax_pcc.set_xlabel("Transformer Layer Index 0–27 (▲ = Final Norm, ★ = Output Logits)")
    ax_pcc.set_ylabel("Pearson Correlation Coefficient (PCC vs PyTorch FP32)")
    ax_pcc.set_title("Transparent Layer-by-Layer Fidelity: BFP8 vs BFP4-MLP & SDPA vs FP32-LSE")
    ax_pcc.set_ylim(max(0.50, min_y - 0.06), 1.015)
    ax_pcc.legend(fontsize=7.9, loc="lower left")

    # --- Right: Summary Parity Bars ---
    p_bfp8 = par_profs.get("bfp8_fp32_lse", {})
    p_bfp4 = par_profs.get("bfp4_mlp_fp32_lse", {})
    lse_eq = data.get("online_lse_cpu_equivalence", {})
    metrics = []
    if "mean_layer_pcc" in p_bfp4:
        metrics.append(("Mean Layer\nPCC (BFP4)", p_bfp4["mean_layer_pcc"], COLORS["bfp4_lse"]))
    if "logits_pcc" in p_bfp8:
        metrics.append(("Logits PCC\n(BFP8 LSE)", p_bfp8["logits_pcc"], COLORS["bfp8"]))
    if "logits_pcc" in p_bfp4:
        metrics.append(("Logits PCC\n(BFP4 LSE)", p_bfp4["logits_pcc"], COLORS["bfp4_sdpa"]))
    if "pcc_vs_monolithic_fp32" in lse_eq:
        metrics.append(("Paged LSE\nExactness", min(1.0, lse_eq["pcc_vs_monolithic_fp32"]), COLORS["teal"]))
    if beh:
        metrics.append(("e75 Task\nAccuracy", beh.get("e75_accuracy", 0.0), COLORS["green"]))
        metrics.append(("Prompt Tok\nExact Match", beh.get("prompt_token_exact_match_rate", 0.0), COLORS["purple"]))

    xm = np.arange(len(metrics))
    vals = [m[1] for m in metrics]
    cols = [m[2] for m in metrics]
    bars = ax_bar.bar(xm, vals, width=0.58, color=cols, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.018,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
        )
    ax_bar.set_xticks(xm)
    ax_bar.set_xticklabels([m[0] for m in metrics], fontsize=7.9)
    ax_bar.set_ylim(0, 1.15)
    ax_bar.set_ylabel("Score / Match Rate (0.0 – 1.0)")
    ax_bar.set_title("Logit Fidelity, LSE Exactness & Ollama Parity")

    fig.tight_layout()
    fig.savefig(DIAG_DIR / "deepseek_layer_pcc_and_parity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_power_and_energy(data: Dict[str, Any]) -> None:
    """Diagram 4: Live tt-smi Power (W), Joules/Token, and Tok/s/W Efficiency on e75."""
    tp = data["throughput_and_power"]["bfp4_mlp"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))

    p_labels: List[str] = []
    p_means: List[float] = []
    p_peaks: List[float] = []
    p_cols: List[str] = []

    if tp.get("idle_telemetry"):
        clk = int(round(tp["idle_telemetry"].get("aiclk_mhz", 250)))
        p_labels.append(f"e75 Standby\n({clk} MHz)")
        p_means.append(tp["idle_telemetry"]["power_w"])
        p_peaks.append(tp["idle_telemetry"]["power_w"])
        p_cols.append("#94a3b8")

    run_entries = [
        ("decode_b1", None, "B=1 Solo\n(ctx=1K)", COLORS["bfp8"]),
        ("batched", "8", "B=8\n(ctx=512)", COLORS["teal"]),
        ("batched", "16", "B=16\n(ctx=512)", COLORS["bfp4_lse"]),
        ("batched", "32", "B=32\n(ctx=512)", COLORS["navy"]),
    ]

    e_labels: List[str] = []
    e_vals: List[float] = []
    w_vals: List[float] = []
    e_cols: List[str] = []

    for mode, bkey, lbl, col in run_entries:
        rec = tp["decode_b1"] if mode == "decode_b1" else tp["decode_batched"].get(bkey, {})
        pt = rec.get("power_telemetry") or {}
        if pt.get("mean_power_w"):
            p_labels.append(lbl)
            p_means.append(pt["mean_power_w"])
            p_peaks.append(pt.get("peak_power_w", pt["mean_power_w"]))
            p_cols.append(col)
        if rec.get("joules_per_token") is not None and rec.get("tok_s_per_watt") is not None:
            e_labels.append(lbl)
            e_vals.append(rec["joules_per_token"])
            w_vals.append(rec["tok_s_per_watt"])
            e_cols.append(col)

    ax = axes[0]
    xp = np.arange(len(p_labels))
    ax.bar(xp, p_means, width=0.55, color=p_cols, edgecolor="white", label="Mean Power (W)")
    ax.scatter(xp, p_peaks, color="#dc2626", marker="D", s=45, zorder=5, label="Peak Power (W)")
    for i, (m, pk) in enumerate(zip(p_means, p_peaks)):
        ax.text(i, max(m, pk) + 1.4, f"{m:.1f}W\n(pk {pk:.0f}W)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(56.0, color="#dc2626", linestyle="--", linewidth=1.4, label="e75 TDP Limit (56 W)")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_labels, fontsize=8.2)
    ax.set_ylabel("Board Power (Watts, tt-smi)")
    ax.set_ylim(0, 65)
    ax.set_title("Live Grayskull e75 Board Power")
    ax.legend(fontsize=7.8, loc="upper left")

    ax = axes[1]
    xe = np.arange(len(e_labels))
    bars = ax.bar(xe, e_vals, width=0.55, color=e_cols, edgecolor="white")
    for bar, v in zip(bars, e_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(e_vals) * 0.025,
            f"{v:.2f} J",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(xe)
    ax.set_xticklabels(e_labels, fontsize=8.4)
    ax.set_ylim(0, max(e_vals) * 1.18)
    ax.set_ylabel("Energy per Token (Joules / tok)  ↓")
    ax.set_title("Energy Cost per Token (Batching Slashes J/tok)")

    ax = axes[2]
    bars = ax.bar(xe, w_vals, width=0.55, color=e_cols, edgecolor="white")
    for bar, v in zip(bars, w_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(w_vals) * 0.025,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(xe)
    ax.set_xticklabels(e_labels, fontsize=8.4)
    ax.set_ylim(0, max(w_vals) * 1.18)
    ax.set_ylabel("Efficiency (tok/s / Watt)  ↑")
    ax.set_title("Decode Throughput per Watt (DeepSeek-R1-7B)")

    fig.suptitle(
        "Grayskull e75 Live Telemetry (tt-smi) — DeepSeek-R1-7B Power & Energy Efficiency",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "deepseek_power_and_energy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_long_context_offload(data: Dict[str, Any]) -> None:
    """Diagram 5: 4K–64K Chunked Prefill, Host-RAM KV Offloading & Needle Recall."""
    lc = data.get("long_context_and_host_ram_offload", {})
    tiers = lc.get("needle_in_a_haystack", [])
    ultra = lc.get("ultra_long_decode_scaling", [])
    if not tiers:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3))
    labels = [
        f"{t['prompt_tokens'] / 1000:.1f}K\n({'Host-RAM' if t['host_ram_kv_mb'] > 0 else 'On-Dev'})"
        for t in tiers
    ]
    x = np.arange(len(tiers))

    # --- Panel A: Memory Residency across 4K..64K (e75 DRAM vs Host-RAM Cold KV) ---
    ax = axes[0]
    m_labels = list(labels)
    dev_total = [t["e75_active_dram_gb"] for t in tiers]
    host_kv_gb = [t["host_ram_kv_mb"] / 1024.0 for t in tiers]
    for u in ultra:
        m_labels.append(f"{u['context_tokens'] // 1024}K\n(Host-RAM)")
        dev_total.append(u["e75_active_dram_gb"])
        host_kv_gb.append(u["host_ram_kv_mb"] / 1024.0)
    xm = np.arange(len(m_labels))
    dev_arr = np.array(dev_total)
    host_arr = np.array(host_kv_gb)

    ax.bar(xm, dev_arr, width=0.56, color=COLORS["bfp8"], label="e75 Device DRAM (Weights + Hot KV)", edgecolor="white")
    ax.bar(xm, host_arr, bottom=dev_arr, width=0.56, color=COLORS["bfp4_lse"], label="Host-RAM Offloaded Cold KV (62 GB Pool)", edgecolor="white")
    ax.axhline(8.0, color="#dc2626", linestyle="--", linewidth=1.7, label="e75 8.0 GiB DRAM Ceiling")
    for i, (d, h) in enumerate(zip(dev_arr, host_arr)):
        lbl = f"{d:.2f}G" + (f"\n+{h:.2f}G" if h > 0 else "")
        ax.text(i, d + h + 0.14, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(m_labels, fontsize=7.6)
    ax.set_ylabel("Total Memory Used (GiB)")
    ax.set_ylim(0, 9.5)
    ax.set_title("e75 DRAM + Host-RAM Paged KV Residency (4K–64K)")
    ax.legend(fontsize=7.6, loc="upper left")

    # --- Panel B: Chunked Prefill Throughput (C=256) ---
    ax = axes[1]
    pvals = [t["prefill_tok_s"] for t in tiers]
    p_cols = [COLORS["green"] if t["retrieval_passed"] else COLORS["bfp4_sdpa"] for t in tiers]
    bars = ax.bar(x, pvals, width=0.52, color=p_cols, edgecolor="white")
    for bar, t in zip(bars, tiers):
        status = "PASS" if t["retrieval_passed"] else "FAIL"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            t["prefill_tok_s"] + max(pvals) * 0.025,
            f"{t['prefill_tok_s']:.1f} tok/s\n[{status}]",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Chunked Prefill Speed (tok/s, C=256)")
    ax.set_ylim(0, max(pvals) * 1.26)
    ax.set_title("Chunked Prefill & Needle-in-a-Haystack Recall")

    # --- Panel C: Decode Throughput at Long Context (4K..64K!) ---
    ax = axes[2]
    d_labels = [f"{t['prompt_tokens'] / 1000:.1f}K\n({'Offload' if t['host_ram_kv_mb'] > 0 else 'On-Dev'})" for t in tiers]
    dvals = [t["decode_tok_s"] for t in tiers]
    dcols = [COLORS["teal"] if t["host_ram_kv_mb"] == 0 else COLORS["bfp4_lse"] for t in tiers]
    for u in ultra:
        d_labels.append(f"{u['context_tokens'] // 1024}K\n(Offload)")
        dvals.append(u["decode_tok_s"])
        dcols.append(COLORS["navy"])
    xd = np.arange(len(dvals))
    bars = ax.bar(xd, dvals, width=0.56, color=dcols, edgecolor="white")
    for bar, v in zip(bars, dvals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(dvals) * 0.03,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_xticks(xd)
    ax.set_xticklabels(d_labels, fontsize=7.6)
    ax.set_ylim(0, max(dvals) * 1.24)
    ax.set_ylabel("Decode Throughput (tok/s, B=1)")
    ax.set_title("Decode Speed Across 4K–64K Context (Exact LSE)")

    fig.suptitle(
        "DeepSeek-R1-7B on Grayskull e75 — 4K–64K Chunked Prefill, Host-RAM Offload & Needle Recall",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(DIAG_DIR / "deepseek_long_context_offload.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if not BENCH_JSON.is_file():
        raise FileNotFoundError(
            f"Missing benchmark JSON at {BENCH_JSON}. Run benchmark_deepseek_e75.py first."
        )
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    plot_architecture(data)
    plot_throughput_and_latency(data)
    plot_layer_pcc_and_parity(data)
    plot_power_and_energy(data)
    plot_long_context_offload(data)
    for png in sorted(DIAG_DIR.glob("*.png")):
        print(f"Generated {png} ({png.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
