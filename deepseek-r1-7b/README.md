# DeepSeek-R1-Distill-Qwen-7B on Tenstorrent Grayskull `e75`

Native **`ttnn`** inference engine operationalizing local Ollama **`deepseek-r1:7b-qwen-distill-q8_0`** (`7.62B` parameters, Qwen2 architecture, `28` layers, `hidden=3584`, `intermediate=18944`, `28Q/4KV` GQA, QKV biases, untied `152,064` LM head, `<think>...</think>` chain-of-thought reasoning) directly on a **Tenstorrent Grayskull `e75`** PCIe accelerator (`device_id=1`, `11×8 = 88` Tensix worker cores, `1000 MHz`, `8.0 GiB` LPDDR4X-3200 DRAM, `56 W` TDP) using `tt-metal v0.55.0`.

- **Zero downloads & zero external GGUF/tokenizer packages:** Resolves `/usr/share/ollama/.ollama/models/manifests/registry.ollama.ai/library/deepseek-r1/7b-qwen-distill-q8_0` (`8.10 GB` `Q8_0` GGUF blob) directly from disk.
- **Fits `7.62B` params cleanly in `8.0 GiB` DRAM via mixed-precision `bfp4_mlp` (`~4.36 GiB` weights):** Leaves **`2.76–3.58 GiB`** free for KV cache!
- **Long Working Context (`16K–32K` native on `e75` DRAM) + Host-RAM ("System VRAM") Paged KV Offloading (`32K–64K`):** Chunked prefill (`C=256`, tile-aligned) + `1,024`-token paged KV blocks + mathematically exact online-softmax LSE merge (`PCC = 1.000014` vs monolithic FP32).
- **Ollama-Compatible HTTP Server on `127.0.0.1:11436`:** Exposes `/api/chat`, `/api/chat_batch`, `/api/tags`, and `/health` returning `prompt_eval_count`, `eval_count`, `thinking`, and `message.content`.

---

## Headline Measured Results (`deepseek-r1:7b-qwen-distill-q8_0`, `bfp4_mlp`, Grayskull `e75`)

- **37.2× Faster Batched Decode & 19.3× Faster Prefill vs 8-Thread CPU Ollama (`Q8_0`):**
  - **Prefill (`S=256`):** **`670.62 tok/s`** (`381.7 ms`) vs `34.68 tok/s` CPU Ollama.
  - **Decode `B=1` (`on_device`):** **`3.30 tok/s`** (`303.3 ms/tok`, `36.0 W`) vs `2.56 tok/s` CPU Ollama.
  - **Batched Decode (`B=32, ctx=512`, `5.236 GiB / 8.0 GiB` DRAM):** **`95.35 aggregate tok/s`** (`335.6 ms/step`, `2.98 tok/s/user`) at **`37.0 W`** (`57.2 °C` ASIC) → **`0.388 J/tok`** and **`2.58 tok/s/W`**.
- **2.57× Smaller KV Cache per Token than Qwen3-4B (`56 KiB/tok` vs `144 KiB/tok`):**
  - Native on-device `e75` DRAM holds **`16,384` tokens (`5.243 GiB`)** and up to **`32,768` tokens (`6.126 GiB`)** at `B=1` with zero host KV offloading.
  - Host-RAM paged KV offloading (`--kv-offload auto|host_ram`) keeps `e75` DRAM flat at **`4.45–5.27 GiB`** while extending working context to **`32,768–65,536` tokens** (`1.70–3.45 GiB` of the workstation's `61.95 GB` host RAM).
  - See [`../KV-CACHE-MEMORY-MATH.md`](../KV-CACHE-MEMORY-MATH.md) for the full cross-model memory derivation.
- **Exact Token Accounting & Chain-of-Thought Reasoning Parity:**
  - **6/6 (100%)** exact `prompt_eval_count` match vs live CPU Ollama (`28, 34, 56, 70, 55, 40`).
  - **6/6 (100%)** `<think>...</think>` reasoning traces generated & parsed cleanly; **5/6 (83.3%)** task accuracy on `e75` vs `4/6 (66.7%)` on CPU Ollama under the same `num_predict` cap.
  - **100% verbatim Needle-in-a-Haystack retrieval at `4K`** both natively on-device (`BLUE-FALCON-7492`) and from a cold Host-RAM offloaded KV page (`CRIMSON-ORBIT-4096`).

---

## Architecture & 8.0 GiB DRAM Layout

![DeepSeek-R1-7B Grayskull e75 Architecture and DRAM Layout](diagrams/deepseek_e75_architecture.png)

### Exact Qwen2 Architectural Differences vs Qwen3 (Verified Directly from GGUF)
Every dimension (`hidden=3584 = 112×32`, `intermediate=18944 = 592×32`, `head_dim=128 = 4×32`, `vocab=152064 = 4 × 38016 = 4 × 1188×32`) is an **exact multiple of Grayskull's `32×32` tile**.

| Component | Qwen3-4B (`../qwen3_e75_ttnn.py`) | DeepSeek-R1-7B (`deepseek_r1_7b_e75_ttnn.py`) | Native `ttnn` Mapping on `e75` |
|---|---|---|---|
| Layers / Hidden / MLP | `36L / 2560 / 9728` | **`28L / 3584 / 18944`** (`7.62B` params) | `100%` weights on `e75` (`bfp4_mlp`: `4.36 GiB`) |
| GQA Heads / KV Cache | `32Q / 8KV` (`144 KiB/tok`) | **`28Q / 4KV` (`56 KiB/tok`, 7:1 GQA)** | `bfloat16` paged KV (`#12931`), `2.57×` smaller! |
| **QKV Biases** | None | **`attn_q/k/v.bias` (`|b_k|=178, |b_q|=50`)** | Fused `ttnn.linear(x, w_qkv, bias=b_qkv)` (`PCC=1.000`) |
| **Per-Head QK-Norm** | Yes (before RoPE) | **None** | Direct `rotary_embedding` (`theta=10,000.0`) |
| **Attention Softmax** | `scale_mask_softmax_in_place` | **Numeric-stable `softmax` / `fp32_lse`** | Avoids Grayskull `exp(3240)` overflow (`PCC=0.05 → 0.999+`) |
| **LM Head** | Tied (`151,936`) | **Untied `output.weight` (`152,064`)** | 4-chunk `ttnn.matmul` (`4 × 38,016`, `bfloat8_b`) |
| **Chat Template** | `<\|im_start\|>` / `<\|im_end\|>` | **`<｜begin▁of▁sentence｜><｜User｜>...<｜Assistant｜>`** | Fullwidth Unicode `｜` (`U+FF5C`) + `<think>` parser |

---

## Quick Start

### 1. Direct CLI Inference on Grayskull `e75` (`device_id=1`)
```bash
source ../../env.sh

# Default: 16K working context natively on e75 DRAM (~9.8 s warm load from disk cache)
python3 deepseek_r1_7b_e75_ttnn.py \
  --profile bfp4_mlp --max-seq-len 16384 --kv-offload auto --attn-mode fp32_lse \
  --prompt "What is 17 * 23? Think concisely and end with the final integer." \
  --max-tokens 200

# Extended 64K working context with automatic Host-RAM paged KV offloading
python3 deepseek_r1_7b_e75_ttnn.py \
  --profile bfp4_mlp --max-seq-len 65536 --kv-offload auto --attn-mode fp32_lse \
  --prompt "Solve for x: 3x + 7 = 28. Think briefly and state x = <number>."
```

**Example Real `<think>...</think>` Reasoning Trace Generated on Grayskull `e75` (`bfp4_mlp`):**
```text
Prompt: "Solve for x: 3x + 7 = 28. Think briefly and state x = <number>."

<think>
I need to solve the equation 3x + 7 = 28 for x.
First, I'll subtract 7 from both sides to isolate the term with x. This simplifies to 3x = 21.
Next, I'll divide both sides by 3 to solve for x, which gives x = 7.
</think>

To solve the equation 3x + 7 = 28 for x, follow these steps:
1. Subtract 7 from both sides: 3x = 21
2. Divide both sides by 3: x = 7
```

### 2. Ollama-Compatible Local HTTP Server (`127.0.0.1:11436`)
Port `11436` is strictly distinct from host Ollama (`11434`, refused by default) and the Qwen3 `e75` server (`11435`).
```bash
source ../../env.sh

# Default: 16K working context natively on e75 (auto-extends to Host RAM if --max-seq-len > 32768)
python3 e75_deepseek_server.py \
  --host 127.0.0.1 --port 11436 \
  --profile bfp4_mlp --max-seq-len 16384 --kv-offload auto --attn-mode fp32_lse

# High-throughput 32-user batched serving (95.35 aggregate tok/s at 37.0 W)
python3 e75_deepseek_server.py \
  --host 127.0.0.1 --port 11436 \
  --profile bfp4_mlp --batch-size 32 --max-seq-len 512 --attn-mode on_device
```

**Single Request (`/api/chat` — returns `prompt_eval_count`, `eval_count`, `thinking`, and `message.content`):**
```bash
curl -s http://127.0.0.1:11436/api/chat -H "Content-Type: application/json" -d '{
  "model": "deepseek-r1:7b-qwen-distill-q8_0",
  "stream": false,
  "options": {"temperature": 0.0, "seed": 42, "num_predict": 256},
  "messages": [
    {"role": "user", "content": "What is 17 * 23? Think concisely and end with the final integer."}
  ]
}' | python3 -m json.tool
```

**Batched Request (`/api/chat_batch` — exploits 32-user `group_attn_matmul`):**
```bash
curl -s http://127.0.0.1:11436/api/chat_batch -H "Content-Type: application/json" -d '{
  "options": {"temperature": 0.0, "seed": 42, "num_predict": 128},
  "requests": [
    {"messages": [{"role": "user", "content": "What is 17 * 23?"}]},
    {"messages": [{"role": "user", "content": "Solve for x: 3x + 7 = 28."}]}
  ]
}' | python3 -m json.tool
```

### 3. Run Benchmarks, Regenerate Diagrams & Execute `pytest`
```bash
source ../../env.sh

# Full parity, Ollama behavioral comparison, throughput, tt-smi power, and 4K-64K offload benchmark
python3 benchmark_deepseek_e75.py

# Regenerate all 5 publication-grade 300 DPI diagrams -> diagrams/*.png
python3 generate_diagrams.py

# Run full unit + LSE equivalence + HTTP schema + live e75 hardware & 4K Host-RAM offload suite (9 tests)
pytest -v tests/test_deepseek_r1_7b_e75.py
```

---

## Empirical Performance, Fidelity, Power & Long-Context Diagrams

| Throughput & Latency (`B=1..32` vs CPU Ollama) | Layer-by-Layer PCC (`BFP8` vs `BFP4-MLP`) & Parity |
|---|---|
| ![Throughput and Latency](diagrams/deepseek_throughput_and_latency.png) | ![Layer PCC and Parity](diagrams/deepseek_layer_pcc_and_parity.png) |

![Power and Energy Telemetry](diagrams/deepseek_power_and_energy.png)
![Long-Context Chunked Prefill and Host-RAM KV Offload](diagrams/deepseek_long_context_offload.png)

---

## Brutally Honest Limitations & Precision Trade-Offs

1. **`BFP4_B` MLP & Grayskull 19-Bit FPU Logit Fidelity (`0.750` vs `0.801` in `BFP8`):** Even with full `bfloat8_b` weights (`7.04 GiB`, `B=1` only), Qwen2-7B's extreme **`32,023`** residual-stream massive activations and Layer-27's **14× cancellation** limit Grayskull `e75` end-to-end logits PCC to **`0.801`** (`bfp8/fp32_lse`) and **`0.750`** (`bfp4_mlp/fp32_lse`), while preserving **`0.9942` mean layer PCC** across all 28 layers and strong `<think>...</think>` reasoning (`5/6` on our suite).
2. **Long-Context Verbatim Passkey Recall Cutoff:** Our chunked prefill (`C=256`), `e75` paged DRAM KV, and Host-RAM (`61.95 GB`) paged KV offloading execute cleanly up to **`65,536` tokens** (`4.45 GiB` `e75` DRAM + `3.45 GiB` Host RAM) and pass Needle-in-a-Haystack verbatim at **`4K`** both on-device (`BLUE-FALCON-7492`) and from a cold Host-RAM page (`CRIMSON-ORBIT-4096`). At `8K–16K`, verbatim random-passkey recall degrades due to this GGUF's `rope_theta = 10,000.0` combined with `BFP4_B` + 19-bit FPU noise.
3. **Cold Tilization Time (~9 min once):** First-time conversion of the `8.10 GB` `Q8_0` GGUF into `bfloat8_b`/`bfloat4_b` tiles takes ~9 min on CPU; subsequent warm runs load from `.tt_weight_cache` in **`~9.8 s`**.
4. **Dual-Process UMD Lock:** Never open `/dev/tenstorrent/*` from two host processes concurrently (`tt-metal v0.55.0` UMD maps all PCI cards `[0, 1]` and deadlocks). See [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) for all hardware details.

---

## Files in `deepseek-r1-7b/`

- [`qwen2_gguf.py`](qwen2_gguf.py) — Qwen2 GGUF config extractor, DeepSeek-R1 Unicode BPE tokenizer, `<think>...</think>` parser, and memory-efficient streaming FP32 PyTorch reference.
- [`deepseek_r1_7b_e75_ttnn.py`](deepseek_r1_7b_e75_ttnn.py) — Native Grayskull `e75` (`device_id=1`) `ttnn` engine with `bfp4_mlp` / `bfp8` profiles, chunked prefill (`C=256`), paged KV cache, Host-RAM offloading, exact online-softmax LSE, and `B=1..32` `group_attn_matmul` batched decode.
- [`e75_deepseek_server.py`](e75_deepseek_server.py) — Ollama-compatible HTTP server on `127.0.0.1:11436`.
- [`benchmark_deepseek_e75.py`](benchmark_deepseek_e75.py) — Full parity, Ollama behavioral comparison, throughput, `tt-smi` telemetry, and `4K–64K` Host-RAM offload benchmark suite.
- [`generate_diagrams.py`](generate_diagrams.py) — Reproducible 300 DPI diagram generator reading `results/e75_deepseek_r1_7b_benchmark.json`.
- [`tests/test_deepseek_r1_7b_e75.py`](tests/test_deepseek_r1_7b_e75.py) — 9-test `pytest` suite (GGUF, Qwen2 bias ref, LSE equivalence, HTTP schema, live `e75` batching, `<think>` reasoning, and 4K Host-RAM offload Needle-in-a-Haystack).
- [`BENCHMARKS.md`](BENCHMARKS.md) & [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) — Detailed empirical benchmark and hardware troubleshooting guides.
- [`results/e75_deepseek_r1_7b_benchmark.json`](results/e75_deepseek_r1_7b_benchmark.json) & `diagrams/*.png` — Machine-readable results and empirical charts.
