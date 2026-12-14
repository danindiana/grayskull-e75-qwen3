"""Standalone native `ttnn` HTTP inference server backed by Tenstorrent Grayskull e75 (`device_id=1`).

Listens on `127.0.0.1:11435` by default (strictly distinct from optional host Ollama on port `11434`).
Does NOT require the Ollama runtime daemon — serves directly from native `ttnn` on Grayskull `e75`:
  - First-class OpenAI-compatible API: `POST /v1/chat/completions`, `GET /v1/models`
  - Optional Ollama-compatible API:    `POST /api/chat`, `POST /api/chat_batch`, `GET /api/tags`
  - Health & DRAM/Host-RAM telemetry:  `GET /health`

Usage:
  source ../env.sh
  # Default: 8K native on-device working context (B=1, auto-offload ready)
  python3 e75_server.py --model qwen3:4b-q4_K_M --profile bfp8 --max-seq-len 8192 --kv-offload auto
  # Ultra-long 32K–40K working context with Host-RAM paged KV offloading:
  python3 e75_server.py --model qwen3:4b-q4_K_M --profile bfp8 --max-seq-len 32768 --kv-offload auto
  # High-throughput 32-user batched mode:
  python3 e75_server.py --model qwen3:4b-q4_K_M --profile bfp8 --batch-size 32 --max-seq-len 512
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = SCRIPT_DIR / ".tt_weight_cache"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class E75InferenceBackend:
    """Thread-safe wrapper around `Qwen3E75Engine` exposing `/api/chat` and `/api/chat_batch`."""

    def __init__(self, engine: Any, model_name: Optional[str] = None):
        self.engine = engine
        self.model_name = model_name or getattr(engine, "model_name", "qwen3:4b-q4_K_M")
        self._lock = threading.Lock()

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "model": self.model_name,
            "backend": "tenstorrent-grayskull-e75-ttnn",
            "dram": self.engine.dram_report(),
        }

    def tags(self) -> Dict[str, Any]:
        cfg = self.engine.cfg
        return {
            "models": [
                {
                    "name": self.model_name,
                    "model": self.model_name,
                    "modified_at": _utc_iso(),
                    "details": {
                        "family": "qwen3",
                        "format": "gguf->ttnn",
                        "parameter_size": f"{cfg.num_layers}L-H{cfg.hidden_size}",
                        "quantization_level": getattr(self.engine, "weight_profile", "bfp8"),
                        "device": "Tenstorrent Grayskull e75 (device_id=1)",
                    },
                }
            ]
        }

    def _encode_messages(self, messages: List[Dict[str, Any]], options: Dict[str, Any]) -> List[int]:
        enable_thinking = options.get("enable_thinking", None)
        formatted = self.engine.tokenizer.format_chat(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return self.engine.tokenizer.encode(formatted)

    def _build_chat_response(self, res: Any, max_new_tokens: int) -> Dict[str, Any]:
        stop_ids = self.engine.tokenizer.stop_token_ids
        hit_stop = bool(res.generated_ids and res.generated_ids[-1] in stop_ids)
        done_reason = "stop" if hit_stop else ("length" if res.completion_tokens >= max_new_tokens else "stop")
        return {
            "model": self.model_name,
            "created_at": _utc_iso(),
            "message": {
                "role": "assistant",
                "content": res.text,
            },
            "done": True,
            "done_reason": done_reason,
            "total_duration": int(round(res.total_ms * 1e6)),
            "load_duration": 0,
            "prompt_eval_count": int(res.prompt_tokens),
            "prompt_eval_duration": int(round(res.prefill_ms * 1e6)),
            "eval_count": int(res.completion_tokens),
            "eval_duration": int(round(res.decode_ms * 1e6)),
            "e75_metadata": {
                "device_id": getattr(self.engine, "device_id", 1),
                "weight_profile": getattr(self.engine, "weight_profile", "bfp8"),
                "max_seq_len": getattr(self.engine, "max_seq_len", None),
                "kv_offload_mode": (
                    self.engine.kv_strategy.active_mode
                    if getattr(self.engine, "kv_strategy", None) is not None
                    else "on_device"
                ),
                "prefill_ms": round(float(res.prefill_ms), 2),
                "decode_ms": round(float(res.decode_ms), 2),
                "decode_tok_s": round(float(res.decode_tok_s), 2),
            },
        }

    def handle_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("'messages' must be a non-empty list of {role, content} objects")
        options = payload.get("options") or {}
        max_new_tokens = int(options.get("num_predict", 64))
        temperature = float(options.get("temperature", 0.0))
        top_k = int(options.get("top_k", 20))
        top_p = float(options.get("top_p", 0.95))
        seed = options.get("seed", 42)

        prompt_ids = self._encode_messages(messages, options)
        with self._lock:
            res = self.engine.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )
        return self._build_chat_response(res, max_new_tokens)

    def handle_chat_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        requests_list = payload.get("requests")
        if not isinstance(requests_list, list) or not requests_list:
            raise ValueError("'requests' must be a non-empty list of chat request objects")
        shared_opts = payload.get("options") or {}
        max_new_tokens = int(shared_opts.get("num_predict", 64))
        temperature = float(shared_opts.get("temperature", 0.0))
        top_k = int(shared_opts.get("top_k", 20))
        top_p = float(shared_opts.get("top_p", 0.95))
        seed = shared_opts.get("seed", 42)

        all_prompt_ids: List[List[int]] = []
        for req_item in requests_list:
            msgs = req_item.get("messages")
            if not isinstance(msgs, list) or not msgs:
                raise ValueError("Each item in 'requests' must have a non-empty 'messages' list")
            merged_opts = dict(shared_opts)
            merged_opts.update(req_item.get("options") or {})
            all_prompt_ids.append(self._encode_messages(msgs, merged_opts))

        max_bsz = int(getattr(self.engine, "max_batch_size", 1))
        responses: List[Dict[str, Any]] = []
        batch_summaries: List[Dict[str, float]] = []

        t0 = time.perf_counter()
        with self._lock:
            for start in range(0, len(all_prompt_ids), max_bsz):
                chunk = all_prompt_ids[start : start + max_bsz]
                if max_bsz == 1 or len(chunk) == 1:
                    for p_ids in chunk:
                        r = self.engine.generate(
                            p_ids,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            seed=seed,
                        )
                        responses.append(self._build_chat_response(r, max_new_tokens))
                        batch_summaries.append(
                            {
                                "batch_size": 1.0,
                                "prefill_ms": r.prefill_ms,
                                "decode_ms": r.decode_ms,
                                "aggregate_decode_tok_s": r.decode_tok_s,
                                "per_user_decode_tok_s": r.decode_tok_s,
                            }
                        )
                else:
                    res_list, summary = self.engine.generate_batch(
                        chunk,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        seed=seed,
                    )
                    for r in res_list:
                        responses.append(self._build_chat_response(r, max_new_tokens))
                    batch_summaries.append(summary)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        total_eval = sum(r["eval_count"] for r in responses)
        return {
            "model": self.model_name,
            "created_at": _utc_iso(),
            "count": len(responses),
            "wall_ms": round(wall_ms, 2),
            "total_eval_tokens": total_eval,
            "effective_tok_s": round(total_eval / (wall_ms / 1000.0), 2) if wall_ms > 0 else 0.0,
            "batch_summaries": batch_summaries,
            "responses": responses,
        }

    def openai_models(self) -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "tenstorrent-grayskull-e75-ttnn",
                    "max_context_length": getattr(self.engine, "max_seq_len", None),
                }
            ],
        }

    def handle_openai_chat_completions(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("'messages' must be a non-empty list of {role, content} objects")
        max_new_tokens = int(payload.get("max_tokens", payload.get("max_completion_tokens", 128)))
        temperature = float(payload.get("temperature", 0.0))
        top_p = float(payload.get("top_p", 0.95))
        top_k = int(payload.get("top_k", 20))
        seed = payload.get("seed", 42)
        options: Dict[str, Any] = {}
        if "enable_thinking" in payload:
            options["enable_thinking"] = payload["enable_thinking"]

        prompt_ids = self._encode_messages(messages, options)
        with self._lock:
            res = self.engine.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )
        stop_ids = self.engine.tokenizer.stop_token_ids
        hit_stop = bool(res.generated_ids and res.generated_ids[-1] in stop_ids)
        finish_reason = "stop" if hit_stop else ("length" if res.completion_tokens >= max_new_tokens else "stop")
        return {
            "id": f"chatcmpl-e75-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.get("model", self.model_name),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res.text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": int(res.prompt_tokens),
                "completion_tokens": int(res.completion_tokens),
                "total_tokens": int(res.prompt_tokens + res.completion_tokens),
            },
            "e75_metadata": {
                "device_id": getattr(self.engine, "device_id", 1),
                "weight_profile": getattr(self.engine, "weight_profile", "bfp8"),
                "max_seq_len": getattr(self.engine, "max_seq_len", None),
                "kv_offload_mode": (
                    self.engine.kv_strategy.active_mode
                    if getattr(self.engine, "kv_strategy", None) is not None
                    else "on_device"
                ),
                "prefill_ms": round(float(res.prefill_ms), 2),
                "prefill_tok_s": round(float(res.prefill_tok_s), 2),
                "decode_ms": round(float(res.decode_ms), 2),
                "decode_tok_s": round(float(res.decode_tok_s), 2),
            },
        }


def make_handler(backend: E75InferenceBackend) -> type[BaseHTTPRequestHandler]:
    class E75RequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[e75-server] {self.address_string()} - {format % args}\n")

        def _send_json(self, status: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            cl = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(cl) if cl > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/health", "/"):
                self._send_json(200, backend.health())
            elif self.path == "/v1/models":
                self._send_json(200, backend.openai_models())
            elif self.path == "/api/tags":
                self._send_json(200, backend.tags())
            else:
                self._send_json(404, {"error": f"Unknown GET endpoint: {self.path}"})

        def do_POST(self) -> None:
            try:
                payload = self._read_json()
                if self.path == "/v1/chat/completions":
                    resp = backend.handle_openai_chat_completions(payload)
                    self._send_json(200, resp)
                elif self.path == "/api/chat":
                    resp = backend.handle_chat(payload)
                    self._send_json(200, resp)
                elif self.path == "/api/chat_batch":
                    resp = backend.handle_chat_batch(payload)
                    self._send_json(200, resp)
                else:
                    self._send_json(404, {"error": f"Unknown POST endpoint: {self.path}"})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": f"Internal e75 error: {exc}"})

    return E75RequestHandler


def create_server(
    backend: E75InferenceBackend,
    host: str = "127.0.0.1",
    port: int = 11435,
) -> ThreadingHTTPServer:
    if port == 11434:
        raise ValueError("Refusing to bind port 11434 (reserved for host Ollama daemon). Use 11435.")
    return ThreadingHTTPServer((host, port), make_handler(backend))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ollama-compatible local HTTP inference server on Tenstorrent Grayskull e75."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--model", default="qwen3:4b-q4_K_M")
    parser.add_argument("--profile", default="bfp8", choices=["bfp8", "bfp8_hifi4", "bfp4_mlp"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--kv-offload", default="auto", choices=["auto", "on_device", "host_ram"])
    parser.add_argument("--cold-backend", default="host_avx512", choices=["host_avx512", "pcie_stream"])
    parser.add_argument("--hot-window", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--page-size", type=int, default=512)
    parser.add_argument("--device-id", type=int, default=1)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--pid-file", default=None)
    args = parser.parse_args()

    if args.port == 11434:
        print("ERROR: Port 11434 is reserved for host Ollama. Use --port 11435.", file=sys.stderr)
        return 2

    from qwen3_e75_ttnn import Qwen3E75Engine

    print(
        f"[e75-server] Loading {args.model} (profile={args.profile}, B={args.batch_size}, "
        f"max_seq={args.max_seq_len}, kv_offload={args.kv_offload}, cold={args.cold_backend}) "
        f"on Grayskull e75 device_id={args.device_id}..."
    )
    engine = Qwen3E75Engine(
        args.model,
        device_id=args.device_id,
        weight_profile=args.profile,
        max_batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        kv_offload=args.kv_offload,
        cold_attn_backend=args.cold_backend,
        prefill_chunk_size=args.chunk_size,
        hot_window_tokens=args.hot_window,
        cold_page_size=args.page_size,
        cache_dir=args.cache_dir,
    )
    # Warmup kernels once before accepting HTTP traffic
    warm_ids = engine.tokenizer.encode("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n")
    _ = engine.generate(warm_ids, max_new_tokens=2, temperature=0.0)
    print("[e75-server] DRAM report:", json.dumps(engine.dram_report()))

    backend = E75InferenceBackend(engine, model_name=args.model)
    server = create_server(backend, host=args.host, port=args.port)

    if args.pid_file:
        Path(args.pid_file).write_text(str(os.getpid()), encoding="utf-8")

    def _shutdown(signum: int, _frame: Any) -> None:
        print(f"\n[e75-server] Caught signal {signum}, shutting down cleanly...")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(
        f"[e75-server] Ready at http://{args.host}:{args.port} "
        "(/v1/chat/completions, /v1/models, /api/chat, /api/chat_batch, /api/tags, /health)"
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.close()
        if args.pid_file and Path(args.pid_file).is_file():
            Path(args.pid_file).unlink(missing_ok=True)
        print("[e75-server] Cleanly stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
