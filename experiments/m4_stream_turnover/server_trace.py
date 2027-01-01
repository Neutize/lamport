"""Read only aggregate engine counters and scheduler rows. No prompts or log lines leave here."""

from __future__ import annotations

import ast
import http.client
import re
import time
from pathlib import Path
from typing import Any

from turnover import MODEL, compact

KEYS = {
    "generation_tokens_total": "generation",
    "prompt_tokens_total": "prompt",
    "num_preemptions_total": "preempt",
    "prefix_cache_hits_total": "hits",
    "num_requests_running": "running",
    "num_requests_waiting": "waiting",
    "request_generation_tokens_sum": "finished_tokens",
    "request_queue_time_seconds_sum": "queue",
    "request_queue_time_seconds_count": "queue_n",
    "time_to_first_token_seconds_count": "ttft_n",
}
ITER = re.compile(
    r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
    r"(\d+) generation requests, (\d+) generation tokens"
)
MARKERS = (
    "MLX device set to: Device(gpu, 0)",
    "MLX-LM model loaded",
    "Paged-attention Metal kernel warm-up complete",
    "max_num_batched_tokens=2048",
    "kv-cache-memory-bytes=2147483648",
    "dtype=torch.bfloat16",
)


def counters(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line[5:].split("{", 1)[0].split()[0]
        key = KEYS.get(name)
        if name == "request_success_total":
            (key,) = re.findall(r'finished_reason="([^"]+)"', line)
        if key is not None:
            if key in values:
                raise ValueError(f"multiple series for {key}")
            values[key] = float(line.rsplit(" ", 1)[-1])
    required = {"abort", "length", "stop", "error", *KEYS.values()} - {"hits"}
    if missing := required - values.keys():
        raise ValueError(f"missing counters {sorted(missing)}")
    return values


def snapshot(port: int) -> dict[str, float]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/metrics")
        with conn.getresponse() as response:
            assert response.status == 200
            return counters(response.read().decode())
    finally:
        conn.close()


def idle(port: int, valid: float) -> dict[str, float]:
    previous = None
    for _ in range(50):
        stats = snapshot(port)
        if stats["running"] == stats["waiting"] == 0 and stats["length"] >= valid:
            if stats == previous:
                return stats
            previous = stats
        else:
            previous = None
        time.sleep(0.15)
    raise TimeoutError("counters did not drain")


def iterations(lines: str) -> dict[str, Any]:
    raw = [tuple(map(int, m)) for m in ITER.findall(lines)]
    assert len(raw) == lines.count("Iteration(")
    if not raw:
        return {}
    first = raw[0][0]
    assert [r[0] for r in raw] == list(range(first, first + len(raw)))
    return {"first": first, "rows": compact([r[1:] for r in raw])}


def server(log: Path, planned: bool, replay: bool, detail: bool, requests: int) -> dict[str, Any]:
    text = log.read_text(encoding="utf-8", errors="replace")
    assert all(marker in text for marker in MARKERS)
    (raw,) = re.findall(r"non-default args: (\{.*\})", text)
    args = ast.literal_eval(raw)
    assert args["host"] == "127.0.0.1" and args["model"] == MODEL
    assert args["max_model_len"] == 2048 and args["kv_cache_memory_bytes"] == 2**31
    assert args["kv_cache_dtype"] == args["dtype"] == "bfloat16"
    assert args.get("max_num_seqs") == (4 if planned else None)
    assert args.get("enable_logging_iteration_details", False) == detail
    if replay:
        assert args["enable_prefix_caching"] is False
    count = text.count('POST /v1/completions HTTP/1.1" 200 OK')
    assert count == text.count("POST /v1/completions ") == requests
    return {"http_200": count, "iterations": text.count("Iteration(")}
