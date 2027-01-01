"""Five loopback clients. End the cut stream at a token boundary, never at a text chunk count."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from typing import Any

from turnover import MARK, MODEL, limits, prompts

HEADERS = {"Content-Type": "application/json", "Accept": "text/event-stream"}
TIMEOUT = 60


def payload(prompt: list[int], cap: int) -> bytes:
    body = {
        "model": MODEL,
        "prompt": prompt,
        "temperature": 0.0,
        "min_tokens": cap,
        "max_tokens": cap,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    return json.dumps(body, separators=(",", ":")).encode()


def read_sse(
    lines: Iterable[bytes],
    now: Callable[[], int],
    release: Callable[[], None] | None,
    cut: bool,
) -> dict[str, Any]:
    ids: list[int] = []
    first_id = first_text = milestone = at_mark = finish = usage = None
    done = False
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        message = json.loads(data)
        if "error" in message:
            raise ValueError("stream error")
        if message.get("usage"):
            usage = message["usage"]["completion_tokens"]
        choices = message.get("choices") or []
        if not choices:
            continue
        (choice,) = choices
        assert choice["index"] == 0
        delta = choice.get("token_ids") or []
        t = now()
        if delta and first_id is None:
            first_id = t
        if choice.get("text") and first_text is None:
            first_text = t
        ids.extend(delta)
        finish = choice.get("finish_reason") or finish
        if release is not None and milestone is None and len(ids) >= MARK:
            milestone, at_mark = t, len(ids)
            release()
            if cut:
                break
    end = now()
    if first_id is None or (release is not None and milestone is None):
        raise ValueError("missing ID event or target milestone")
    if not cut and not (done and usage == len(ids) and finish == "length"):
        raise ValueError("incomplete stream")
    # Retain a cross-arm prefix check without saving any generated text or IDs.
    return dict(
        id=first_id,
        text=first_text,
        t8=milestone,
        n8=at_mark,
        end=end,
        n=len(ids),
        usage=usage,
        reason=finish,
        done=done,
        prefix=sha256(json.dumps(ids[:MARK]).encode()).hexdigest()[:16],
    )


def wave(port: int, mode: str, seed: int) -> list[dict[str, Any]]:
    ready = threading.Barrier(5, timeout=TIMEOUT)
    follow = threading.Event()
    origin = time.perf_counter_ns()

    def now() -> int:
        return (time.perf_counter_ns() - origin) // 1000

    def client(i: int, body: bytes) -> dict[str, Any]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)
        cut = i == 0 and mode == "cut"
        try:
            conn.connect()
            sock = conn.sock
            assert sock is not None

            def dispatch() -> None:
                if cut:
                    sock.shutdown(socket.SHUT_RDWR)
                follow.set()

            ready.wait()
            if i == 4 and not follow.wait(timeout=TIMEOUT):
                raise TimeoutError("no trigger")
            start = now()
            conn.request("POST", "/v1/completions", body=body, headers=HEADERS)
            sent = now()
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                event = read_sse(response, now, dispatch if i == 0 else None, cut)
            return dict(start=start, sent=sent, **event)
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [
            pool.submit(client, i, payload(p, n))
            for i, (p, n) in enumerate(zip(prompts(seed), limits(mode), strict=True))
        ]
        return [future.result() for future in futures]
