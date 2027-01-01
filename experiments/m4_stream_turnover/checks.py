"""CPU-only design, transport and analysis tests. No weights or real scores."""

from __future__ import annotations

import itertools
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from contrast import endpoints, inference, interaction, validate
from server_trace import KEYS, counters, idle, iterations
from sse_client import read_sse, wave
from turnover import MARK, MODES, PAIRS, PERIODS, blocks, compact, limits, prompts


def event(ids: list[int], text: str, last: bool = False) -> bytes:
    choice = {
        "index": 0,
        "token_ids": ids,
        "text": text,
        "finish_reason": "length" if last else None,
    }
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


def end(n: int) -> bytes:
    usage = json.dumps({"choices": [], "usage": {"completion_tokens": n}})
    return f"data: {usage}\n\ndata: [DONE]\n\n".encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/completions" and len(body["prompt"]) == 96
        assert body["stream"] and body["ignore_eos"] and body["return_token_ids"]
        n = body["max_tokens"]
        assert n == body["min_tokens"]
        prefix = event([4] * 3, "") + event([4] * 5, "a", n == MARK)
        suffix = (event([4] * (n - MARK), "b", True) if n > MARK else b"") + end(n)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(prefix) + len(suffix)))
        self.end_headers()
        self.wfile.write(prefix)
        if n > MARK and body["prompt"] == prompts(800)[0]:
            assert self.connection.recv(1) == b""  # cut must close before any ninth ID
            self.server.disconnected.set()
            self.close_connection = True
            return
        self.wfile.write(suffix)


def synthetic(mode, seed, wait):
    clients = []
    for i, cap in enumerate(limits(mode)):
        start = 31 if i == 4 else 0
        first = 30 + wait if i == 4 else 10
        cut = i == 0 and mode == "cut"
        clients.append(
            dict(
                start=start,
                sent=start + 1,
                id=first,
                text=first,
                t8=None if i else 30,
                n8=None if i else MARK,
                n=MARK if cut else cap,
                usage=None if cut else cap,
                reason=None if cut else "length",
                done=not cut,
                end=first + 500,
            )
        )
    stats = dict(error=0, waiting=0, running=0, length=4 if mode == "cut" else 5, prompt=480)
    return dict(
        mode=mode,
        seed=seed,
        streams=clients,
        stats=stats,
        trace={"first": 0, "rows": [[1, 5, 480, 0, 0], [4, 0, 0, 5, 5]]},
    )


class Checks(unittest.TestCase):
    def test_schedule_and_crossover(self):
        seeds = set()
        for b in blocks():
            rows = b.waves()
            self.assertEqual(rows[0][0], "full")
            self.assertEqual(len(rows), 1 + PERIODS * len(MODES))
            used = {s for _, s in rows}
            self.assertEqual(len(used), 4)
            self.assertFalse(used & seeds)
            seeds |= used
            for i in range(3):
                self.assertCountEqual([m for m, _ in rows[i + 1 :: 3]], MODES)
                self.assertEqual(len({s for _, s in rows[1 + 3 * i : 4 + 3 * i]}), 1)
            for s in used:
                self.assertEqual(len({tuple(p) for p in prompts(s)}), 5)
        mains = [b for b in blocks() if b.kind == "main"]
        self.assertEqual(len(mains), 12)
        for j in (0, 6):
            self.assertEqual(sum(b.order == "AB" for b in mains[j : j + 6]), 3)

    def test_real_loopback_shutdown(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
            srv.disconnected = threading.Event()
            thread = threading.Thread(target=srv.serve_forever)
            thread.start()
            try:
                for seed, mode in enumerate(("cut", "full", "short"), 800):
                    data = wave(srv.server_port, mode, seed)
                    self.assertGreaterEqual(data[4]["start"], data[0]["t8"])
                    self.assertEqual(data[0]["n"], 64 if mode == "full" else MARK)
                    self.assertEqual(data[0]["done"], mode != "cut")
                    self.assertTrue(all(x["done"] for x in data[1:]))
                    if mode == "cut":
                        self.assertTrue(srv.disconnected.wait(2))
            finally:
                srv.shutdown()
                thread.join()

    def test_empty_text_and_multi_id_overshoot(self):
        signals = []
        row = read_sse(
            [event([1], ""), event([2] * 8, ""), b"data: invalid"],
            itertools.count(5).__next__,
            lambda: signals.append(1),
            True,
        )
        self.assertEqual((row["id"], row["t8"], row["n8"], row["text"]), (5, 6, 9, None))
        self.assertEqual(signals, [1])

    def test_missing_terminal_and_stream_error(self):
        for lines in ([event([1] * 8, "ok", True)], [b'data: {"error":{}}']):
            with self.assertRaises(ValueError):
                read_sse(lines, lambda: 1, None, False)

    def test_queue_drain(self):
        a = {"length": 4, "running": 0, "waiting": 0, "generation": 10}
        b = {**a, "generation": 12}
        with (
            patch("server_trace.snapshot", side_effect=[dict(a, running=1), a, b, b]) as scrape,
            patch("server_trace.time.sleep"),
        ):
            self.assertEqual(idle(1, 4), b)
            self.assertEqual(scrape.call_count, 4)

    def test_counter_parser(self):
        records = [f'vllm:{k}{{engine="0"}} 0.0' for k in KEYS]
        records += [
            f'vllm:request_success_total{{finished_reason="{m}"}} 1.0'
            for m in ("length", "stop", "error", "abort")
        ]
        self.assertEqual(counters("\n".join(records))["abort"], 1)
        for bad in (records[:-1], records + records[:1]):
            with self.assertRaises(ValueError):
                counters("\n".join(bad))

    def test_iterations(self):
        line = (
            "Iteration({}): 0 context requests, 0 context tokens, "
            "4 generation requests, 4 generation tokens, KV cache usage: 1%"
        )
        self.assertEqual(
            iterations(line.format(2) + "\n" + line.format(3))["rows"], compact([(0, 0, 4, 4)] * 2)
        )
        with self.assertRaises(AssertionError):
            iterations(line.format(2) + "\n" + line.format(4))

    def test_validation_and_censoring(self):
        row = synthetic("short", 80, 60)
        row["streams"][-1]["text"] = None
        validate(row, True)
        self.assertEqual(endpoints(row)["wait"], 5_000_000)
        self.assertEqual(endpoints(row)["id"], 60)
        row["streams"][-1]["start"] = 4
        with self.assertRaises(AssertionError):
            validate(row, True)

    def test_sign_and_warmup_exclusion(self):
        for b in blocks():
            if b.kind != "main":
                continue
            xs = []
            for arm in b.order:
                rows = [
                    synthetic(m, s, 100_000 if arm == "B" and m == "full" else 500)
                    for m, s in b.waves()
                ]
                rows[0] = synthetic("full", rows[0]["seed"], 2_000_000)
                xs.append({"arm": arm, "rows": rows})
            self.assertEqual(interaction(b, xs), 3 * 99_500)
            with self.assertRaises(AssertionError):
                interaction(b, xs[::-1])

    def test_exact_null_and_alternative(self):
        orders = [b.order for b in blocks() if b.kind == "main"]
        zero = inference([0] * PAIRS, orders)
        self.assertFalse(zero["passes"])
        self.assertEqual(zero["p"], 1)
        out = inference([300_000] * PAIRS, orders)
        self.assertEqual(out["p"], 2 / 400)
        self.assertEqual(out["interval_ms"], [100, 100])
        self.assertTrue(out["passes"])
        with self.assertRaises(AssertionError):
            inference([300_000] * PAIRS, ["AB"] * PAIRS)


if __name__ == "__main__":
    unittest.main()
