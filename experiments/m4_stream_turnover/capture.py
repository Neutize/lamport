"""Collect a replay block. The official A/B pair is collected separately in stock.py."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contrast import validate
from lamport import bench, serve
from server_trace import idle, iterations, server
from sse_client import wave
from stock import check_config, free_port
from turnover import ARMS, MODEL, Block, blocks


@contextmanager
def running(cmd: serve.Command, port: int, log: Path) -> Iterator[None]:
    with log.open("xb") as stream:
        proc = bench._start(cmd, stream)
        try:
            bench.wait_ready(f"http://127.0.0.1:{port}", proc, 240.0)
            yield
        finally:
            bench._stop([proc])


def write(path: Path, doc: Any) -> None:
    with path.open("x", encoding="utf-8") as f:
        json.dump(doc, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def collect(block: Block, pos: int, dst: Path) -> None:
    arm = block.order[pos]
    log = dst / f"launch-{pos}.log"
    rows = []
    port = free_port()
    launch = serve.load(f"{ARMS[arm]}.vllm.json")
    (cmd,) = serve.commands(launch, MODEL, block.flags(), port=port, base_env={})
    at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with running(cmd, port, log):
        before = idle(port, 0)
        for i, (mode, seed) in enumerate(block.waves()):
            start = log.stat().st_size
            streams = wave(port, mode, seed)
            after = idle(port, before["length"] + (4 if mode == "cut" else 5))
            with log.open("rb") as f:
                f.seek(start)
                trace = iterations(f.read().decode(errors="replace"))
            assert bool(trace) == (block.kind != "quiet")
            delta = {k: after[k] - before[k] for k in before}
            row = {"mode": mode, "seed": seed, "streams": streams, "stats": delta, "trace": trace}
            write(dst / f"wave-{pos}-{i}.json", row)
            validate(row, block.kind != "quiet")
            rows.append(row)
            before = after
    facts = server(log, arm == "B", True, block.kind != "quiet", len(rows) * 5)
    result = {
        "arm": arm,
        "utc": at,
        "args": launch["args"],
        "extra": block.flags(),
        "server": facts,
        "rows": rows,
    }
    write(dst / f"launch-{pos}.json", result)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("slot", type=int, choices=range(len(blocks())))
    p.add_argument("--attempt", type=int, default=0, choices=(0, 1))
    args = p.parse_args()
    check_config()
    design = blocks()[args.slot]
    dst = Path(f"run-{args.slot:02}-{args.attempt}")
    dst.mkdir()
    write(dst / "block.json", design._asdict())
    for pos in range(2):
        if pos:
            time.sleep(3)
        collect(design, pos, dst)
        print(dst, pos, "captured", flush=True)


if __name__ == "__main__":
    main()
