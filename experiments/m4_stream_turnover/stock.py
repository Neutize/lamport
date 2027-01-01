"""Challenge 1. The first valid forward run is the only score. Reverse order is a check."""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
from pathlib import Path

from lamport import bench, serve
from turnover import ARMS, COUNT, EXTRA, MODEL, PRIMARY_SEED


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def prepare() -> None:
    launch = serve.load("plan.vllm.json")
    serve.validate(launch)
    assert launch["realisable"] and not launch["env"] and not launch["unrealised"]
    assert launch["replicas"] == launch["devices_per_replica"] == 1
    base = bench.baseline_launch(launch)
    serve.validate(base)
    args = launch["args"].copy()
    i = args.index("--max-num-seqs")
    assert args[i + 1] == "4" and args[:i] + args[i + 2 :] == base["args"]
    with Path("baseline.vllm.json").open("x", encoding="utf-8") as f:
        json.dump(base, f, indent=2, sort_keys=True)
        f.write("\n")


def check_config() -> None:
    configs = json.loads(Path("scheduler.json").read_text(encoding="utf-8"))
    a, b = (configs[name].copy() for name in ARMS.values())
    assert a.pop("max_num_seqs") == 256 and b.pop("max_num_seqs") == 4 and a == b
    assert a["model"] == MODEL and a["platform"] == "MetalPlatform"
    assert a["tp"] == 1 and a["max_num_batched_tokens"] == a["max_model_len"] == 2048
    assert a["dtype"] == "torch.bfloat16" and a["kv_dtype"] == "bfloat16"
    assert a["chunked_prefill"] and a["prefix_caching"] and a["async"]
    assert a["kv_cache_memory_bytes"] == 2**31


def pair(order: str, attempt: int) -> None:
    check_config()
    name = "ab" if order == "forward" else "reverse"
    if attempt:
        name += f"-retry-{attempt}"
    if Path(f"{name}.json").exists() or list(Path.cwd().glob(f"{name}.*.log")):
        raise FileExistsError(name)
    launch = (
        ["plan.vllm.json"]
        if order == "forward"
        else [
            "baseline.vllm.json",
            "--baseline",
            "plan.vllm.json",
        ]
    )
    cmd = [
        "lamport",
        "bench",
        "ab",
        *launch,
        "--model",
        MODEL,
        "--concurrency",
        "4",
        "--requests",
        str(COUNT),
        "--prompt-tokens",
        "96",
        "--output-tokens",
        "64",
        "--seed",
        str(PRIMARY_SEED + attempt),
        "--port",
        str(free_port()),
        "--startup-timeout",
        "240",
        "-o",
        f"{name}.json",
        "--",
        *EXTRA,
    ]
    subprocess.run(cmd, check=True)
    result = json.loads(Path(f"{name}.json").read_text(encoding="utf-8"))
    assert not result["comparison"]["warnings"]
    for key in ARMS.values():
        s = result[key]["summary"]
        assert s["requests"] == COUNT and s["errors"] == s["ended_short"] == 0
        assert all(r["generated"] == 64 for r in result[key]["records"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("prepare", "forward", "reverse"))
    parser.add_argument("--attempt", type=int, default=0, choices=range(3))
    args = parser.parse_args()
    if args.step == "prepare":
        prepare()
    else:
        pair(args.step, args.attempt)


if __name__ == "__main__":
    main()
