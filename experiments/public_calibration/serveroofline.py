"""One-way H100 transfer test. Only the two existing LMSYS throughput points enter the fit."""

from __future__ import annotations

from pathlib import Path
from statistics import median

import numpy as np
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations" / "public" / "corpus"
H100 = "h100x8-nvlink"
TRAIN = {"lmsys-h100-gptoss-mxfp4-tput", "lmsys-h100-gptoss-bf16-tput"}


def main() -> None:
    train = [p for p in public.load_corpus(CORPUS / "sglang.yaml") if p.id in TRAIN]
    if len(train) != 2 or any(p.machine != H100 or p.model != "gpt-oss-120b" for p in train):
        raise ValueError("check the two LMSYS H100 throughput measurements")
    base = machine.load(ROOT / "machines" / f"{H100}.yaml").data
    names = ("bw", "hop", "c0")
    fit = public.fit_points(ROOT, H100, train, names, engine="sglang")
    space = public.space(base, names, engine="sglang")
    predict = public.Predictor(ROOT, base, space)
    values = np.array([p.value for p in fit.estimates])
    for est in fit.estimates:
        print(f"{est.name}: {est.value:.7g} identified={est.identified}")
    test = public.load_corpus(CORPUS / "serveroofline-test.yaml")
    if {p.source.url for p in test} & {p.source.url for p in train} or any(
        p.model == "gpt-oss-120b" or p.machine != H100 or p.tp != 1 for p in test
    ):
        raise ValueError("expected separate single-GPU runs on unseen models")

    # Both are predictions for one GPU. The machine file describes an eight-GPU node.
    one = dict(
        base, device_count=1, topology=[dict(level, devices=1) for level in base["topology"]]
    )
    single = public.Predictor(ROOT, one, space)
    errors = []
    for p in test:
        a, b = (predict.predict(p, x) for x in (space.start, values))
        if (a, b) != tuple(single.predict(p, x) for x in (space.start, values)):
            raise ValueError(f"unexpected node-size dependence in {p.id}")
        errors.append((p, abs(a / p.value - 1), abs(b / p.value - 1)))

    print("median absolute relative error, one vote per run: default -> LMSYS fit")
    groups = {p.model for p in test}
    for label in ["all", "one stream", *sorted(groups)]:
        subset = [
            (a, b)
            for p, a, b in errors
            if label in ("all", p.model) or (label == "one stream" and p.concurrency == 1)
        ]
        print(
            f"{label} ({len(subset)}): {median(a for a, _ in subset):.2%} -> "
            f"{median(b for _, b in subset):.2%}"
        )

    # Scratch output solely for the independent file-based scorer. Never ship this fit.
    out = ROOT / "results/public_calibration/serveroofline"
    out.mkdir(parents=True, exist_ok=True)
    public.write_calibration(public.to_calibration(fit, base), out / "lmsys-only.calib.yaml")


if __name__ == "__main__":
    main()
