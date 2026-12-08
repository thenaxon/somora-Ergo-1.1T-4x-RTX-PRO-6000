#!/usr/bin/env python3
"""Evaluate byte-budgeted static expert residency from Ergo route snapshots."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path

TOP_FRACTIONS = tuple(Decimal(value) for value in ("0.50", "0.60", "0.70", "0.80", "0.90"))
DEFAULT_FRACTIONS = {
    "308-256k": Decimal("0.82"),
    "325-256k": Decimal("0.78"),
    "308-500k": Decimal("0.82"),
    "325-500k": Decimal("0.78"),
}


def combine(snapshots):
    """Use only the latest cumulative snapshot per session and reset epoch."""
    newest = {}
    for snap in snapshots:
        if snap["schema_version"] != 1 or snap["tp_rank"] != 0:
            raise ValueError("Expected schema v1 snapshots from TP rank zero")
        key = snap["session"], snap["epoch"]
        if key not in newest or snap["sequence"] > newest[key]["sequence"]:
            newest[key] = snap
    if len({s["decode_max_rows"] for s in newest.values()}) > 1:
        raise ValueError("Snapshots have different phase thresholds")
    result = {}
    for snap in newest.values():
        for phase, layers in snap["phases"].items():
            for layer, entry in layers.items():
                experts = len(entry["hits"])
                totals = result.setdefault(phase, {}).setdefault(
                    layer, {"calls": 0, "hits": [0] * experts, "touches": [0] * experts}
                )
                if experts == 0 or len(totals["hits"]) != experts or len(entry["touches"]) != experts:
                    raise ValueError(f"Incompatible expert counts in {phase}/{layer}")
                totals["calls"] += entry["calls"]
                for field in ("hits", "touches"):
                    totals[field] = [a + b for a, b in zip(totals[field], entry[field])]
    return result


def evaluate(training, evaluation, fraction: Decimal) -> tuple[float | None, float | None]:
    """Return miss share and mean distinct cold touches over evaluation calls."""
    total_hits = cold_hits = cold_touches = calls = 0
    for layer, entry in evaluation.items():
        if layer not in training:
            raise ValueError(f"No training data for layer {layer}")
        experts = len(entry["hits"])
        train_hits = training[layer]["hits"]
        if len(train_hits) != experts:
            raise ValueError(f"Incompatible train/held-out expert counts in {layer}")
        # Uniform packs have equal-sized slices within each layer. Fit whole
        # slices within that layer's share of the byte budget.
        ranked = sorted(range(experts), key=lambda expert: (-train_hits[expert], expert))
        cold = ranked[int(fraction * experts):]
        total_hits += sum(entry["hits"])
        cold_hits += sum(entry["hits"][expert] for expert in cold)
        cold_touches += sum(entry["touches"][expert] for expert in cold)
        calls += entry["calls"]
    return (cold_hits / total_hits if total_hits else None, cold_touches / calls if calls else None)


def fraction_arg(value: str) -> Decimal:
    try:
        fraction = Decimal(value)
        if fraction.is_finite() and 0 <= fraction <= 1:
            return fraction
    except ArithmeticError:
        pass
    raise argparse.ArgumentTypeError("Expected a resident fraction from 0 to 1")


def print_report(training, evaluation, fractions, title):
    print(title)
    for phase in ("decode", "prefill"):
        if not evaluation.get(phase):
            print(f"  {phase}: no recorded calls")
            continue
        if not training.get(phase):
            raise ValueError(f"No training data for phase {phase}")
        print(f"  {phase}:")
        for fraction in TOP_FRACTIONS:
            miss, _ = evaluate(training[phase], evaluation[phase], fraction)
            print(f"    top {fraction:.0%} by bytes: {'n/a' if miss is None else format(1 - miss, '.2%')} route coverage")
        for case, fraction in fractions.items():
            miss, cold_mean = evaluate(training[phase], evaluation[phase], fraction)
            miss_text = "n/a" if miss is None else f"{miss:.2%}"
            touch_text = "n/a" if cold_mean is None else f"{cold_mean:.2f}"
            print(f"    {case} at {fraction:.1%}: {miss_text} misses, {touch_text} distinct cold experts/layer call")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dumps", type=Path, nargs="+", help="Two inputs mean train then held-out")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate even when two snapshots are supplied")
    for case, default in DEFAULT_FRACTIONS.items():
        parser.add_argument(f"--resident-{case}", type=fraction_arg, default=default)
    args = parser.parse_args(argv)
    fractions = {case: getattr(args, "resident_" + case.replace("-", "_")) for case in DEFAULT_FRACTIONS}
    try:
        snapshots = [json.loads(path.read_text(encoding="utf-8")) for path in args.dumps]
        if len(snapshots) == 2 and not args.aggregate:
            train, test = snapshots
            if (train["session"], train["epoch"]) == (test["session"], test["epoch"]):
                raise ValueError("Train and held-out are cumulative snapshots of the same epoch. Use dump-reset between workloads.")
            if train["decode_max_rows"] != test["decode_max_rows"]:
                raise ValueError("Train and held-out phase thresholds differ")
            training, evaluation = combine([train]), combine([test])
            print_report(training, training, fractions, "Train (in sample)")
            print_report(training, evaluation, fractions, "Held-out (training masks)")
        else:
            data = combine(snapshots)
            print_report(data, data, fractions, "Combined (in sample)")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
