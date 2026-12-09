#!/usr/bin/env python3
"""Regenerate the release title card and benchmark figure from bench/*.json."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
BG, PANEL = "#0c1421", "#142033"
TEXT, MUTED, GRID = "#f4f7fc", "#a9b9ce", "#34455d"
MINT, BLUE = "#69e2c2", "#89aaff"
TASKS = {
    "code, denken an": "Code · on",
    "html, denken an": "HTML · on",
    "prosa, denken an": "Prose · on",
    "code, denken aus": "Code · off",
    "prosa, denken aus": "Prose · off",
}


def load_runs(directory):
    runs = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    ]
    routes = {
        run["route"]: run for run in runs if run["kind"] == "speedtest"
    }
    sweep = next(run for run in runs if run["kind"] == "sweep")
    return routes["LiteLLM"], routes["Direct vLLM"], sweep


def style_axis(ax, title, subtitle, grid_axis):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, alpha=0.7)
    ax.tick_params(length=0, pad=6)
    ax.text(0, 1.16, title, transform=ax.transAxes, fontsize=15, weight="bold")
    ax.text(0, 1.055, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED)


def draw_benchmarks(proxy, direct, sweep, output):
    rows = direct["rows"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), facecolor=BG)
    fig.subplots_adjust(left=0.145, right=0.96, top=0.775, bottom=0.13, hspace=0.65, wspace=0.36)
    fig.text(0.055, 0.94, "Amazon Ergo 1.1T on 4× RTX PRO 6000", fontsize=24, weight="bold")
    fig.text(0.055, 0.895, "PCIe Blackwell · TP4 · EXL3 2.50 bpw · DSpark K=7", fontsize=12, color=MINT)

    ax = axes[0, 0]
    style_axis(ax, "Single-stream decode", "Direct vLLM · median tok/s · 5 runs per task", "x")
    single = [row for row in rows if row["parallel"] == 1 and row["variante"] in TASKS]
    bars = ax.barh(
        [TASKS[row["variante"]] for row in single],
        [row["tok_s_je_anfrage"] for row in single],
        color=[MINT if row["variante"].endswith(" an") else BLUE for row in single],
        height=0.55,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 215)
    ax.bar_label(bars, fmt="%.1f", padding=5, fontsize=9)

    ax = axes[0, 1]
    style_axis(ax, "Concurrent code generation", "Direct vLLM · thinking off · median tok/s", "y")
    parallel = sorted(
        (row for row in rows if row["variante"] == "code, denken aus"),
        key=lambda row: row["parallel"],
    )
    x = range(len(parallel))
    ax.plot(x, [row["tok_s_gesamt"] for row in parallel], "o-", color=MINT, label="Aggregate")
    ax.plot(x, [row["tok_s_je_anfrage"] for row in parallel], "o-", color=BLUE, label="Per request")
    ax.set_xticks(x, [str(row["parallel"]) for row in parallel])
    ax.set_xlabel("Concurrent requests")
    ax.set_ylim(0, 490)
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT)

    ax = axes[1, 0]
    style_axis(ax, "Long-prompt latency", "Time to first token (s) · selected single runs", "y")
    prompt_rows = [row for row in proxy["rows"] if row["variante"].startswith("langer Prompt")]
    longer_direct = [row for row in rows if row["variante"] == "langer Prompt ~256k"]
    ax.scatter(
        [row["eingabe_tokens"] for row in prompt_rows],
        [row["ttft_s"] for row in prompt_rows],
        color=MINT, label="LiteLLM", s=38,
    )
    default = next(
        point for point in sweep["successful_sweep"]
        if point["max_num_seqs"] == 8 and point["chunk_tokens"] == 1024
    )
    ax.scatter(
        sweep["prompt_tokens"] + [row["eingabe_tokens"] for row in longer_direct],
        default["ttft_seconds"] + [row["ttft_s"] for row in longer_direct],
        color=BLUE, label="Direct vLLM", s=46,
    )
    ax.set_xscale("log")
    ax.set_xticks([10_000, 30_000, 100_000, 300_000, 500_000], ["10k", "30k", "100k", "300k", "500k"])
    ax.set_ylim(0, 540)
    ax.set_xlabel("Prompt tokens (log scale)")
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT)

    ax = axes[1, 1]
    style_axis(ax, "Loaded VRAM per card", "Direct vLLM sweep · MiB · one run per point", "y")
    for chunk, color in [(512, BLUE), (1024, MINT)]:
        points = [point for point in sweep["successful_sweep"] if point["chunk_tokens"] == chunk]
        ax.plot(
            [point["max_num_seqs"] for point in points],
            [point["loaded_mib_per_rank"] for point in points],
            "o-", color=color, label=f"Chunk {chunk}",
        )
    ax.set_ylim(94_400, 95_650)
    ax.set_xticks([2, 4, 8])
    ax.set_xlabel("Configured sequence slots")
    ax.legend(loc="upper left", frameon=False, labelcolor=TEXT)

    fig.text(
        0.055, 0.035,
        f"{direct['date']}   •   Release profile: 500,000 total tokens · eight sequence slots",
        color=MUTED, fontsize=10,
    )
    fig.savefig(output, dpi=150, facecolor=BG)
    plt.close(fig)


def draw_hero(output):
    fig = plt.figure(figsize=(11, 3.2), facecolor=BG)
    fig.add_artist(plt.Rectangle((0.055, 0.18), 0.004, 0.66, transform=fig.transFigure, color=MINT))
    fig.text(0.083, 0.72, "somora  /  EXL3 INFERENCE RECIPE", color=MINT, fontsize=13, weight="bold")
    fig.text(0.083, 0.45, "Amazon Ergo 1.1T", fontsize=42, weight="bold")
    fig.text(0.083, 0.24, "4× RTX PRO 6000 Blackwell  ·  Single-host PCIe", fontsize=19, color=MUTED)
    fig.savefig(output, dpi=150, facecolor=BG, pil_kwargs={"lossless": True})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, default=ROOT / "bench")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    proxy, direct, sweep = load_runs(args.bench_dir)
    (args.output_root / "docs").mkdir(parents=True, exist_ok=True)
    (args.output_root / ".github").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    })
    draw_benchmarks(proxy, direct, sweep, args.output_root / "docs/benchmarks-4x-rtx-pro-6000.png")
    draw_hero(args.output_root / ".github/image.webp")


if __name__ == "__main__":
    main()
