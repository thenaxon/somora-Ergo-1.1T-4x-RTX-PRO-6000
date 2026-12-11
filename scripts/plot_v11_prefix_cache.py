#!/usr/bin/env python3
"""v1.1 release graphic: prefix-cache follow-up latency, v1.0 vs v1.1.

Data: paired v1.0 vs v1.1 qualification run on 4x RTX PRO 6000 (2026-12-11):
first follow-up probe after a cold producer prompt, plus the speed controls from the release notes.
Run: uv run --no-project --with matplotlib python scripts/plot_v11_prefix_cache.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent / "docs"

BG, PANEL, GRID = "#0b0f0e", "#111816", "#1f2a27"
TEXT, MUTED = "#e9efec", "#8a9a95"
MINT, SPARK = "#6ee7b7", "#3a4744"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
})

# first follow-up latency (s) after a cold producer prompt
groups = ["40K-token session", "106K-token session"]
v10 = [17.042, 17.033]
v11 = [2.572, 2.569]
hits = ("0%", "85.7%")

controls = [
    ("Decode, 1 request", "153", "157", "tok/s"),
    ("Decode, 8 parallel", "411", "412", "tok/s"),
    ("Prefill, 32K prompt", "1,758", "1,778", "tok/s"),
    ("Decode at 250K context", "142.9", "142.6", "tok/s"),
    ("Quality gate", "6/6 · exact", "6/6 · exact", "plus 250K / 480K needle tests"),
]

fig = plt.figure(figsize=(20.48, 10.24), dpi=100, facecolor=BG)
fig.text(0.05, 0.925, "Ergo recipe v1.1 — long agent sessions, 6.6× faster follow-ups",
         fontsize=30, fontweight="bold", color=TEXT)
fig.text(0.05, 0.875, "Amazon Ergo 1.1T on 4× RTX PRO 6000 Blackwell, one box, PCIe, 500k context  ·  "
         "DSpark prefix-cache fix from spark-ergo, ported to the TP4 PCIe KV pool",
         fontsize=15, color=MUTED)

# ---------- left: latency ----------
ax = fig.add_axes([0.05, 0.19, 0.50, 0.57], facecolor=PANEL)
fig.text(0.05, 0.795, "First follow-up after a long prompt (seconds, lower is better)",
         fontsize=19, fontweight="bold", color=TEXT)
x = range(len(groups))
w = 0.36
b0 = ax.bar([i - w / 2 for i in x], v10, w, color=SPARK, edgecolor="#55625f", label="v1.0 (no prefix reuse)")
b1 = ax.bar([i + w / 2 for i in x], v11, w, color=MINT, edgecolor=MINT, label="v1.1 (prefix cache)")
for i in x:
    ax.text(i - w / 2, v10[i] + 0.35, f"{v10[i]:.1f} s", ha="center", fontsize=17, fontweight="bold", color="#b8c4c0")
    ax.text(i + w / 2, v11[i] + 0.35, f"{v11[i]:.1f} s", ha="center", fontsize=17, fontweight="bold", color=TEXT)
    ax.text(i + w / 2, v11[i] + 2.1, f"{v10[i] / v11[i]:.1f}×", ha="center", fontsize=15, fontweight="bold",
            color=BG, bbox=dict(boxstyle="round,pad=0.35", fc=MINT, ec="none"))
    ax.text(i, -2.6, f"cache hits {hits[0]} → {hits[1]}", ha="center", fontsize=13, color=MUTED)
ax.set_xticks(list(x))
ax.set_xticklabels(groups, fontsize=16, fontweight="bold", color=TEXT)
ax.tick_params(axis="x", pad=8, length=0)
ax.set_ylim(0, 20)
ax.set_ylabel("Time to answer the follow-up (s)", fontsize=13)
ax.yaxis.grid(True, color=GRID, linestyle="--", linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=13, labelcolor=TEXT)

# ---------- right: unchanged ----------
fig.text(0.61, 0.795, "Everything else unchanged", fontsize=19, fontweight="bold", color=TEXT)
ax2 = fig.add_axes([0.61, 0.19, 0.34, 0.57], facecolor=PANEL)
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.set_xticks([])
ax2.set_yticks([])
for s in ax2.spines.values():
    s.set_color(GRID)
ax2.text(0.62, 0.91, "v1.0", ha="center", fontsize=14, color=MUTED, fontweight="bold")
ax2.text(0.86, 0.91, "v1.1", ha="center", fontsize=14, color=MINT, fontweight="bold")
rows = len(controls)
for k, (label, a, b, unit) in enumerate(controls):
    y = 0.78 - k * 0.15
    ax2.plot([0.04, 0.96], [y - 0.075, y - 0.075], color=GRID, linewidth=0.8)
    ax2.text(0.05, y + 0.02, label, fontsize=13.5, color=TEXT, va="center")
    if unit:
        ax2.text(0.05, y - 0.035, unit, fontsize=11, color=MUTED, va="center")
    ax2.text(0.62, y, a, ha="center", fontsize=14, color="#b8c4c0", va="center")
    ax2.text(0.86, y, b, ha="center", fontsize=14, color=TEXT, fontweight="bold", va="center")

fig.text(0.05, 0.035,
         "Hardware: 4× NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, sm_120, PCIe, no NVLink) in one host  ·  "
         "paired v1.0 vs v1.1 runs, cold producer prompt then first follow-up  ·  measured 2026-12-11",
         fontsize=12.5, color=MUTED)

out = HERE / "v11-prefix-cache.png"
fig.savefig(out, facecolor=BG)
print(out)


# ---------- X / social version, 1200x675 ----------
plt.close(fig)
fig = plt.figure(figsize=(12, 6.75), dpi=100, facecolor=BG)
fig.text(0.05, 0.89, "Ergo recipe v1.1: 6.6× faster follow-ups", fontsize=25, fontweight="bold", color=TEXT)
fig.text(0.05, 0.835, "Amazon Ergo 1.1T · 4× RTX PRO 6000 · one box, PCIe · 500k context",
         fontsize=13, color=MUTED)
fig.text(0.05, 0.745, "First follow-up after a long prompt (s)", fontsize=14, fontweight="bold", color=TEXT)
ax = fig.add_axes([0.05, 0.17, 0.53, 0.55], facecolor=PANEL)
labels = ["40K session", "106K session"]
for i in x:
    ax.bar(i - w / 2, v10[i], w, color=SPARK, edgecolor="#55625f", label="v1.0" if i == 0 else None)
    ax.bar(i + w / 2, v11[i], w, color=MINT, edgecolor=MINT, label="v1.1" if i == 0 else None)
    ax.text(i - w / 2, v10[i] + 0.4, f"{v10[i]:.1f} s", ha="center", fontsize=14, fontweight="bold", color="#b8c4c0")
    ax.text(i + w / 2, v11[i] + 0.4, f"{v11[i]:.1f} s", ha="center", fontsize=14, fontweight="bold", color=TEXT)
    ax.text(i + w / 2, v11[i] + 2.6, f"{v10[i] / v11[i]:.1f}×", ha="center", fontsize=13, fontweight="bold",
            color=BG, bbox=dict(boxstyle="round,pad=0.3", fc=MINT, ec="none"))
ax.set_xticks(list(x))
ax.set_xticklabels(labels, fontsize=13, fontweight="bold", color=TEXT)
ax.tick_params(axis="x", length=0, pad=6)
ax.tick_params(axis="y", labelsize=10)
ax.set_ylim(0, 20)
ax.yaxis.grid(True, color=GRID, linestyle="--", linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=11, labelcolor=TEXT)

fig.text(0.635, 0.745, "Everything else unchanged", fontsize=14, fontweight="bold", color=TEXT)
ax2 = fig.add_axes([0.635, 0.17, 0.315, 0.55], facecolor=PANEL)
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.set_xticks([]); ax2.set_yticks([])
for s in ax2.spines.values():
    s.set_color(GRID)
ax2.text(0.62, 0.88, "v1.0", ha="center", fontsize=11.5, color=MUTED, fontweight="bold")
ax2.text(0.86, 0.88, "v1.1", ha="center", fontsize=11.5, color=MINT, fontweight="bold")
short = [("Decode, 1 req", "153", "157"), ("Decode, 8 parallel", "411", "412"), ("Quality gate", "6/6", "6/6")]
for k, (label, a, b) in enumerate(short):
    y = 0.68 - k * 0.24
    ax2.text(0.05, y, label, fontsize=12, color=TEXT, va="center")
    ax2.text(0.62, y, a, ha="center", fontsize=13, color="#b8c4c0", va="center")
    ax2.text(0.86, y, b, ha="center", fontsize=13, color=TEXT, fontweight="bold", va="center")
    ax2.plot([0.04, 0.96], [y - 0.12, y - 0.12], color=GRID, linewidth=0.8)
ax2.text(0.05, 0.06, "decode in tok/s · cache hits 0% → 85.7%", fontsize=9.5, color=MUTED)

fig.text(0.05, 0.05, "Measured 2026-12-11 · paired v1.0 vs v1.1 runs · github.com/thenaxon/somora-Ergo-1.1T-4x-RTX-PRO-6000",
         fontsize=9.5, color=MUTED)
out = HERE / "v11-prefix-cache-x-1200x675.png"
fig.savefig(out, facecolor=BG)
print(out)
