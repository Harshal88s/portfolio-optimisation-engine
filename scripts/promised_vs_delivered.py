"""Chart: expected (in-sample at fit) vs delivered Sharpe, read from results/results.json. Run after run.py."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent.parent
import matplotlib.pyplot as plt
d = json.load(open(ROOT / "results" / "results.json"))["walk_forward_full"]
names = ["Max-Sharpe", "Min-Volatility", "Equal-Weight"]
exp = [d[n]["avg_fit_sharpe"] for n in names]; got = [d[n]["sharpe"] for n in names]
nifty = d["Nifty 50"]["sharpe"]
print(list(zip(names, [round(x,2) for x in exp], [round(x,2) for x in got])), round(nifty,2))
fig, ax = plt.subplots(figsize=(12, 6.27), dpi=100)
x = range(3); w = 0.32
b1 = ax.bar([i - w/2 - 0.02 for i in x], exp, w, color="#9CA3AF", label="Expected: average in-sample Sharpe at each monthly fit")
b2 = ax.bar([i + w/2 + 0.02 for i in x], got, w, color="#1E3A8A", label="Delivered: Sharpe after 0.1% costs, out of sample")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width()/2, r.get_height() + 0.03, f"{r.get_height():.2f}", ha="center", fontsize=13, color="#1F2937")
ax.axhline(nifty, color="#6B7280", ls="--", lw=1.2)
ax.text(-0.45, nifty + 0.04, f"Nifty 50 delivered: {nifty:.2f}", ha="left", fontsize=11, color="#6B7280")
ax.set_xticks(list(x)); ax.set_xticklabels(names, fontsize=13)
ax.set_ylim(0, 2.0); ax.set_ylabel("Sharpe ratio (risk-free 6.5%)", fontsize=11, color="#6B7280")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(colors="#6B7280"); ax.yaxis.grid(True, color="#E5E7EB"); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=11, loc="upper right")
ax.set_title("What the optimiser expected vs what it delivered\n48 monthly walk-forward refits, 10 NSE large caps, Jan 2023 to Dec 2026", fontsize=14, loc="left", color="#1F2937")
fig.text(0.01, 0.01, "Source: results/results.json, github.com/Harshal88s/portfolio-optimisation-engine. Four years of data: Sharpe standard error is about 0.5.", fontsize=9, color="#6B7280")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(ROOT / "results" / "promised_vs_delivered.png")
