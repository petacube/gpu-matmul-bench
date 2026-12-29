"""usage: python python/plot.py  (from the repository root). Reads results/gpu_f32.csv and writes figures/gpu_f32_vs_n.png."""
import csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"), ("#f2a600", "D"), ("#ee7fac", "v")]
head, *rows = list(csv.reader(open("results/gpu_f32.csv")))
ns = [int(n) for n in head[1:]]
fig, ax = plt.subplots(figsize=(8, 4.8))
for row, (color, marker) in zip(rows, STYLE):
    ax.plot(ns, [float(v) for v in row[1:]], color=color, marker=marker, markersize=7, linewidth=2, label=row[0])
ax.set_xscale("log", base=2); ax.set_xticks(ns, ns); ax.set_ylim(bottom=0)
ax.set_xlabel("n", color="#666666"); ax.set_ylabel("GFLOP/s (higher is better)", color="#666666")
ax.set_title("Dense n x n matmul on the GPU, f32", loc="left", color="#191919")
ax.grid(color="#e6e6e6"); ax.tick_params(colors="#666666")
for s in ax.spines.values(): s.set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig("figures/gpu_f32_vs_n.png", dpi=130, facecolor="white")
