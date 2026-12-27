import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

GRAPHS_DIR.mkdir(exist_ok=True)

# Load saved benchmark results
with open(RESULTS_DIR / "benchmark_summary.json") as f:
    results = json.load(f)

models = ["small", "large", "adaptive"]
names = ["Lightweight", "Heavyweight", "Adaptive"]
colors = ["#64748b", "#6366f1", "#0d9488"]

# 1. Accuracy comparison
accuracies = [
    results[m]["accuracy"] * 100 for m in models
]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(names, accuracies, color=colors)

ax.bar_label(bars, fmt="%.2f%%", padding=5)
ax.set_ylabel("Test Accuracy (%)")
ax.set_title("Classification Accuracy Comparison")
ax.set_ylim(0, 100)

fig.tight_layout()
fig.savefig(
    GRAPHS_DIR / "accuracy_comparison.png", dpi=200
)
plt.close(fig)


# 2. Latency comparison
metrics = [
    "mean_latency",
    "median_latency",
    "p95_latency"
]

metric_names = ["Mean", "Median", "P95"]

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(9, 5))

for i, metric in enumerate(metrics):

    values = [results[m][metric] for m in models]

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=metric_names[i]
    )

    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)

ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylabel("Latency (ms)")
ax.set_title("CPU Inference Latency Comparison")
ax.legend()
ax.set_ylim(0, ax.get_ylim()[1] * 1.15)

fig.tight_layout()
fig.savefig(
    GRAPHS_DIR / "latency_comparison.png", dpi=200
)
plt.close(fig)


# 3. Adaptive routing distribution
escalation = results["adaptive"]["escalation_rate"]

fig, ax = plt.subplots(figsize=(7, 5))

ax.pie(
    [1 - escalation, escalation],
    labels=["Lightweight only", "Both models"],
    colors=["#0d9488", "#6366f1"],
    autopct="%1.2f%%",
    startangle=90,
    wedgeprops={"width": 0.45}
)

ax.set_title("Adaptive Inference Routing Distribution")

fig.tight_layout()
fig.savefig(
    GRAPHS_DIR / "routing_distribution.png", dpi=200
)
plt.close(fig)

print("Graphs saved to:", GRAPHS_DIR)
