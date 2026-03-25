import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Arc, Wedge
from matplotlib.colors import LinearSegmentedColormap

# ── Actual model values ──────────────────────────────────────────
TP, FN, FP, TN = 4454, 26, 10, 4373
total = TP + FN + FP + TN

accuracy    = (TP + TN) / total * 100
precision   = TP / (TP + FP) * 100
recall      = TP / (TP + FN) * 100
f1          = 2 * precision * recall / (precision + recall)
specificity = TN / (TN + FP) * 100
fpr         = FP / (FP + TN) * 100   # False Positive Rate

metrics = {
    "Accuracy":    accuracy,
    "Precision":   precision,
    "Recall":      recall,
    "F1-Score":    f1,
    "Specificity": specificity,
}

colors = {
    "Accuracy":    "#4fc3f7",
    "Precision":   "#69f0ae",
    "Recall":      "#ffd54f",
    "F1-Score":    "#ff8a65",
    "Specificity": "#ce93d8",
}

# ════════════════════════════════════════════════════════════════
# Figure
# ════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 10), facecolor="#0a0e1a")

gs = gridspec.GridSpec(
    2, 4,
    figure=fig,
    hspace=0.45, wspace=0.35,
    left=0.05, right=0.97,
    top=0.88, bottom=0.07,
)

# ── helper: semi-circular gauge ──────────────────────────────────
def draw_gauge(ax, value, label, color, bg="#1c2336"):
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.35, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor("#0a0e1a")

    # Background arc (grey)
    theta = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#1e2a40", lw=16,
            solid_capstyle="round")

    # Filled arc
    fill_theta = np.linspace(np.pi, np.pi - np.pi * (value / 100), 200)
    ax.plot(np.cos(fill_theta), np.sin(fill_theta), color=color, lw=16,
            solid_capstyle="round", alpha=0.92)

    # Glow effect (thicker, semi-transparent)
    ax.plot(np.cos(fill_theta), np.sin(fill_theta), color=color, lw=22,
            solid_capstyle="round", alpha=0.18)

    # Centre value text
    ax.text(0, 0.18, f"{value:.2f}%", ha="center", va="center",
            fontsize=17, fontweight="bold", color=color)

    # Label below
    ax.text(0, -0.25, label, ha="center", va="center",
            fontsize=12, fontweight="bold", color="#cfd8dc")

    # Min / Max ticks
    ax.text(-1.05, -0.07, "0%",   ha="center", fontsize=8, color="#546e7a")
    ax.text( 1.05, -0.07, "100%", ha="center", fontsize=8, color="#546e7a")


# ── Row 0: 5 gauges ──────────────────────────────────────────────
gauge_positions = [(0, 0), (0, 1), (0, 2), (0, 3)]
names_row0 = ["Accuracy", "Precision", "Recall", "F1-Score"]

for col, name in enumerate(names_row0):
    ax = fig.add_subplot(gs[0, col])
    draw_gauge(ax, metrics[name], name, colors[name])

# Specificity gauge centered on row 1 col 0
ax_spec = fig.add_subplot(gs[1, 0])
draw_gauge(ax_spec, metrics["Specificity"], "Specificity", colors["Specificity"])


# ── Horizontal bar chart (row 1, cols 1-3) ───────────────────────
ax_bar = fig.add_subplot(gs[1, 1:])
ax_bar.set_facecolor("#0a0e1a")

names  = list(metrics.keys())
values = [metrics[n] for n in names]
clrs   = [colors[n]  for n in names]

y_pos = np.arange(len(names))

# Background full bars
ax_bar.barh(y_pos, [100]*len(names), color="#1c2336", height=0.55,
            left=0, align="center")

# Actual bars with glow
for i, (val, c) in enumerate(zip(values, clrs)):
    # glow
    ax_bar.barh(i, val, color=c, height=0.68, alpha=0.15, align="center")
    # bar
    ax_bar.barh(i, val, color=c, height=0.50, alpha=0.92, align="center")
    # value label
    ax_bar.text(val - 1.2, i, f"{val:.2f}%",
                ha="right", va="center", fontsize=11,
                fontweight="bold", color="#0a0e1a")

ax_bar.set_yticks(y_pos)
ax_bar.set_yticklabels(names, fontsize=12, color="#cfd8dc", fontweight="bold")
ax_bar.set_xlim(97.5, 100.5)
ax_bar.set_xlabel("Score (%)", fontsize=11, color="#90a4ae", labelpad=8)
ax_bar.set_title("Metric Comparison", fontsize=13, color="#ffffff",
                 fontweight="bold", pad=10)
ax_bar.tick_params(axis="x", colors="#546e7a", labelsize=10)
ax_bar.spines["top"].set_visible(False)
ax_bar.spines["right"].set_visible(False)
ax_bar.spines["left"].set_visible(False)
ax_bar.spines["bottom"].set_edgecolor("#1e2a40")
ax_bar.xaxis.set_tick_params(color="#1e2a40")

# Gridlines
for xv in np.arange(97.5, 101, 0.5):
    ax_bar.axvline(xv, color="#1e2a40", linewidth=0.8, linestyle="--")


# ── Stats summary strip ──────────────────────────────────────────
stats_ax = fig.add_axes([0.05, 0.01, 0.92, 0.055])
stats_ax.set_facecolor("#111827")
stats_ax.axis("off")

summary_items = [
    ("True Positive",  TP,    "#69f0ae"),
    ("True Negative",  TN,    "#4fc3f7"),
    ("False Positive", FP,    "#ff8a65"),
    ("False Negative", FN,    "#ffd54f"),
    ("Total Samples",  total, "#ffffff"),
]

x_step = 1 / len(summary_items)
for i, (lbl, val, col) in enumerate(summary_items):
    xc = (i + 0.5) * x_step
    stats_ax.text(xc, 0.72, str(val), ha="center", va="center",
                  fontsize=14, fontweight="bold", color=col,
                  transform=stats_ax.transAxes)
    stats_ax.text(xc, 0.18, lbl, ha="center", va="center",
                  fontsize=9, color="#78909c",
                  transform=stats_ax.transAxes)

# Separators
for i in range(1, len(summary_items)):
    stats_ax.axvline(i * x_step, color="#1e2a40", linewidth=1)


# ── Main title ───────────────────────────────────────────────────
fig.text(0.5, 0.945, "Bone Fracture Detection  ·  Performance Metrics Dashboard",
         ha="center", fontsize=17, fontweight="bold", color="#ffffff")
fig.text(0.5, 0.915, "CNN Model  |  Binary Classification  (Fracture vs Normal)",
         ha="center", fontsize=11, color="#78909c")

output_path = "performance_metrics.png"
plt.savefig(output_path, dpi=180, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"Saved -> {output_path}")
