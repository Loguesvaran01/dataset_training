"""
==============================================================
  Bone Fracture Detection — Accuracy & Prediction Dashboard
==============================================================
  Generates a single high-quality figure with 4 panels:
    1. Accuracy gauge / donut chart
    2. Confusion matrix heatmap
    3. Per-class Precision / Recall / F1 bar chart
    4. Key metrics summary card
==============================================================
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Wedge
import seaborn as sns

# ── Live results from model_evaluation.py run ─────────────────────────────────
ACCURACY    = 98.4208
SENSITIVITY = 97.8818   # Recall - Fracture
SPECIFICITY = 98.9726   # Recall - Normal

TP, FN = 878, 19
FP, TN = 9,   867

CATEGORIES  = ["Fracture", "Normal"]
CM          = np.array([[TP, FN], [FP, TN]])

PRECISION   = [0.9899, 0.9786]
RECALL      = [0.9788, 0.9897]
F1          = [0.9843, 0.9841]

MACRO_F1    = 98.4207
WEIGHTED_F1 = 98.4208
TOTAL_TEST  = 1773

OUTPUT_DIR  = "evaluation_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Color palette ──────────────────────────────────────────────────────────────
BG          = "#0f0f1a"
PANEL_BG    = "#16162a"
ACCENT1     = "#7c6af7"   # purple  – fracture
ACCENT2     = "#22d3a5"   # teal    – normal
ACCENT3     = "#f9c846"   # gold    – accuracy
ACCENT4     = "#f76c6c"   # red     – errors
TEXT_MAIN   = "#e8e8ff"
TEXT_SUB    = "#8888aa"
GRID_LINE   = "#2a2a44"

# ── Figure layout ──────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 14), facecolor=BG)
fig.suptitle(
    "Bone Fracture Detection  ·  Model Accuracy & Prediction Report",
    fontsize=22, fontweight="bold", color=TEXT_MAIN,
    y=0.97, fontfamily="DejaVu Sans"
)

gs = gridspec.GridSpec(
    2, 3,
    figure=fig,
    hspace=0.42, wspace=0.35,
    left=0.06, right=0.97,
    top=0.91, bottom=0.06
)

# ══════════════════════════════════════════════════════════════════════════════
# PANEL 1 — Accuracy Donut (top-left, spans 1 col)
# ══════════════════════════════════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[0, 0])
ax1.set_facecolor(PANEL_BG)
ax1.set_aspect("equal")

correct   = ACCURACY
incorrect = 100 - ACCURACY

donut_colors = [ACCENT3, "#2a2a3e"]
wedge_props  = {"width": 0.38, "edgecolor": BG, "linewidth": 3}

wedges, _ = ax1.pie(
    [correct, incorrect],
    colors=donut_colors,
    startangle=90,
    counterclock=False,
    wedgeprops=wedge_props
)

# Glow ring
glow_wedge = Wedge((0, 0), 0.62, 0, 360, width=0.04,
                   facecolor=ACCENT3, alpha=0.18)
ax1.add_patch(glow_wedge)

# Center text
ax1.text(0, 0.10, f"{ACCURACY:.2f}%",
         ha="center", va="center",
         fontsize=26, fontweight="bold", color=ACCENT3)
ax1.text(0, -0.18, "ACCURACY",
         ha="center", va="center",
         fontsize=11, color=TEXT_SUB, fontweight="bold")
ax1.text(0, -0.38, f"{int(TOTAL_TEST * ACCURACY / 100)} / {TOTAL_TEST} correct",
         ha="center", va="center",
         fontsize=9.5, color=TEXT_SUB)

ax1.set_xlim(-1.1, 1.1)
ax1.set_ylim(-1.1, 1.1)
ax1.set_title("Overall Accuracy", fontsize=13, color=TEXT_MAIN,
              pad=12, fontweight="bold")
ax1.axis("off")

# ══════════════════════════════════════════════════════════════════════════════
# PANEL 2 — Confusion Matrix heatmap (top-center)
# ══════════════════════════════════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_facecolor(PANEL_BG)

cmap = sns.color_palette(["#1e1e3a", "#3a3a7a", ACCENT1], as_cmap=True)

sns.heatmap(
    CM,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CATEGORIES,
    yticklabels=CATEGORIES,
    linewidths=2,
    linecolor=BG,
    annot_kws={"size": 22, "weight": "bold", "color": "white"},
    cbar=False,
    ax=ax2
)

ax2.set_title("Confusion Matrix", fontsize=13, color=TEXT_MAIN,
              pad=12, fontweight="bold")
ax2.set_xlabel("Predicted Label", fontsize=11, color=TEXT_SUB, labelpad=8)
ax2.set_ylabel("True Label",      fontsize=11, color=TEXT_SUB, labelpad=8)
ax2.tick_params(colors=TEXT_MAIN, labelsize=11)
ax2.xaxis.set_tick_params(bottom=False)
ax2.yaxis.set_tick_params(left=False)

# Corner labels  TP / FN / FP / TN
labels_cm = [["TP ✓", "FN ✗"], ["FP ✗", "TN ✓"]]
label_colors = [[ACCENT2, ACCENT4], [ACCENT4, ACCENT2]]
for i in range(2):
    for j in range(2):
        ax2.text(j + 0.5, i + 0.78, labels_cm[i][j],
                 ha="center", va="center",
                 fontsize=8.5, color=label_colors[i][j], fontweight="bold")

# ══════════════════════════════════════════════════════════════════════════════
# PANEL 3 — Per-class metrics bar chart (top-right)
# ══════════════════════════════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[0, 2])
ax3.set_facecolor(PANEL_BG)

metrics      = ["Precision", "Recall", "F1-Score"]
bar_colors   = [ACCENT1, ACCENT2, ACCENT3]
x            = np.arange(len(CATEGORIES))
bar_w        = 0.22
values_data  = [PRECISION, RECALL, F1]

for i, (metric, color, vals) in enumerate(zip(metrics, bar_colors, values_data)):
    bars = ax3.bar(x + i * bar_w, vals, bar_w,
                   label=metric, color=color, alpha=0.88,
                   edgecolor=BG, linewidth=1.2,
                   zorder=3)
    for bar in bars:
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f"{bar.get_height()*100:.2f}%",
            ha="center", va="bottom",
            color=TEXT_MAIN, fontsize=8, fontweight="bold"
        )

ax3.set_ylim(0.96, 1.025)
ax3.set_xticks(x + bar_w)
ax3.set_xticklabels(CATEGORIES, fontsize=12, color=TEXT_MAIN)
ax3.set_yticks(np.arange(0.96, 1.02, 0.01))
ax3.set_yticklabels([f"{v*100:.0f}%" for v in np.arange(0.96, 1.02, 0.01)],
                    color=TEXT_SUB, fontsize=9)
ax3.set_title("Per-Class Metrics", fontsize=13, color=TEXT_MAIN,
              pad=12, fontweight="bold")
ax3.set_xlabel("Class",  fontsize=11, color=TEXT_SUB)
ax3.set_ylabel("Score",  fontsize=11, color=TEXT_SUB)
ax3.legend(fontsize=10, facecolor=PANEL_BG, labelcolor=TEXT_MAIN,
           edgecolor=GRID_LINE, framealpha=0.8)
ax3.grid(axis="y", linestyle="--", alpha=0.2, color=TEXT_SUB, zorder=0)
ax3.spines[:].set_color(GRID_LINE)
ax3.tick_params(axis="x", bottom=False, colors=TEXT_MAIN)

# ══════════════════════════════════════════════════════════════════════════════
# PANEL 4 — Horizontal metric bars (bottom-left + center)
# ══════════════════════════════════════════════════════════════════════════════
ax4 = fig.add_subplot(gs[1, :2])
ax4.set_facecolor(PANEL_BG)
ax4.set_xlim(0, 100)

metric_rows = [
    ("Overall Accuracy",        ACCURACY,    ACCENT3),
    ("Sensitivity  (Fracture)", SENSITIVITY, ACCENT1),
    ("Specificity  (Normal)",   SPECIFICITY, ACCENT2),
    ("Macro Avg F1-Score",      MACRO_F1,    "#e888e8"),
    ("Weighted Avg F1-Score",   WEIGHTED_F1, "#88c8ff"),
]

bar_height  = 0.48
y_positions = np.linspace(0.85, 0.10, len(metric_rows))

ax4.set_xlim(0, 1)
ax4.set_ylim(0, 1)
ax4.axis("off")
ax4.set_title("All Key Metrics at a Glance", fontsize=13, color=TEXT_MAIN,
              pad=12, fontweight="bold")

for idx, (label, value, color) in enumerate(metric_rows):
    y   = y_positions[idx]
    pct = value / 100.0

    # Background bar
    bg_bar = FancyBboxPatch((0.22, y - bar_height/2 * 0.6),
                            0.72, bar_height * 0.6,
                            boxstyle="round,pad=0.005",
                            facecolor="#1e1e3a", edgecolor="none")
    ax4.add_patch(bg_bar)

    # Filled bar
    fill_bar = FancyBboxPatch((0.22, y - bar_height/2 * 0.6),
                              0.72 * pct, bar_height * 0.6,
                              boxstyle="round,pad=0.005",
                              facecolor=color, edgecolor="none", alpha=0.85)
    ax4.add_patch(fill_bar)

    # Label (left)
    ax4.text(0.0, y, label, ha="left", va="center",
             fontsize=10.5, color=TEXT_MAIN, fontweight="bold")

    # Value (right)
    ax4.text(0.965, y, f"{value:.4f}%", ha="right", va="center",
             fontsize=11, color=color, fontweight="bold")

# ══════════════════════════════════════════════════════════════════════════════
# PANEL 5 — Prediction Breakdown (bottom-right)
# ══════════════════════════════════════════════════════════════════════════════
ax5 = fig.add_subplot(gs[1, 2])
ax5.set_facecolor(PANEL_BG)
ax5.axis("off")
ax5.set_title("Prediction Breakdown", fontsize=13, color=TEXT_MAIN,
              pad=12, fontweight="bold")

correct_total   = TP + TN
incorrect_total = FN + FP

# Big donut
donut2_vals   = [correct_total, incorrect_total]
donut2_colors = [ACCENT2, ACCENT4]
wedge2_props  = {"width": 0.35, "edgecolor": BG, "linewidth": 2.5}

ax5.set_aspect("equal")
ax5.set_xlim(-1.3, 1.3)
ax5.set_ylim(-1.3, 1.3)

wedges2, _ = ax5.pie(
    donut2_vals,
    colors=donut2_colors,
    startangle=90,
    counterclock=False,
    wedgeprops=wedge2_props
)

ax5.text(0,  0.12, f"{correct_total}", ha="center", va="center",
         fontsize=24, fontweight="bold", color=ACCENT2)
ax5.text(0, -0.14, "CORRECT", ha="center", va="center",
         fontsize=10, color=TEXT_SUB, fontweight="bold")

# Legend below
legend_items = [
    mpatches.Patch(color=ACCENT2, label=f"Correct: {correct_total}"),
    mpatches.Patch(color=ACCENT4, label=f"Wrong:   {incorrect_total}"),
]
ax5.legend(handles=legend_items,
           loc="lower center", bbox_to_anchor=(0, -0.18),
           fontsize=10, facecolor=PANEL_BG, labelcolor=TEXT_MAIN,
           edgecolor=GRID_LINE, framealpha=0.8,
           ncol=2)

# Small stat boxes
stats = [
    (f"TP: {TP}", ACCENT2, -0.90, -0.82),
    (f"TN: {TN}", ACCENT2,  0.10, -0.82),
    (f"FP: {FP}", ACCENT4, -0.90, -1.08),
    (f"FN: {FN}", ACCENT4,  0.10, -1.08),
]
for text, color, x_pos, y_pos in stats:
    ax5.text(x_pos, y_pos, text, ha="left", va="center",
             fontsize=9.5, color=color, fontweight="bold")

# ── Footer ─────────────────────────────────────────────────────────────────────
fig.text(0.5, 0.015,
         f"Dataset: 8,863 images  |  Test Set: 1,773 images (20%)  |  "
         f"Model: CNN (fracture_model.h5)  |  Test Split seed: 42",
         ha="center", fontsize=9, color=TEXT_SUB, style="italic")

# ── Save ───────────────────────────────────────────────────────────────────────
out_path = os.path.join(OUTPUT_DIR, "accuracy_prediction_dashboard.png")
plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=BG)
plt.close(fig)
print(f"Saved -> {out_path}")
