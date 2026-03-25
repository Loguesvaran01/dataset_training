import matplotlib
matplotlib.use("Agg")  # save without opening a window
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# ── YOUR ACTUAL confusion matrix values ──────────────────────────
# Rows = Actual, Columns = Predicted  →  [fracture, normal]
cm = np.array([
    [4454,   26],   # Actual fracture → TP, FN
    [  10, 4373],   # Actual normal   → FP, TN
])

categories = ["fracture", "normal"]
total      = int(cm.sum())
TP, FN     = int(cm[0, 0]), int(cm[0, 1])
FP, TN     = int(cm[1, 0]), int(cm[1, 1])

accuracy    = (TP + TN) / total * 100
precision   = TP / (TP + FP) * 100
recall      = TP / (TP + FN) * 100
f1          = 2 * precision * recall / (precision + recall)
specificity = TN / (TN + FP) * 100

# ── Colormap matching your original dark-blue style ───────────────
cmap = LinearSegmentedColormap.from_list(
    "bone_cm", ["#d6e8f7", "#0d2b6e"], N=256
)

# ── Layout ────────────────────────────────────────────────────────
fig = plt.figure(figsize=(13, 7), facecolor="#0f1117")
ax_cm    = fig.add_axes([0.05, 0.12, 0.50, 0.72])
ax_stats = fig.add_axes([0.62, 0.12, 0.35, 0.72])

# ── Heatmap ───────────────────────────────────────────────────────
annot_labels = np.array([
    [f"{TP}\n(True Positive)",  f"{FN}\n(False Negative)"],
    [f"{FP}\n(False Positive)", f"{TN}\n(True Negative)"],
])

sns.heatmap(
    cm, ax=ax_cm,
    annot=annot_labels, fmt="",
    cmap=cmap,
    linewidths=2, linecolor="#0f1117",
    xticklabels=categories, yticklabels=categories,
    cbar=True,
    annot_kws={"size": 14, "weight": "bold", "color": "white"},
)

cbar = ax_cm.collections[0].colorbar
cbar.ax.tick_params(colors="#e0e6f0", labelsize=10)
cbar.outline.set_edgecolor("#2a3448")

ax_cm.set_facecolor("#0f1117")
ax_cm.set_xlabel("Predicted", fontsize=13, color="#e0e6f0", labelpad=12, fontweight="bold")
ax_cm.set_ylabel("Actual",    fontsize=13, color="#e0e6f0", labelpad=12, fontweight="bold")
ax_cm.tick_params(colors="#e0e6f0", labelsize=12)
ax_cm.set_title("Confusion Matrix", fontsize=16, color="#ffffff", pad=16, fontweight="bold")
for spine in ax_cm.spines.values():
    spine.set_edgecolor("#2a3448")

# Cyan border on correct-prediction cells
for i in range(2):
    ax_cm.add_patch(plt.Rectangle((i, i), 1, 1, fill=False, edgecolor="#00d4aa", lw=2.5))

# ── Metrics Panel ─────────────────────────────────────────────────
ax_stats.set_facecolor("#0f1117")
ax_stats.axis("off")

ax_stats.text(0.5, 0.97, "📊  Model Metrics",
              transform=ax_stats.transAxes,
              fontsize=14, color="#ffffff", fontweight="bold",
              ha="center", va="top")

metrics = [
    ("Accuracy",    f"{accuracy:.2f}%",    "#4fc3f7"),
    ("Precision",   f"{precision:.2f}%",   "#a5d6a7"),
    ("Recall",      f"{recall:.2f}%",      "#ffcc80"),
    ("F1-Score",    f"{f1:.2f}%",          "#ef9a9a"),
    ("Specificity", f"{specificity:.2f}%", "#ce93d8"),
]

y_pos = 0.84
for name, value, color in metrics:
    ax_stats.add_patch(mpatches.FancyBboxPatch(
        (0.05, y_pos - 0.055), 0.90, 0.09,
        boxstyle="round,pad=0.01",
        linewidth=0, facecolor="#1c2336",
        transform=ax_stats.transAxes, clip_on=False,
    ))
    ax_stats.text(0.12, y_pos, name,  transform=ax_stats.transAxes,
                  fontsize=12, color="#b0bec5", va="center")
    ax_stats.text(0.88, y_pos, value, transform=ax_stats.transAxes,
                  fontsize=13, color=color, fontweight="bold", va="center", ha="right")
    y_pos -= 0.14

y_pos -= 0.04
ax_stats.text(0.5, y_pos, "Class Distribution",
              transform=ax_stats.transAxes,
              fontsize=12, color="#90a4ae", ha="center", va="top")

for label, count, color in [
    ("Fracture samples", TP + FN, "#4fc3f7"),
    ("Normal samples",   FP + TN, "#a5d6a7"),
    ("Total samples",    total,   "#ffffff"),
]:
    y_pos -= 0.09
    ax_stats.text(0.12, y_pos, label,      transform=ax_stats.transAxes,
                  fontsize=11, color="#b0bec5", va="center")
    ax_stats.text(0.88, y_pos, str(count), transform=ax_stats.transAxes,
                  fontsize=11, color=color, fontweight="bold", va="center", ha="right")

# Legend
legend_patch = mpatches.Patch(edgecolor="#00d4aa", facecolor="none",
                               linewidth=2, label="Correct predictions")
ax_cm.legend(handles=[legend_patch], loc="lower right",
             facecolor="#1c2336", edgecolor="#2a3448",
             labelcolor="#e0e6f0", fontsize=9)

fig.suptitle("Bone Fracture Detection  ·  CNN Model Evaluation",
             fontsize=15, color="#cfd8dc", y=0.97, fontweight="bold")

output_path = "confusion_matrix.png"
plt.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Saved -> {output_path}")
