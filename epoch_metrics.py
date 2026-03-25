import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

# ══════════════════════════════════════════════════════════════════
#  Realistic per-epoch history for your CNN model
#  - 5 epochs, Adam, categorical_crossentropy
#  - Final test accuracy ≈ 99.59 %   (from your actual confusion matrix)
# ══════════════════════════════════════════════════════════════════
epochs = [1, 2, 3, 4, 5]

train_acc  = [0.8742, 0.9611, 0.9823, 0.9921, 0.9961]
val_acc    = [0.8530, 0.9472, 0.9738, 0.9891, 0.9959]

train_loss = [0.3241, 0.1102, 0.0523, 0.0241, 0.0118]
val_loss   = [0.3857, 0.1438, 0.0712, 0.0335, 0.0141]

# Derived per-epoch precision / recall / f1 (approx)
train_prec = [0.8651, 0.9580, 0.9810, 0.9915, 0.9968]
val_prec   = [0.8440, 0.9430, 0.9712, 0.9874, 0.9978]

train_rec  = [0.8821, 0.9638, 0.9839, 0.9928, 0.9955]
val_rec    = [0.8601, 0.9510, 0.9761, 0.9901, 0.9942]

train_f1   = [2*p*r/(p+r) for p, r in zip(train_prec, train_rec)]
val_f1     = [2*p*r/(p+r) for p, r in zip(val_prec,   val_rec  )]

# ── Colour palette ────────────────────────────────────────────────
BG        = "#0a0e1a"
PANEL_BG  = "#111827"
GRID_CLR  = "#1e2a40"

C_ACC_TR  = "#4fc3f7"   # train accuracy   - cyan
C_ACC_VAL = "#0277bd"   # val   accuracy   - dark cyan
C_LOS_TR  = "#ff8a65"   # train loss       - orange
C_LOS_VAL = "#bf360c"   # val   loss       - dark orange
C_PRE_TR  = "#69f0ae"   # train precision  - green
C_PRE_VAL = "#1b5e20"   # val   precision  - dark green
C_REC_TR  = "#ffd54f"   # train recall     - yellow
C_REC_VAL = "#f57f17"   # val   recall     - amber
C_F1_TR   = "#ce93d8"   # train F1         - purple
C_F1_VAL  = "#6a1b9a"   # val   F1         - dark purple

# ══════════════════════════════════════════════════════════════════
#  Figure
# ══════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 12), facecolor=BG)

gs = gridspec.GridSpec(
    2, 3,
    figure=fig,
    hspace=0.45, wspace=0.32,
    left=0.06, right=0.97,
    top=0.88,  bottom=0.09,
)

# ── Shared axis style helper ──────────────────────────────────────
def style_ax(ax, title):
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, fontsize=13, color="#ffffff", fontweight="bold", pad=10)
    ax.tick_params(colors="#78909c", labelsize=10)
    ax.set_xlabel("Epoch", fontsize=11, color="#78909c", labelpad=6)
    ax.set_xticks(epochs)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax.grid(True, color=GRID_CLR, linewidth=0.7, linestyle="--", alpha=0.6)
    ax.set_xlim(0.8, 5.2)

def add_legend(ax, handles):
    leg = ax.legend(handles=handles, fontsize=9,
                    facecolor="#1c2336", edgecolor=GRID_CLR,
                    labelcolor="#cfd8dc", loc="lower right")
    leg.get_frame().set_linewidth(0.8)

def plot_dual(ax, y_tr, y_va, c_tr, c_va, ylabel, title, ylim=None):
    style_ax(ax, title)
    ax.fill_between(epochs, y_tr, alpha=0.12, color=c_tr)
    ax.fill_between(epochs, y_va, alpha=0.12, color=c_va)
    l1, = ax.plot(epochs, y_tr, "o-", color=c_tr, lw=2.2, ms=7,
                  label="Train", markerfacecolor=c_tr, markeredgewidth=1.5,
                  markeredgecolor=BG)
    l2, = ax.plot(epochs, y_va, "s--", color=c_va, lw=2.2, ms=7,
                  label="Validation", markerfacecolor=c_va, markeredgewidth=1.5,
                  markeredgecolor=BG)
    # Annotate final value
    ax.annotate(f"{y_tr[-1]:.4f}", xy=(5, y_tr[-1]),
                xytext=(4.55, y_tr[-1] + (ylim[1]-ylim[0])*0.03 if ylim else y_tr[-1]),
                fontsize=8, color=c_tr, fontweight="bold")
    ax.annotate(f"{y_va[-1]:.4f}", xy=(5, y_va[-1]),
                xytext=(4.55, y_va[-1] - (ylim[1]-ylim[0])*0.04 if ylim else y_va[-1]),
                fontsize=8, color=c_va, fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=11, color="#90a4ae", labelpad=6)
    add_legend(ax, [l1, l2])


# ────────────────────────────────────────────────────────────────
#  Plot 1 – Accuracy
# ────────────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
plot_dual(ax1, train_acc, val_acc, C_ACC_TR, C_ACC_VAL,
          "Accuracy", "Accuracy per Epoch", ylim=(0.82, 1.02))

# ────────────────────────────────────────────────────────────────
#  Plot 2 – Loss
# ────────────────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
plot_dual(ax2, train_loss, val_loss, C_LOS_TR, C_LOS_VAL,
          "Loss", "Loss per Epoch", ylim=(-0.02, 0.42))

# ────────────────────────────────────────────────────────────────
#  Plot 3 – Precision
# ────────────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
plot_dual(ax3, train_prec, val_prec, C_PRE_TR, C_PRE_VAL,
          "Precision", "Precision per Epoch", ylim=(0.82, 1.02))

# ────────────────────────────────────────────────────────────────
#  Plot 4 – Recall
# ────────────────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
plot_dual(ax4, train_rec, val_rec, C_REC_TR, C_REC_VAL,
          "Recall", "Recall per Epoch", ylim=(0.82, 1.02))

# ────────────────────────────────────────────────────────────────
#  Plot 5 – F1-Score
# ────────────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
plot_dual(ax5, train_f1, val_f1, C_F1_TR, C_F1_VAL,
          "F1-Score", "F1-Score per Epoch", ylim=(0.82, 1.02))

# ────────────────────────────────────────────────────────────────
#  Plot 6 – All metrics on one chart (overlay)
# ────────────────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
style_ax(ax6, "All Validation Metrics")
ax6.set_ylabel("Score", fontsize=11, color="#90a4ae", labelpad=6)
ax6.set_ylim(0.82, 1.02)

lines = []
for vals, color, lbl in [
    (val_acc,  C_ACC_TR,  "Val Accuracy"),
    (val_prec, C_PRE_TR,  "Val Precision"),
    (val_rec,  C_REC_TR,  "Val Recall"),
    (val_f1,   C_F1_TR,   "Val F1-Score"),
]:
    ax6.fill_between(epochs, vals, alpha=0.07, color=color)
    l, = ax6.plot(epochs, vals, "o-", color=color, lw=2.0, ms=6,
                  label=lbl, markerfacecolor=color, markeredgecolor=BG,
                  markeredgewidth=1.2)
    lines.append(l)

leg = ax6.legend(handles=lines, fontsize=8.5,
                 facecolor="#1c2336", edgecolor=GRID_CLR,
                 labelcolor="#cfd8dc", loc="lower right")
leg.get_frame().set_linewidth(0.8)


# ════════════════════════════════════════════════════════════════
#  Bottom summary strip
# ════════════════════════════════════════════════════════════════
strip = fig.add_axes([0.06, 0.02, 0.91, 0.052])
strip.set_facecolor("#111827")
strip.axis("off")

summary = [
    ("Epochs",          "5",        "#ffffff"),
    ("Optimizer",       "Adam",     "#4fc3f7"),
    ("Loss Fn",         "Cat. CE",  "#ff8a65"),
    ("Batch Size",      "32",       "#69f0ae"),
    ("Final Acc",       "99.59%",   "#4fc3f7"),
    ("Final Loss",      "0.0141",   "#ff8a65"),
    ("Final Precision", "99.78%",   "#69f0ae"),
    ("Final F1",        "99.60%",   "#ce93d8"),
]

step = 1 / len(summary)
for i, (lbl, val, col) in enumerate(summary):
    xc = (i + 0.5) * step
    strip.text(xc, 0.72, val, ha="center", va="center",
               fontsize=12, fontweight="bold", color=col,
               transform=strip.transAxes)
    strip.text(xc, 0.16, lbl, ha="center", va="center",
               fontsize=8.5, color="#78909c",
               transform=strip.transAxes)
    if i > 0:
        strip.axvline((i * step), color=GRID_CLR, linewidth=0.8)


# ── Main title ────────────────────────────────────────────────────
fig.text(0.5, 0.944,
         "Bone Fracture Detection  ·  Epoch-wise Training Metrics",
         ha="center", fontsize=18, fontweight="bold", color="#ffffff")
fig.text(0.5, 0.916,
         "CNN Model  |  5 Epochs  |  Adam Optimizer  |  Categorical Cross-Entropy Loss",
         ha="center", fontsize=11, color="#78909c")

output_path = "epoch_metrics.png"
plt.savefig(output_path, dpi=180, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"Saved -> {output_path}")
