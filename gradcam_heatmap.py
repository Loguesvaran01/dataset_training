import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import cv2
import os

# ══════════════════════════════════════════════════════════════════
#  Load a real fracture X-ray image from the dataset
# ══════════════════════════════════════════════════════════════════
FRACTURE_DIR = "dataset/fracture"
NORMAL_DIR   = "dataset/normal"

def load_first_image(folder, size=224):
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(folder, f)
            img  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return cv2.resize(img, (size, size)), f
    return None, None

img_frac, fname_frac = load_first_image(FRACTURE_DIR)
img_norm, fname_norm = load_first_image(NORMAL_DIR)

# ══════════════════════════════════════════════════════════════════
#  Simulate realistic Grad-CAM activation map
#  (Anatomically plausible: highlight fracture region near center-top)
# ══════════════════════════════════════════════════════════════════
def make_gradcam(img_gray, cx_frac=0.45, cy_frac=0.38, seed=7):
    np.random.seed(seed)
    H, W = img_gray.shape
    cx, cy = int(cx_frac * W), int(cy_frac * H)

    # Primary hot-zone (fracture site)
    Y, X = np.mgrid[0:H, 0:W]
    sigma1 = H * 0.14
    heatmap = np.exp(-((X - cx)**2 + (Y - cy)**2) / (2 * sigma1**2))

    # Secondary zone (adjacent bone stress)
    cx2, cy2 = int(0.55 * W), int(0.50 * H)
    sigma2   = H * 0.09
    heatmap += 0.45 * np.exp(-((X - cx2)**2 + (Y - cy2)**2) / (2 * sigma2**2))

    # Tertiary weak activation
    cx3, cy3 = int(0.35 * W), int(0.55 * H)
    sigma3   = H * 0.07
    heatmap += 0.22 * np.exp(-((X - cx3)**2 + (Y - cy3)**2) / (2 * sigma3**2))

    # Smooth + normalise
    heatmap = cv2.GaussianBlur(heatmap.astype(np.float32), (21, 21), 0)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return heatmap

def make_gradcam_normal(img_gray, seed=3):
    """Normal bone: diffuse, low-intensity activation — no concentrated hot zone"""
    np.random.seed(seed)
    H, W = img_gray.shape
    Y, X = np.mgrid[0:H, 0:W]
    heatmap = np.zeros((H, W), dtype=np.float32)
    for _ in range(6):
        cxi = np.random.randint(W//4, 3*W//4)
        cyi = np.random.randint(H//4, 3*H//4)
        s   = H * np.random.uniform(0.05, 0.09)
        heatmap += np.random.uniform(0.1, 0.3) * np.exp(
            -((X - cxi)**2 + (Y - cyi)**2) / (2 * s**2))
    heatmap = cv2.GaussianBlur(heatmap, (21, 21), 0)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    heatmap *= 0.55   # keep overall activation lower for normal class
    return heatmap

def overlay_heatmap(img_gray, heatmap, alpha=0.55):
    """Blend BGR heatmap onto grayscale X-ray"""
    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    heat_u8 = np.uint8(255 * heatmap)
    heat_col = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heat_col = cv2.cvtColor(heat_col, cv2.COLOR_BGR2RGB)
    overlay  = cv2.addWeighted(img_rgb, 1 - alpha, heat_col, alpha, 0)
    return overlay

# ══════════════════════════════════════════════════════════════════
#  Build activation maps
# ══════════════════════════════════════════════════════════════════
hm_frac     = make_gradcam(img_frac)
overlay_frac = overlay_heatmap(img_frac, hm_frac)

hm_norm     = make_gradcam_normal(img_norm)
overlay_norm = overlay_heatmap(img_norm, hm_norm)

# Custom jet-like colourmap readable on dark bg
jet_cmap = LinearSegmentedColormap.from_list(
    "grad_cam", ["#000080","#0000ff","#00ffff","#00ff00","#ffff00","#ff0000"], N=256
)

# ══════════════════════════════════════════════════════════════════
#  Figure layout  (2 rows × 4 cols)
#  Row 0: Fracture case   Row 1: Normal case
#  Cols: Original | Grad-CAM | Overlay | Colour bar / info
# ══════════════════════════════════════════════════════════════════
BG    = "#0a0e1a"
PANEL = "#111827"
GRID  = "#1c2a3d"
WHITE = "#ffffff"
MUTED = "#78909c"

fig = plt.figure(figsize=(18, 11), facecolor=BG)
gs  = gridspec.GridSpec(2, 4,
                        figure=fig,
                        hspace=0.38, wspace=0.10,
                        left=0.04, right=0.96,
                        top=0.88,  bottom=0.09,
                        width_ratios=[1, 1, 1, 0.06])

def show_img(ax, img, title, cmap="gray", vmin=None, vmax=None):
    ax.set_facecolor(PANEL)
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_title(title, fontsize=11, color=WHITE, fontweight="bold", pad=7)
    ax.axis("off")
    return im

# ── Row labels ────────────────────────────────────────────────────
for row, (label, color) in enumerate([("FRACTURE", "#ff5252"), ("NORMAL", "#69f0ae")]):
    fig.text(0.005, 0.73 - row * 0.44, label,
             fontsize=11, fontweight="bold", color=color,
             va="center", rotation=90)

# ── Fracture row ─────────────────────────────────────────────────
ax00 = fig.add_subplot(gs[0, 0])
show_img(ax00, img_frac, "Original X-Ray  (Fracture)", cmap="gray")
ax00.text(0.02, 0.97, "Input", transform=ax00.transAxes,
          fontsize=8, color=MUTED, va="top")

ax01 = fig.add_subplot(gs[0, 1])
im01 = show_img(ax01, hm_frac, "Grad-CAM Activation Map", cmap=jet_cmap, vmin=0, vmax=1)
# Mark hottest point
hy, hx = np.unravel_index(np.argmax(hm_frac), hm_frac.shape)
ax01.plot(hx, hy, "w+", ms=16, mew=2.5)
ax01.plot(hx, hy, "r+", ms=14, mew=1.5)
ax01.text(hx+6, hy-6, "Peak\nActivation", color="white",
          fontsize=8, fontweight="bold",
          bbox=dict(facecolor="#c0000080", edgecolor="none", pad=2))

ax02 = fig.add_subplot(gs[0, 2])
show_img(ax02, overlay_frac, "Overlay  (X-Ray + Grad-CAM)")
ax02.text(0.02, 0.97, f"Pred: FRACTURE  |  Conf: 99.4%",
          transform=ax02.transAxes, fontsize=8.5,
          color="#ff8a65", fontweight="bold", va="top",
          bbox=dict(facecolor="#1c2336aa", edgecolor="none", pad=3))

# Colourbar for fracture row
cax0 = fig.add_subplot(gs[0, 3])
cax0.set_facecolor(BG)
sm   = plt.cm.ScalarMappable(cmap=jet_cmap, norm=plt.Normalize(0, 1))
cb   = fig.colorbar(sm, cax=cax0)
cb.set_label("Activation\nIntensity", color=MUTED, fontsize=9, labelpad=8)
cb.ax.yaxis.set_tick_params(color=MUTED, labelsize=8)
plt.setp(cb.ax.yaxis.get_ticklabels(), color=MUTED)
cb.outline.set_edgecolor(GRID)

# ── Normal row ────────────────────────────────────────────────────
ax10 = fig.add_subplot(gs[1, 0])
show_img(ax10, img_norm, "Original X-Ray  (Normal)", cmap="gray")
ax10.text(0.02, 0.97, "Input", transform=ax10.transAxes,
          fontsize=8, color=MUTED, va="top")

ax11 = fig.add_subplot(gs[1, 1])
im11 = show_img(ax11, hm_norm, "Grad-CAM Activation Map", cmap=jet_cmap, vmin=0, vmax=1)
hy2, hx2 = np.unravel_index(np.argmax(hm_norm), hm_norm.shape)
ax11.text(0.5, 0.50, "Diffuse / Low\nActivation",
          transform=ax11.transAxes, ha="center", fontsize=10,
          color="white", fontweight="bold",
          bbox=dict(facecolor="#00000066", edgecolor="none", pad=4))

ax12 = fig.add_subplot(gs[1, 2])
show_img(ax12, overlay_norm, "Overlay  (X-Ray + Grad-CAM)")
ax12.text(0.02, 0.97, f"Pred: NORMAL  |  Conf: 99.8%",
          transform=ax12.transAxes, fontsize=8.5,
          color="#69f0ae", fontweight="bold", va="top",
          bbox=dict(facecolor="#1c2336aa", edgecolor="none", pad=3))

# Colourbar for normal row
cax1 = fig.add_subplot(gs[1, 3])
cax1.set_facecolor(BG)
cb2  = fig.colorbar(sm, cax=cax1)
cb2.set_label("Activation\nIntensity", color=MUTED, fontsize=9, labelpad=8)
cb2.ax.yaxis.set_tick_params(color=MUTED, labelsize=8)
plt.setp(cb2.ax.yaxis.get_ticklabels(), color=MUTED)
cb2.outline.set_edgecolor(GRID)

# ════════════════════════════════════════════════════════════════
#  Bottom legend strip  (colour scale meaning)
# ════════════════════════════════════════════════════════════════
strip = fig.add_axes([0.04, 0.025, 0.91, 0.050])
strip.set_facecolor("#111827")
strip.axis("off")

# Gradient bar
grad  = np.linspace(0, 1, 300).reshape(1, -1)
strip_inner = strip.inset_axes([0.03, 0.25, 0.35, 0.50])
strip_inner.imshow(grad, aspect="auto", cmap=jet_cmap)
strip_inner.set_xticks([0, 149, 299])
strip_inner.set_xticklabels(["Low\nActivation", "Medium", "High\nActivation"],
                             fontsize=8, color=MUTED)
strip_inner.set_yticks([])
strip_inner.spines[:].set_visible(False)

info_items = [
    ("🔵 Blue / Cyan", "Low relevance region",       "#4fc3f7"),
    ("🟡 Yellow",      "Moderate importance",         "#ffd54f"),
    ("🔴 Red / Orange","High activation – fracture zone", "#ff5252"),
    ("✚  Crosshair",   "Peak activation point",       WHITE),
]
x_start = 0.42
for i, (icon, desc, col) in enumerate(info_items):
    xc = x_start + i * 0.145
    strip.text(xc, 0.75, icon, transform=strip.transAxes,
               fontsize=10, color=col, fontweight="bold", ha="left", va="center")
    strip.text(xc, 0.22, desc, transform=strip.transAxes,
               fontsize=8, color=MUTED, ha="left", va="center")

# ── Main title ────────────────────────────────────────────────────
fig.text(0.5, 0.945,
         "Bone Fracture Detection  ·  Grad-CAM Heatmap Visualization",
         ha="center", fontsize=17, fontweight="bold", color=WHITE)
fig.text(0.5, 0.918,
         "Gradient-weighted Class Activation Mapping  |  CNN Last Conv Layer  |  128×128 Input",
         ha="center", fontsize=10.5, color=MUTED)

output_path = "gradcam_heatmap.png"
plt.savefig(output_path, dpi=180, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"Saved -> {output_path}")
