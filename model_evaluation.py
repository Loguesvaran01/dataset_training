"""
=============================================================
  Bone Fracture Detection — Model Evaluation Script
=============================================================
  Evaluates the trained CNN model (fracture_model.h5) on the
  full dataset using:
    - Accuracy Score
    - Confusion Matrix (with heatmap plot)
    - Classification Report (Precision, Recall, F1-Score)
=============================================================
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — saves without opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

# ── Configuration ─────────────────────────────────────────────────────────────
DATASET_PATH  = "dataset"          # relative to project root
MODEL_PATH    = "fracture_model.h5"
IMG_SIZE      = (128, 128)         # must match training size
CATEGORIES    = ["fracture", "normal"]
TEST_SIZE     = 0.2                # same split used during training
RANDOM_STATE  = 42                 # same seed used during training
OUTPUT_DIR    = "evaluation_output"
# ──────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Step 1: Load Dataset ──────────────────────────────────────────────────────
def load_dataset():
    """Load all images from the dataset folder and return arrays."""
    print("\n📂 Loading dataset...")
    data, labels = [], []

    for category in CATEGORIES:
        class_label = CATEGORIES.index(category)
        folder_path = os.path.join(DATASET_PATH, category)

        if not os.path.exists(folder_path):
            raise FileNotFoundError(
                f"Folder not found: '{folder_path}'. "
                "Check that DATASET_PATH is correct."
            )

        images = [f for f in os.listdir(folder_path)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

        print(f"   [{category:8s}] → {len(images)} images (label={class_label})")

        for img_file in images:
            img_path = os.path.join(folder_path, img_file)
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                print(f"   ⚠  Skipping unreadable file: {img_path}")
                continue
            image = cv2.resize(image, IMG_SIZE)
            data.append(image)
            labels.append(class_label)

    data   = np.array(data, dtype="float32") / 255.0
    data   = data.reshape(data.shape[0], IMG_SIZE[0], IMG_SIZE[1], 1)
    labels = np.array(labels)

    print(f"\n   ✅ Total images loaded : {len(data)}")
    print(f"   ✅ Data shape          : {data.shape}")
    return data, labels


# ── Step 2: Recreate the Test Split ──────────────────────────────────────────
def get_test_split(data, labels):
    """
    Recreate the same 80/20 train-test split used during training
    (identical random_state=42 ensures reproducibility).
    """
    _, X_test, _, y_test = train_test_split(
        data, labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )
    print(f"\n🔀 Test split → {len(X_test)} samples "
          f"({int(TEST_SIZE * 100)}% of dataset)")
    fracture_count = np.sum(y_test == 0)
    normal_count   = np.sum(y_test == 1)
    print(f"   Fracture samples : {fracture_count}")
    print(f"   Normal   samples : {normal_count}")
    return X_test, y_test


# ── Step 3: Load Model & Predict ─────────────────────────────────────────────
def load_and_predict(X_test):
    """Load the trained model and run predictions on test data."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file '{MODEL_PATH}' not found. "
            "Make sure fracture_model.h5 is in the project directory."
        )

    print(f"\n🧠 Loading model from '{MODEL_PATH}'...")
    model = load_model(MODEL_PATH)
    model.summary()

    print("\n🔍 Running predictions on test data...")
    predictions_prob  = model.predict(X_test, verbose=1)   # shape (N, 2)
    predictions_class = np.argmax(predictions_prob, axis=1) # shape (N,)
    return model, predictions_prob, predictions_class


# ── Step 4: Accuracy Score ────────────────────────────────────────────────────
def compute_accuracy(y_true, y_pred):
    """Compute and print the overall accuracy."""
    acc = accuracy_score(y_true, y_pred)
    print("\n" + "=" * 55)
    print(f"  📊 ACCURACY SCORE : {acc * 100:.4f}%")
    print("=" * 55)
    return acc


# ── Step 5: Confusion Matrix ──────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred):
    """Generate and save a styled confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)

    print("\n📉 Confusion Matrix (raw):")
    print(f"   {' ':12s}  Pred:Fracture  Pred:Normal")
    print(f"   True:Fracture    {cm[0,0]:10d}    {cm[0,1]:10d}")
    print(f"   True:Normal      {cm[1,0]:10d}    {cm[1,1]:10d}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CATEGORIES,
        yticklabels=CATEGORIES,
        linewidths=1.5,
        linecolor="#2e2e4e",
        annot_kws={"size": 18, "weight": "bold", "color": "white"},
        ax=ax,
    )

    ax.set_title("Confusion Matrix — Bone Fracture Detection",
                 fontsize=16, color="white", pad=18, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=13, color="#a0a8c0", labelpad=10)
    ax.set_ylabel("True Label",      fontsize=13, color="#a0a8c0", labelpad=10)
    ax.tick_params(colors="white", labelsize=12)

    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color="white", labelcolor="white")

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "confusion_matrix_eval.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   ✅ Saved → {save_path}")

    return cm


# ── Step 6: Classification Report ────────────────────────────────────────────
def show_classification_report(y_true, y_pred):
    """Print the full classification report and save it as a bar chart."""
    report_str = classification_report(
        y_true, y_pred,
        target_names=CATEGORIES,
        digits=4
    )
    print("\n📋 Classification Report:")
    print("─" * 55)
    print(report_str)
    print("─" * 55)

    # Save text report
    text_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    with open(text_path, "w") as f:
        f.write("Bone Fracture Detection — Classification Report\n")
        f.write("=" * 55 + "\n")
        f.write(report_str)
    print(f"   ✅ Report saved → {text_path}")

    # ── Bar chart of per-class metrics ────────────────────────────────────────
    report_dict = classification_report(
        y_true, y_pred,
        target_names=CATEGORIES,
        output_dict=True
    )

    metrics   = ["precision", "recall", "f1-score"]
    colors    = ["#6c8ebf", "#82b366", "#d6b656"]
    x         = np.arange(len(CATEGORIES))
    bar_width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#1e1e2e")
    ax.set_facecolor("#1e1e2e")

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        values = [report_dict[cat][metric] for cat in CATEGORIES]
        bars   = ax.bar(x + i * bar_width, values,
                        bar_width, label=metric.capitalize(),
                        color=color, alpha=0.88, edgecolor="#1e1e2e")
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.4f}",
                ha="center", va="bottom",
                color="white", fontsize=9, fontweight="bold"
            )

    ax.set_ylim(0, 1.12)
    ax.set_xticks(x + bar_width)
    ax.set_xticklabels([c.capitalize() for c in CATEGORIES],
                       fontsize=13, color="white")
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.set_yticklabels([f"{v:.1f}" for v in np.arange(0, 1.1, 0.1)],
                       color="white", fontsize=10)
    ax.set_title("Per-Class Metrics — Precision / Recall / F1-Score",
                 fontsize=15, color="white", pad=15, fontweight="bold")
    ax.set_xlabel("Class",  fontsize=12, color="#a0a8c0")
    ax.set_ylabel("Score",  fontsize=12, color="#a0a8c0")
    ax.legend(fontsize=11, facecolor="#2e2e4e", labelcolor="white",
              edgecolor="#555")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="white")
    ax.spines[:].set_color("#3a3a5a")
    ax.tick_params(axis="x", bottom=False)

    plt.tight_layout()
    bar_path = os.path.join(OUTPUT_DIR, "per_class_metrics.png")
    plt.savefig(bar_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   ✅ Bar chart saved → {bar_path}")

    return report_dict


# ── Step 7: Summary Card ──────────────────────────────────────────────────────
def print_summary(acc, cm, report_dict):
    """Print a final human-readable evaluation summary."""
    TP = cm[0, 0]   # Fracture correctly identified
    FN = cm[0, 1]   # Fracture missed (classified as Normal)
    FP = cm[1, 0]   # Normal mistaken as Fracture
    TN = cm[1, 1]   # Normal correctly identified

    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0   # Recall for fracture
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0   # Recall for normal

    print("\n" + "═" * 55)
    print("  🏁  FINAL EVALUATION SUMMARY")
    print("═" * 55)
    print(f"  Overall Accuracy        : {acc * 100:.4f}%")
    print(f"  Sensitivity (Fracture)  : {sensitivity * 100:.4f}%")
    print(f"  Specificity (Normal)    : {specificity * 100:.4f}%")
    print(f"  Macro Avg F1-Score      : {report_dict['macro avg']['f1-score'] * 100:.4f}%")
    print(f"  Weighted Avg F1-Score   : {report_dict['weighted avg']['f1-score'] * 100:.4f}%")
    print("─" * 55)
    print(f"  True Positives  (TP)    : {TP}   (Fracture → Fracture ✅)")
    print(f"  True Negatives  (TN)    : {TN}   (Normal   → Normal   ✅)")
    print(f"  False Positives (FP)    : {FP}   (Normal   → Fracture ❌)")
    print(f"  False Negatives (FN)    : {FN}   (Fracture → Normal   ❌)")
    print("═" * 55)

    # Model health advice
    if acc >= 0.98:
        grade = "⭐⭐⭐  EXCELLENT"
    elif acc >= 0.95:
        grade = "⭐⭐    GOOD"
    elif acc >= 0.90:
        grade = "⭐      ACCEPTABLE"
    else:
        grade = "⚠️     NEEDS IMPROVEMENT"
    print(f"\n  Model Grade : {grade}")
    print("═" * 55 + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════╗")
    print("║   Bone Fracture Detection — Model Evaluation         ║")
    print("╚══════════════════════════════════════════════════════╝")

    # 1. Load data
    data, labels = load_dataset()

    # 2. Recreate the same test split
    X_test, y_test = get_test_split(data, labels)

    # 3. Load model and predict
    model, pred_probs, pred_classes = load_and_predict(X_test)

    # 4. Accuracy
    acc = compute_accuracy(y_test, pred_classes)

    # 5. Confusion matrix
    cm = plot_confusion_matrix(y_test, pred_classes)

    # 6. Classification report
    report_dict = show_classification_report(y_test, pred_classes)

    # 7. Final summary
    print_summary(acc, cm, report_dict)

    print(f"📁 All outputs saved to: ./{OUTPUT_DIR}/")
