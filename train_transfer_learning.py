"""
=============================================================
  Bone Fracture Detection — Transfer Learning Models
=============================================================
  This script trains two advanced models for comparison:
    1. MobileNetV2
    2. ResNet50
    
  Steps implemented:
    - Loads and preprocesses RGB images (128x128)
    - 80:20 Train/Test Split
    - Transfer Learning (Frozen base layers + Custom head)
    - Training, Evaluation, and Plotting
=============================================================
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.utils import to_categorical

# ── 1. Configuration ──────────────────────────────────────────────────────────
DATASET_PATH = "dataset"
CATEGORIES = ["fracture", "normal"]
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10
RANDOM_STATE = 42

os.makedirs("evaluation_output", exist_ok=True)

# ── 2. Data Loading & Preprocessing ───────────────────────────────────────────
def load_and_preprocess_data():
    print("\n📂 Loading and preprocessing dataset (RGB)...")
    data, labels = [], []
    
    for category in CATEGORIES:
        folder_path = os.path.join(DATASET_PATH, category)
        class_label = CATEGORIES.index(category)
        
        images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"   [{category:8s}] -> {len(images)} images")
        
        for img_file in images:
            img_path = os.path.join(folder_path, img_file)
            
            # Transfer learning models expect 3-channel (RGB) images
            image = cv2.imread(img_path)
            if image is None:
                continue
                
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, IMG_SIZE)
            
            data.append(image)
            labels.append(class_label)
            
    # Normalize pixels to [0, 1]
    data = np.array(data, dtype="float32") / 255.0
    labels = np.array(labels)
    
    print(f"\n✅ Total images loaded: {len(data)}")
    print(f"✅ Data shape: {data.shape}")
    
    # One-hot encode the labels for categorical_crossentropy
    labels = to_categorical(labels, num_classes=2)
    return data, labels

# ── 3. Build Transfer Learning Model ──────────────────────────────────────────
def build_model(base_model_constructor, model_name):
    print(f"\n⚙️ Building {model_name}...")
    
    # Load pre-trained model without top classification layers
    base_model = base_model_constructor(
        weights='imagenet', 
        include_top=False, 
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
    )
    
    # Freeze the base layers so we don't destroy pre-trained features
    base_model.trainable = False 
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)       # Flattens while preventing overfitting
    x = Dense(128, activation='relu')(x)  # Fully connected layer
    x = Dropout(0.3)(x)                   # Regularization
    predictions = Dense(2, activation='softmax')(x) # Output layer (2 classes)
    
    # Combine into a new model
    model = Model(inputs=base_model.input, outputs=predictions, name=model_name)
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# ── 4. Train, Evaluate, and Plot ──────────────────────────────────────────────
def plot_training_history(history, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor('#1e1e2e')
    
    # Accuracy Plot
    axes[0].set_facecolor('#1e1e2e')
    axes[0].plot(history.history['accuracy'], label='Train Acc', color='#22d3a5', lw=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Acc', color='#f9c846', lw=2)
    axes[0].set_title(f"{model_name} Accuracy", color='white')
    axes[0].set_xlabel("Epochs", color='#a0a8c0')
    axes[0].set_ylabel("Accuracy", color='#a0a8c0')
    axes[0].legend(facecolor='#1e1e2e', labelcolor='white')
    axes[0].tick_params(colors='white')
    
    # Loss Plot
    axes[1].set_facecolor('#1e1e2e')
    axes[1].plot(history.history['loss'], label='Train Loss', color='#f76c6c', lw=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', color='#7c6af7', lw=2)
    axes[1].set_title(f"{model_name} Loss", color='white')
    axes[1].set_xlabel("Epochs", color='#a0a8c0')
    axes[1].set_ylabel("Loss", color='#a0a8c0')
    axes[1].legend(facecolor='#1e1e2e', labelcolor='white')
    axes[1].tick_params(colors='white')
    
    plt.tight_layout()
    plt.savefig(f"evaluation_output/{model_name}_training_history.png", facecolor=fig.get_facecolor())
    plt.close()

def evaluate_and_plot_cm(model, X_test, y_test_true, model_name):
    # Predict
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    
    # Metrics
    acc = accuracy_score(y_test_true, y_pred_classes)
    cm = confusion_matrix(y_test_true, y_pred_classes)
    
    print(f"\n🏆 {model_name} Results:")
    print(f"   Accuracy: {acc*100:.2f}%")
    print("\n   Classification Report:")
    print(classification_report(y_test_true, y_pred_classes, target_names=CATEGORIES))
    
    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    ax = plt.gca()
    plt.gcf().patch.set_facecolor('#1e1e2e')
    ax.set_facecolor('#1e1e2e')
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CATEGORIES, yticklabels=CATEGORIES,
                annot_kws={"size": 14, "weight": "bold"}, ax=ax)
    
    plt.title(f"{model_name} Confusion Matrix", color='white', pad=15)
    plt.xlabel("Predicted", color='#a0a8c0')
    plt.ylabel("Actual", color='#a0a8c0')
    plt.xticks(color='white')
    plt.yticks(color='white')
    
    plt.savefig(f"evaluation_output/{model_name}_confusion_matrix.png", facecolor=plt.gcf().get_facecolor())
    plt.close()
    
    return acc

# ── Main Execution ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load Data
    data, labels_onehot = load_and_preprocess_data()
    
    # Single column integer labels for evaluation (0: fracture, 1: normal)
    labels_int = np.argmax(labels_onehot, axis=1)
    
    # 2. Train/Test Split (80:20)
    X_train, X_test, y_train, y_test = train_test_split(
        data, labels_onehot, test_size=0.2, random_state=RANDOM_STATE
    )
    # Also split the integer labels for easy evaluation later
    _, _, _, y_test_int = train_test_split(
        data, labels_int, test_size=0.2, random_state=RANDOM_STATE
    )
    
    results = {}

    # 3. Train MobileNetV2
    mobilenet = build_model(MobileNetV2, "MobileNetV2")
    print("\n🚀 Training MobileNetV2...")
    history_mb = mobilenet.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(X_test, y_test))
    plot_training_history(history_mb, "MobileNetV2")
    mobilenet.save("mobilenet_model.h5")
    results["MobileNetV2"] = evaluate_and_plot_cm(mobilenet, X_test, y_test_int, "MobileNetV2")

    # 4. Train ResNet50
    resnet = build_model(ResNet50, "ResNet50")
    print("\n🚀 Training ResNet50...")
    history_rs = resnet.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(X_test, y_test))
    plot_training_history(history_rs, "ResNet50")
    resnet.save("resnet_model.h5")
    results["ResNet50"] = evaluate_and_plot_cm(resnet, X_test, y_test_int, "ResNet50")

    # 5. Final Comparison
    print("\n" + "="*50)
    print(" 🏁 FINAL MODEL COMPARISON")
    print("="*50)
    print(f"  MobileNetV2 Test Accuracy : {results['MobileNetV2']*100:.2f}%")
    print(f"  ResNet50    Test Accuracy : {results['ResNet50']*100:.2f}%")
    print("="*50)
    print("✅ Training complete. Models and graphs saved.")
