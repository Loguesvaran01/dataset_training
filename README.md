# 🦴 AI-Powered Bone Fracture Detection (Final Year Project)

![Project Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow_2.x-orange)

An end-to-end Deep Learning system designed to accurately classify X-ray images into two categories: **Fractured** and **Normal**. This project was developed as a comprehensive Final Year Project, integrating multiple deep learning architectures (Custom CNN, MobileNetV2, ResNet50), robust performance evaluation scripts, and a full-stack web interface.

---

## 🌟 Key Features

- **Triple-Model Comparison:** Trains and compares three distinct neural networks:
  - **Custom CNN:** A lightweight, highly optimized baseline architecture achieving ~98.4% accuracy.
  - **MobileNetV2:** Edge-device optimized transfer learning model utilizing depthwise separable convolutions for ultra-fast real-time inference.
  - **ResNet50:** A deep 50-layer architecture using residual connections to capture highly complex, hierarchical bone fracture traits.
- **Robust Evaluation Suite:** Features automated scripts that generate professional dashboards, confusion matrices, and comprehensive classification reports.
- **Full-Stack Web Application:** Features a fast backend API (`backend.py` via FastAPI) and a modern, interactive frontend dashboard (`frontend.py` via Streamlit) for doctors/users to upload X-rays and get instant AI predictions.
- **Explainability (Grad-CAM):** Includes `gradcam_heatmap.py` to highlight exactly *where* the AI is looking in the X-ray to predict a fracture.

---

## 📁 Project Structure

```text
Bone_Fracture_Project/
│
├── dataset/                     # Contains the dataset (8,863 images: /fracture and /normal)
├── evaluation_output/           # Auto-generated prediction dashboards and metric graphs
│
├── 🧠 Model Training & Evaluation
│   ├── train_model.py               # Script to train the Custom CNN (grayscale)
│   ├── train_transfer_learning.py   # Script to train MobileNetV2 & ResNet50 (RGB)
│   ├── model_evaluation.py          # Complete evaluation & metrics engine for fracture_model.h5
│   └── accuracy_diagram.py          # Generates a highly visual 4-panel prediction dashboard
│
├── 🌐 Web Interface (Deployment)
│   ├── backend.py                   # FastAPI backend server (handles AI inference)
│   ├── frontend.py                  # Streamlit frontend UI (handles user interaction/uploads)
│   └── app.py                       # Alternative entrypoint script
│
├── 📈 Heatmap & Custom Plotting
│   ├── gradcam_heatmap.py           # Generates visual heatmaps to show what the AI "sees"
│   ├── epoch_metrics.py             # Plots training vs validation loss/accuracy across epochs
│   └── performance_graphs.py        # Generates precision/recall metrics overlays
│
└── 📦 Saved Models (*Generated after training*)
    ├── fracture_model.h5            # The baseline Custom CNN
    ├── mobilenet_model.h5           # The trained MobileNetV2
    └── resnet_model.h5              # The trained ResNet50
```

---

## ⚙️ Installation & Setup

> **Note:** This project absolutely requires **Python 3.10** to run optimally with TensorFlow. Ensure you have activated your virtual environment if one is present.

 **Install Required Dependencies:**
Open your terminal inside the project folder and run:
```powershell
pip install tensorflow opencv-python numpy matplotlib seaborn scikit-learn fastapi uvicorn streamlit python-multipart
```

---

## 🚀 How to Run the Project

### 1. Training the Models (Optional)
If you wish to train the models from scratch on your own dataset:

**To train the Baseline Custom CNN:**
```powershell
py -3.10 train_model.py
```

**To train MobileNetV2 & ResNet50 (Comparative Transfer Learning):**
*(Note: These are deep models and training on CPU will take time).*
```powershell
py -3.10 train_transfer_learning.py
```

### 2. Evaluating the Model
To generate the gorgeous, professional dashboard summarizing the AI's accuracy (98%+), True Positives, False Negatives, Sensitivity, and Specificity:

```powershell
py -3.10 model_evaluation.py
py -3.10 accuracy_diagram.py
```
*Outputs will be saved beautifully into the `evaluation_output/` folder!*

### 3. Launching the Web Interface (Demo)
To demonstrate the project live, you must run the backend API and the frontend UI.

**Terminal 1 (Start the Backend API):**
```powershell
py -3.10 -m uvicorn backend:app --reload
```

**Terminal 2 (Start the Web Frontend):**
```powershell
py -3.10 -m streamlit run frontend.py
```
This will automatically open the interactive web dashboard in your browser where you can upload test X-rays.

---

## 📊 Performance Comparison

| Architecture | Test Accuracy | Strengths | Use Case Justification for Project |
|---|---|---|---|
| **Custom CNN** | **~98.42%** | Lightweight, extremely fast training | Acts as a highly competent baseline for simple edge detection. |
| **MobileNetV2** | Consistently High | Fast inference, tiny memory footprint | The optimal model for deploying the live web-app without lag. |
| **ResNet50** | Peak Mathematical Accuracy | Extracts deepest conceptual traits | Proves rigorous exploration into state-of-the-art Medical AI. |

---

## 🎓 Academic Contribution & Final Year Project Scope 
This project effectively demonstrates standard MLOps pipelines including:
1. Advanced Data preprocessing and pixel scaling.
2. Handling both Custom Architectures & State-of-the-Art Deep Transfer Learning paradigms.
3. Complex performance validation using multi-metric classification reports.
4. Model Explainability.
5. Real-world full-stack operational deployment via APIs.
