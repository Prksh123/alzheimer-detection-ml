# 🧠 Alzheimer’s Stage Classification with EfficientNetB3 + Grad-CAM

This project focuses on **classifying stages of Alzheimer’s Disease** using a deep learning model based on **EfficientNetB3**. It leverages a **large, augmented dataset for training** and a **real-world clinical dataset for testing** to ensure robustness and generalization.

---

## 📁 Dataset

- **Training Data**: Artificially augmented images to increase diversity and class balance.
- **Validation/Test Data**: Real clinical MRI scans to evaluate model performance in realistic scenarios.
- **Classes**:
  - `MildDemented`
  - `ModerateDemented`
  - `NonDemented`
  - `VeryMildDemented`

> ✅ Class imbalance handled using **class weights** during training.

---

## 🧠 Model Architecture

- **Base Model**: `EfficientNetB3` (pretrained on ImageNet)
- **Modifications**:
  - Global Average Pooling
  - Dense layer (512 units + ReLU)
  - Output: Softmax for 4-class classification
- **Training Strategy**:
  - Phase 1: Train top layers with frozen base
  - Phase 2: Fine-tune last 30 layers of base model
  - Optimizer: Adam with learning rate scheduling
  - Loss: Categorical Crossentropy
  - Metrics: Accuracy

---

## 🧪 Evaluation Results

- **Test Accuracy**: `98.53%`
- **Loss**: `0.0418`
- **Precision / Recall / F1-Score**: ~99% for all classes
- **Confusion Matrix** and **Classification Report** included

---

## 🔍 Grad-CAM Visualizations

Grad-CAM was used to interpret model predictions by highlighting **important regions in MRI scans** that influenced decisions.

- Helps in understanding **model attention**
- Useful for **clinical interpretability**

> ✅ Helps ensure that the model is not focusing on irrelevant features.

---

## 🚀 Usage

### 🛠️ Dependencies
```bash
pip install tensorflow scikit-learn matplotlib opencv-python
