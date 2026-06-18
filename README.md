# Explainable AI Hybrid Deep Learning for Diabetic Retinopathy

## Overview

This project presents an Explainable Artificial Intelligence (XAI) framework for automated Diabetic Retinopathy (DR) detection using a hybrid deep learning architecture. The model combines EfficientNet, Bidirectional GRU (Bi-GRU), and an Attention Mechanism to improve classification performance while providing visual explanations through Grad-CAM.

The system is trained and evaluated on the APTOS 2019 Blindness Detection dataset and supports both binary and multi-class classification of diabetic retinopathy severity levels.

---

## Objectives

* Detect Diabetic Retinopathy from retinal fundus images.
* Perform Binary Classification (DR vs Non-DR).
* Perform Multi-Class Classification (5 Severity Levels).
* Improve feature extraction using EfficientNet.
* Capture sequential dependencies using Bi-GRU.
* Enhance important feature selection through Attention Mechanism.
* Provide model interpretability using Grad-CAM visualizations.

---

## Dataset

**APTOS 2019 Blindness Detection Dataset**

The dataset contains high-resolution retinal fundus images labeled into five categories:

| Class | Description      |
| ----- | ---------------- |
| 0     | No DR            |
| 1     | Mild DR          |
| 2     | Moderate DR      |
| 3     | Severe DR        |
| 4     | Proliferative DR |

---

## Model Architecture

1. Image Preprocessing

   * Image resizing
   * Normalization
   * Data augmentation

2. Feature Extraction

   * EfficientNet Backbone

3. Sequence Learning

   * Bidirectional GRU (Bi-GRU)

4. Attention Layer

   * Focuses on important extracted features

5. Classification Layer

   * Binary Classification
   * Multi-Class Classification

6. Explainability

   * Grad-CAM Heatmaps

---

## Performance

### Binary Classification

* Accuracy: ~95%

### Multi-Class Classification

* Accuracy: ~89%

### Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

---

## Explainable AI

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize regions of retinal images that contribute most to model predictions. This improves transparency and trustworthiness in medical diagnosis.

---

## Technologies Used

* Python
* TensorFlow
* Keras
* OpenCV
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

---

## Project Structure

```text
Explainable_AI_DR/
│
├── dataset/
├── src/
├── models/
├── results/
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Results

The proposed hybrid architecture successfully combines EfficientNet, Bi-GRU, and Attention mechanisms to achieve high classification accuracy while maintaining explainability through Grad-CAM visualizations. The model demonstrates strong potential for assisting ophthalmologists in early diabetic retinopathy diagnosis.

---

## Author

Harini

Master of Computer Applications (MCA)

SASTRA Deemed University
