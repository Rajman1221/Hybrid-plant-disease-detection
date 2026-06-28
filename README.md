# 🌿 Plant Disease Detection using Hybrid Deep Learning

A Hybrid Deep Learning framework for plant disease detection that combines the strengths of Convolutional Neural Networks and Vision Transformers for accurate disease classification and explainable predictions.

## 📌 Overview

Plant diseases significantly impact agricultural productivity and farmer income. Early disease detection is essential for preventing crop loss and improving yield.

This project introduces a hybrid architecture combining:

- **EfficientNetB0** for extracting fine-grained local features such as lesions, discoloration, and texture changes.
- **Vision Transformer (ViT-B/16)** for learning global spatial relationships across the entire leaf image.

The outputs of both models are fused and passed through a classification head to predict plant diseases across **38 categories**.

---

## 🚀 Features

- Hybrid EfficientNetB0 + Vision Transformer architecture
- Classification across 38 disease categories
- Transfer Learning using ImageNet pretrained weights
- Grad-CAM based explainability
- Gradio web interface for inference
- Data augmentation pipeline
- High classification performance

---

## 📊 Dataset

Dataset: PlantVillage Dataset

- Total Images: **175,734**
- Number of Classes: **38**
- Dataset Source:
  https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset

Supported crops include:

- Tomato
- Potato
- Apple
- Corn
- Grape
- Peach
- Pepper
- Cherry
- Squash

---

## 🏗 Model Architecture

The model processes each image through two parallel branches:

1. EfficientNetB0 extracts local texture and lesion information.
2. ViT-B/16 captures global context and spatial dependencies.
3. Feature vectors are concatenated.
4. Fully connected layers perform classification.

---

## 🧠 Architecture Diagram

```
                Input Leaf Image
                        |
            -------------------------
            |                       |
            |                       |
      EfficientNetB0          Vision Transformer
      (Local Features)          (Global Features)
            |                       |
            |                       |
       Feature Vector          Feature Vector
            \                       /
             \                     /
              \                   /
               ---- Concatenate ----
                        |
                 Batch Normalization
                        |
                      Dropout
                        |
                Fully Connected Layer
                        |
                  Softmax Classifier
                        |
                Disease Prediction
```

---

## 📈 Performance

| Metric | Score |
|--------|-------|
| Accuracy | 98.49% |
| Precision | 98.51% |
| Recall | 98.49% |
| F1 Score | 98.49% |

---

## 🔍 Explainability with Grad-CAM

To improve trust and interpretability, Grad-CAM visualizations are generated to highlight regions of the leaf image that contributed most to the prediction.

---

## 🛠 Tech Stack

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-Learn
- Gradio
- OpenCV

---

## 📂 Project Structure

```text
hybrid-plant-disease-detection/
│
├── README.md
├── requirements.txt
├── LICENSE
│
├── report/
│   └── ReportFRP.pdf
│
├── code/
│   └── hybrid_plant_disease.py
│
├── images/
│   ├── architecture.png
│   ├── confusion_matrix.png
│   ├── gradcam_output.png
│   └── gradio_interface.png
│
└── .gitignore
```

---

## ⚙️ Installation

```bash
git clone https://github.com/yourusername/hybrid-plant-disease-detection.git

cd hybrid-plant-disease-detection

pip install -r requirements.txt
```

---

## ▶️ Run Project

```bash
python hybrid_plant_disease.py
```

---

## 📷 Sample Outputs

- Disease Prediction
- Confidence Score
- Top-3 Predictions
- Grad-CAM Heatmap

---

## 🎯 Future Improvements

- Mobile Deployment
- Edge Device Optimization
- Real-Time Field Image Support
- Disease Severity Estimation
- Multi-Disease Detection

---

## 👨‍💻 Authors

- Rajman Khadka
- Sangram Keshari Jena
- Sarthak Kumar Patel
- Sailendra Patel

---

## 📜 License

This project is released under the MIT License.