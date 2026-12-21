# 🌴 ArecaVision AI
### AI-Driven Arecanut Disease Detection and Severity Assessment System Using Deep Learning

## 📌 Project Overview

ArecaVision AI is an Artificial Intelligence and Deep Learning-based project designed to identify arecanut plant diseases and health conditions from images.

The system uses a trained MobileNetV2 model to analyse uploaded images and predict the corresponding arecanut condition with a confidence score.

The project aims to support smarter agricultural monitoring through image-based disease classification.

## 🎯 Objectives

- Identify arecanut plant diseases using deep learning.
- Classify images into nine different categories.
- Provide prediction results with confidence scores.
- Develop a simple and user-friendly web application.
- Explore future possibilities for disease severity assessment.

## 🧠 Technologies Used

- Python
- TensorFlow and Keras
- MobileNetV2
- Streamlit
- NumPy
- Pillow

## 🌱 Disease and Condition Categories

The trained model supports nine categories:

1. Bud Borer
2. Healthy Foot
3. Healthy Leaf
4. Healthy Nut
5. Healthy Trunk
6. Mahali / Koleroga
7. Stem Cracking
8. Stem Bleeding
9. Yellow Leaf Disease

## ⚙️ System Workflow

1. Upload an arecanut plant image.
2. Resize and preprocess the image.
3. Analyse the image using the trained MobileNetV2 model.
4. Predict the corresponding condition.
5. Display the predicted condition and confidence score.

## 🖥️ Web Application Features

- Professional ArecaVision AI dashboard.
- Image upload functionality.
- AI-powered disease classification.
- Prediction confidence display.
- Disease information library.
- Project information section.

## 📂 Project Structure

```text
ArecaVision-AI/
│
├── app.py
├── Arecanut_Disease_Model.keras
├── requirements.txt
└── README.md
```

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd ArecaVision-AI
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

### 5. Open the application

Visit:

```text
http://localhost:8501
```

## 📊 Model Information

- Architecture: MobileNetV2
- Learning approach: Transfer Learning
- Framework: TensorFlow / Keras
- Input image size: 224 × 224 pixels
- Output categories: 9

## 🔬 Future Enhancements

- Expert-validated disease severity assessment.
- Larger and more diverse agricultural image datasets.
- Improved model evaluation and generalisation.
- Additional disease categories.
- Deployment as a publicly accessible web application.

## ⚠️ Disclaimer

The application provides AI-generated predictions for educational and research purposes. Predictions are not confirmed agricultural diagnoses. Consult qualified agricultural experts before making treatment decisions.

The current implementation focuses on nine-class image classification. Validated disease severity assessment requires additional expert-labelled data and evaluation.

## 👩‍💻 Project Information

**Project Name:** ArecaVision AI

**Domain:** Artificial Intelligence and Machine Learning

**Project Type:** Engineering Mini Project

**Project Title:** AI-Driven Arecanut Disease Detection and Severity Assessment System Using Deep Learning

---

*Building smarter agricultural solutions with Artificial Intelligence.* 🌱
