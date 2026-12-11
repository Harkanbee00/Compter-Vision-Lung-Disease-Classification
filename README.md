# Chest X-Ray Lung Disease Classifier & Error Analysis

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cv-lung-disease.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)

An interactive computer vision prototype for classifying chest radiographs into three diagnostic categories—**Normal**, **Lung Opacity**, and **Viral Pneumonia**—deployed via Streamlit for real-time inference.

🔗 **Live Interactive App:** [cv-lung-disease.streamlit.app](https://cv-lung-disease.streamlit.app/)

---

## 1. Motivation
Early identification of pneumonia and lung opacity on chest X-rays is critical, yet manual radiograph interpretation is time-consuming and constrained by specialist shortages in low-resource clinics. This project explores how lightweight convolutional neural networks (CNNs) can provide rapid screening support, while investigating the failure modes that prevent raw models from being trusted blindly in clinical settings.

## 2. Dataset & Model Pipeline
* **Dataset:** Kaggle Chest X-Ray / Lung Disease Dataset categorised into three classes (`Normal`, `Lung Opacity`, `Viral Pneumonia`).
* **Architecture & Training:** Transfer learning built on a MobileNet-based CNN backbone (trained via Teachable Machine and exported as a TensorFlow `SavedModel` in `model.savedmodel/`).
* **Deployment (`app.py`):** Loads the `SavedModel` and class mappings (`labels.txt`), preprocesses uploaded chest radiographs (`224 × 224` normalisation), and outputs class probabilities in real time.

## 3. Model Audit, Limitations & Clinical Disclaimer
* **Artefact & Saliency Audit:** Post-hoc visual error analysis (Grad-CAM / saliency inspection) demonstrated that rapid transfer-learning models on public X-ray datasets can rely on non-anatomical cues—such as scan border markers, framing differences, and contrast artefacts—driving false-positive predictions when tested on out-of-distribution radiographs.
* **Non-Clinical Disclaimer:** This application is developed strictly for **educational, benchmarking, and research purposes**. It is not a certified medical device and must not be used for clinical diagnosis or patient management.

## 4. Repository Structure
```text
├── app.py                                    # Streamlit web application for real-time inference
├── model.savedmodel/                         # Exported TensorFlow SavedModel weights & graph
├── labels.txt                                # Class index-to-label mapping
├── requirements.txt                          # Python dependencies for Streamlit deployment
├── Sample Images/                            # Sample chest X-rays for quick testing
├── Lung_Image_Classification_Report.pdf      # Technical project report
└── Lung_Disease_Classification_Slides.pptx   # Project presentation deck
