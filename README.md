# Real-Time Helmet Compliance Detection System

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=flat-square)](https://docs.ultralytics.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Application-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)

An end-to-end computer vision system that detects whether two-wheeler riders are wearing helmets in traffic images and videos. The project includes dataset preprocessing, YOLOv8n fine-tuning, evaluation on unseen data, model benchmarking, and a FastAPI-based inference application.

> **Project status:** The application currently runs locally and has not yet been deployed to a public server.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Workflow](#system-workflow)
- [Dataset](#dataset)
- [Model Training](#model-training)
- [Evaluation Results](#evaluation-results)
- [Model Comparison](#model-comparison)
- [Web Application](#web-application)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Running the Project Pipeline](#running-the-project-pipeline)
- [Limitations and Future Scope](#limitations-and-future-scope)
- [Contributors](#contributors)
- [Contact](#contact)

---

## Overview

Manual monitoring of helmet compliance across traffic footage is time-consuming and difficult to scale. This project uses deep learning and computer vision to identify helmet usage automatically.

The system performs two-class object detection:

- **With Helmet:** Rider detected wearing a helmet
- **Without Helmet:** Rider detected without a helmet

Each prediction contains:

- A bounding box
- Predicted class
- Confidence score
- Colour-coded visual annotation

The custom YOLOv8n model is integrated with a FastAPI application that supports inference across images, videos, webcam frames, remote image URLs, and YouTube inputs.

---

## Key Features

- Two-class helmet compliance detection
- YOLOv8n transfer learning and fine-tuning
- Pascal VOC to YOLO annotation conversion
- Separate training, validation, and testing datasets
- Evaluation using precision, recall, F1-score, and mAP
- Custom model versus pretrained model benchmarking
- Image, video, webcam, URL, and YouTube inference
- Runtime model switching
- Detection history and CSV export
- CPU and GPU-compatible inference
- Local FastAPI web interface

---

## System Workflow

```text
Raw Images and Pascal VOC Annotations
                  |
                  v
       Annotation Conversion
         Pascal VOC -> YOLO
                  |
                  v
     Train / Validation / Test Split
           80% / 10% / 10%
                  |
                  v
       YOLOv8n Model Fine-Tuning
                  |
                  v
      Evaluation on Unseen Test Data
                  |
                  v
  Custom vs Pretrained Model Comparison
                  |
                  v
     FastAPI Inference Application
                  |
                  v
 Image / Video / Webcam / URL / YouTube
```

---

## Dataset

The dataset contains **764 annotated traffic images** with Pascal VOC XML annotations.

### Dataset Split

| Split | Images | Purpose |
|---|---:|---|
| Training | 611 | Model learning |
| Validation | 76 | Hyperparameter monitoring and model selection |
| Testing | 77 | Final evaluation on unseen data |
| **Total** | **764** | — |

### Classes

| Class ID | Class |
|---:|---|
| 0 | With Helmet |
| 1 | Without Helmet |

The `split_data.ipynb` notebook performs the following operations:

1. Loads images and Pascal VOC XML annotations.
2. Converts bounding boxes into normalized YOLO format.
3. Divides the dataset into training, validation, and testing subsets.
4. Generates the required YOLO directory structure.
5. Creates the `data.yaml` configuration file.

---

## Model Training

The system uses **YOLOv8 Nano**, a lightweight object-detection model suitable for real-time applications.

### Training Configuration

| Parameter | Value |
|---|---|
| Base model | YOLOv8n |
| Input resolution | 640 × 640 |
| Batch size | 16 |
| Early-stopping patience | 10 |
| Model parameters | Approximately 3.01 million |
| Model size | Approximately 5.95 MB |
| Framework | PyTorch and Ultralytics |

Transfer learning was used by fine-tuning pretrained YOLOv8n weights on the helmet-compliance dataset.

YOLOv8n was selected because it provides a useful balance between:

- Detection accuracy
- Inference speed
- Model size
- Hardware requirements
- Suitability for real-time processing

---

## Evaluation Results

The model was evaluated using Ultralytics validation on the unseen test split.

One corrupted annotation was automatically skipped during evaluation, resulting in **76 valid test images and 136 ground-truth instances**.

### Overall Test Performance

| Metric | Result |
|---|---:|
| Precision | **91.28%** |
| Recall | **90.14%** |
| F1-score | **90.71%** |
| mAP@50 | **94.90%** |
| mAP@50–95 | **64.98%** |
| Approximate CPU throughput | **19–21 FPS** |

> `mAP@50` represents mean average precision at an Intersection over Union threshold of 0.50. It should not be interpreted as conventional classification accuracy.

### Class-Level Performance

| Class | Precision | Recall | F1-score | mAP@50 |
|---|---:|---:|---:|---:|
| With Helmet | 89.17% | 97.06% | 92.94% | 97.48% |
| Without Helmet | 93.40% | 83.23% | 88.02% | 92.32% |

These results indicate that the model performs strongly across both helmet-compliance classes while remaining lightweight enough for near-real-time CPU inference.

---

## Model Comparison

The custom fine-tuned model was compared with an externally pretrained helmet-detection model using the same test images and evaluation settings.

| Metric | Custom Model | Pretrained Model |
|---|---:|---:|
| Model size | 5.95 MB | 5.96 MB |
| CPU throughput | **19.0 FPS** | 16.6 FPS |
| Overall precision | 82.32% | **82.50%** |
| Overall recall | **97.12%** | 94.96% |
| Overall F1-score | **89.11%** | 88.29% |
| Mean IoU | 83.81% | **85.48%** |
| Without Helmet F1-score | **88.31%** | 82.50% |
| Missed detections | **4** | 7 |

The custom model achieved:

- Higher overall recall
- Fewer missed detections
- Faster CPU inference
- A **5.81 percentage-point improvement** in F1-score for the `Without Helmet` class

This comparison demonstrates the value of fine-tuning the model on traffic scenes relevant to the target use case.

---

## Web Application

The project includes a FastAPI-based web application implemented in `app.py`.

### Supported Inputs

- Uploaded images
- Sample images
- Remote image URLs
- Uploaded videos
- Webcam frames
- YouTube videos and streams

### Application Features

- Colour-coded detection boxes
- Helmet-compliance counts
- Prediction confidence scores
- Custom and pretrained model switching
- Detection-history tracking
- CSV report export
- Model and system information
- Local browser-based interface

The application currently runs locally at:

```text
http://localhost:8000
```

---

## Technology Stack

### Core Technologies

- Python
- YOLOv8
- PyTorch
- Ultralytics
- OpenCV
- FastAPI
- Uvicorn
- Supervision

### Data and Visualisation

- NumPy
- Pandas
- Matplotlib
- Pillow

### Additional Tools

- Jupyter Notebook
- yt-dlp
- Git
- GitHub

---

## Repository Structure

```text
Real-Time-Helmet-Compliance-Detection/
│
├── saved_models/
│   ├── best.pt
│   └── helmet_detection_model.pt
│
├── data/
│   ├── images/
│   └── annotations/
│
├── HelmetDataset/
│   ├── train/
│   ├── val/
│   ├── test/
│   └── data.yaml
│
├── docs/
│   ├── assets/
│   └── Helmet_Violation_Detection.pptx
│
├── split_data.ipynb
├── train_model.ipynb
├── test_model.ipynb
├── compare.ipynb
├── compre.py
├── app.py
├── EXP.md
├── requirements.txt
├── .gitignore
└── README.md
```

> The raw dataset, processed dataset, training outputs, and large generated files may be excluded from GitHub through `.gitignore`.

---

## Installation

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd Real-Time-Helmet-Compliance-Detection
```

Replace `YOUR_REPOSITORY_URL` with the URL of this repository.

### 2. Create a Virtual Environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### macOS or Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Model Weights

Ensure that the required model files are available:

```text
saved_models/best.pt
saved_models/helmet_detection_model.pt
```

---

## Running the Application

### Option 1: Run with Python

```bash
python app.py
```

### Option 2: Run with Uvicorn

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open the following URL in your browser:

```text
http://localhost:8000
```

---

## Running the Project Pipeline

The notebooks should be executed in the following order:

### 1. Prepare the Dataset

```text
split_data.ipynb
```

This notebook:

- Reads Pascal VOC annotations
- Converts annotations into YOLO format
- Creates the 80/10/10 dataset split
- Generates `data.yaml`

### 2. Train the Model

```text
train_model.ipynb
```

This notebook:

- Loads pretrained YOLOv8n weights
- Fine-tunes the model on the helmet dataset
- Monitors validation performance
- Saves the best-performing checkpoint

### 3. Evaluate the Model

```text
test_model.ipynb
```

This notebook:

- Evaluates the custom model on unseen test data
- Calculates precision, recall, F1-score, and mAP
- Reports per-class performance
- Measures inference latency
- Generates evaluation visualisations

### 4. Compare Models

```text
compare.ipynb
```

or:

```bash
python compre.py
```

This stage compares the custom model with the pretrained model using:

- Precision
- Recall
- F1-score
- IoU
- Inference latency
- Per-class detection performance

### 5. Launch the Application

```bash
python app.py
```

---

## Limitations and Future Scope

### Current Limitations

- The system currently detects only helmet compliance.
- It does not identify vehicle registration numbers.
- Detection quality may decrease under severe occlusion, poor lighting, or motion blur.
- The application is currently executed locally rather than through a public deployment.
- Detection history is maintained in application memory and is not stored in a persistent database.

### Planned Improvements

- Add automatic number-plate recognition
- Detect additional violations such as overloading and triple riding
- Add persistent database storage
- Implement user authentication and role-based access
- Deploy the application on a cloud platform
- Introduce Docker-based containerisation
- Add automated testing and CI/CD
- Optimise inference using ONNX or TensorRT
- Support continuous CCTV and RTSP streams

---

## Responsible Use

This project is an educational computer-vision prototype. Model predictions should not be used as the sole basis for legal penalties or automated enforcement without human verification, appropriate testing, and compliance with applicable laws and privacy requirements.

---

## Contributors

This project was developed as a team academic project by:

- **Monika**
- **Nishant Rajora**
- **Palak Kansal**

---

## Contact

### Monika Nahadiya

- **LinkedIn:** [Connect with me on LinkedIn](https://www.linkedin.com/in/monika-nahadiya-a99558289/)

If you found this project useful, consider giving the repository a star.

---

<p align="center">
  Developed with Python, YOLOv8, OpenCV and FastAPI
</p>
