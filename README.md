# NeuroScan — Early Alzheimer's Detection DL

```text
███╗   ██╗███████╗██║   ██╗██████╗  ██████╗ ███████╗███╗   ██╗
████╗  ██║██╔════╝██║   ██║██╔══██╗██╔═══██╗██╔════╝████╗  ██║
██╔██╗ ██║█████╗  ██║   ██║██████╔╝██║   ██║███████╗██╔██╗ ██║
██║╚██╗██║██╔══╝  ██║   ██║██╔══██╗██║   ██║╚════██║██║╚██╗██║
██║ ╚████║███████╗╚██████╔╝██║  ██║╚██████╔╝███████║██║ ╚████║
╚═╝  ╚═══╝╚══════╝ ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝
```

🌐 **[LIVE DEMO](https://alzheimers-detection-dl.vercel.app)** | 📁 **[GitHub Repository](https://github.com/balaji-tp/alzheimers-detection-dl)**

> Early Detection of Alzheimer's Disease from Brain MRI Scans using InceptionV3 Deep Learning & ONNX Runtime

`Python` `Flask` `InceptionV3` `ONNX Runtime` `NumPy` `Pillow` `Bootstrap` `Vercel`

---

## Table of Contents
- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Tech Stack](#tech-stack)
- [Machine Learning & Inference Pipeline](#machine-learning--inference-pipeline)
- [Request Walkthrough](#request-walkthrough)
- [Quick Start](#quick-start)
- [Vercel Serverless Deployment](#vercel-serverless-deployment)
- [Environment Variables](#environment-variables)
- [Project Requirements Checklist](#project-requirements-checklist)

---

## Overview
**NeuroScan** is a next-generation, deep learning-powered medical diagnostic workspace engineered for early detection and classification of Alzheimer's Disease stage from brain MRI (Magnetic Resonance Imaging) scans. 

By analyzing structural brain changes across MRI scans, NeuroScan categorizes results into four critical diagnostic stages: **Non-Demented (Healthy Control)**, **Very Mild Demented**, **Mild Demented**, and **Moderate Demented**. 

To deliver near-instantaneous inference under tight serverless execution limits, NeuroScan leverages an optimized **InceptionV3 Convolutional Neural Network (CNN)** exported to **ONNX Runtime**, reducing deployment footprint by **75%** while eliminating heavy TensorFlow dependencies.

---

## Key Features

| Feature | Description |
| :--- | :--- |
| **Brain MRI Diagnostic Classification** | Upload any brain MRI scan to instantly classify cognitive impairment across 4 dementia stages. |
| **High-Speed ONNX Runtime Engine** | Utilizes graph-optimized ONNX model format for ultra-fast, CPU-bound inference under 200ms. |
| **Serverless Memory Optimization** | Replaced heavy ~800MB TensorFlow framework with lightweight ~185MB ONNX execution stack for Vercel. |
| **Dynamic Model Bootstrapping** | Warm-loads local ONNX weights on boot with automatic fallback streaming from remote CDN/Blob (`MODEL_URL`). |
| **In-Memory Byte Stream Pipeline** | Processes uploaded images directly in memory (`BytesIO` + Base64) preventing read-only file system errors on serverless platforms. |
| **Clinical UI & Diagnostic Guidance** | Clean Bootstrap web application with diagnostic confidence output and stage-specific medical guidance. |

---

## System Architecture

```text
          +----------------------------------------------+
          |            STEP 1 - USER MRI UPLOAD          |
          |  Brain MRI image (PNG/JPG/JPEG) submitted    |
          |  via Flask Jinja2 Web Console                |
          +---------------------+------------------------+
                                |
                                v
          +----------------------------------------------+
          |         STEP 2 - IN-MEMORY SANITIZATION      |
          |  BytesIO stream read, RGB conversion,        |
          |  resized to 224x224 & normalized [0, 1]       |
          +---------------------+------------------------+
                                |
                                v
          +----------------------------------------------+
          |         STEP 3 - ONNX RUNTIME INFERENCE      |
          |  Tensor fed into warm-loaded InceptionV3     |
          |  ONNX Session for logit probability output   |
          +---------------------+------------------------+
                                |
                                v
          +----------------------------------------------+
          |          STEP 4 - ARGMAX CLASSIFICATION      |
          |  Classify probability tensor into 1 of 4     |
          |  clinical stages + Base64 image encoding     |
          +---------------------+------------------------+
                                |
                                v
          +----------------------------------------------+
          |         RESPONSE RENDERED TO CLINICIAN       |
          |  Diagnostic result rendered inline with scan  |
          |  and recommended clinical next steps         |
          +---------------------+------------------------+
```

---

## Tech Stack

| Category | Technology |
| :--- | :--- |
| **Core Language** | Python 3.8+ |
| **Web Framework** | Flask 3.0.3 (WSGI / Serverless ready) |
| **Deep Learning Architecture** | InceptionV3 Convolutional Neural Network (CNN) |
| **Inference Engine** | ONNX Runtime 1.18.0 (CPU High Performance Execution) |
| **Image Preprocessing** | Pillow (PIL) 10.3.0 & NumPy 1.26.4 |
| **Frontend UI** | HTML5, Vanilla CSS3, Jinja2 Templating, Bootstrap |
| **Deployment Platform** | Vercel Serverless Python Runtime (`vercel.json`) |

---

## Machine Learning & Inference Pipeline

NeuroScan applies structured Computer Vision & Deep Learning principles to reliably process MRI scans:

### 1. InceptionV3 Transfer Learning Architecture
The core model relies on **InceptionV3**, utilizing factorized convolutions and grid-size reduction modules to extract intricate structural patterns (such as hippocampal atrophy and ventricular enlargement) from brain scans.

### 2. ONNX Weight Graph Optimization
The original Keras/TensorFlow `.h5` model (~91 MB) was converted into an **ONNX (Open Neural Network Exchange)** computational graph (`model_inception.onnx`). This eliminates the need to load TensorFlow (~800 MB runtime), slashing server startup cold times to under 1 second.

### 3. In-Memory Image Sanitization & Normalization
Incoming scan uploads undergo real-time transformation:
- Read directly into `io.BytesIO` memory buffers.
- Converted to 3-channel RGB.
- Resized to `(224, 224)` via bilinear/nearest interpolation.
- Scaled to floating-point NumPy tensor range `[0.0, 1.0]`.
- Reshaped to batch tensor format `(1, 224, 224, 3)`.

### 4. Multi-Stage Clinical Classification
The model returns a softmax probability vector across four clinical target outcomes:
- 🟢 **Non-Demented** — Healthy Control
- 🟡 **Very Mild Demented** — Early stage cognitive decline
- 🟠 **Mild Demented** — Moderate cognitive impairment
- 🔴 **Moderate Demented** — Advanced stage dementia

### 5. Serverless Memory Management & Warm Bootstrapping
To optimize serverless execution, the ONNX `InferenceSession` is instantiated globally at server startup. If the model file is not present locally, it dynamically streams the weights from an external `MODEL_URL` environment variable into `/tmp` storage.

---

## Request Walkthrough

```text
User (Browser) --> Flask Web App --> /upload route --> ONNX Engine --> Base64 Encoder --> Client UI
     |                  |                  |                |               |                 |
     | Uploads MRI scan |                  |                |               |                 |
     |----------------> |                  |                |               |                 |
     |                  | POST multipart   |                |               |                 |
     |                  |----------------> |                |               |                 |
     |                  |                  | Preprocess     |               |                 |
     |                  |                  | 224x224 Tensor |               |                 |
     |                  |                  |--------------> |               |                 |
     |                  |                  |                | Run session   |                 |
     |                  |                  |                |-------------> |                 |
     |                  |                  | Argmax result  |               |                 |
     |                  |                  | <------------- |               |                 |
     |                  |                  | Encode Base64 URI              |                 |
     |                  |                  |------------------------------->|                 |
     |                  | Render result.html                                                  |
     |                  | <------------------------------------------------------------------ |
     | Rendered UI      |                                                                     |
     | <--------------- |                                                                     |
```

---

## Quick Start

### Prerequisites
- **Python 3.8+**
- **pip** package manager
- **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/balaji-tp/alzheimers-detection-dl.git
cd alzheimers-detection-dl
```

### 2. Create a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
python main.py
```
Open **`http://127.0.0.1:6074`** in your browser to access the diagnostic portal.

---

## Vercel Serverless Deployment

NeuroScan is fully optimized for single-click deployment on **Vercel Serverless Functions**.

### Deployment Setup
1. Push your code to GitHub.
2. Import the project into **Vercel**.
3. Set Framework Preset to **`Other`**.
4. Set Root Directory to **`./`**.
5. *(Optional)* Add environment variable `MODEL_URL` if hosting the model remotely on Vercel Blob or Hugging Face.

### Build Configuration (`vercel.json`)
```json
{
  "rewrites": [
    { "source": "/(.*)", "destination": "/api/index" }
  ]
}
```

---

## Environment Variables

| Variable | Required | Description |
| :--- | :--- | :--- |
| `SECRET_KEY` | Optional | Flask session encryption key. |
| `MODEL_URL` | Optional | Remote HTTP URL to download `model_inception.onnx` dynamically if not bundled locally. |
| `PORT` | Optional | Local port for Flask dev server (Default: `6074`). |

---

## Project Requirements Checklist
- [x] **Individual Project:** Unique deep learning application for Alzheimer's MRI stage detection.
- [x] **Programming Language:** Python 3.8+ full-stack implementation.
- [x] **Machine Learning Pipeline:** InceptionV3 transfer learning CNN, in-memory image tensor normalization, multi-class classification.
- [x] **Inference Optimization:** ONNX Runtime integration for CPU-accelerated fast inference.
- [x] **Web Framework:** Flask WSGI / Serverless web application.
- [x] **Frontend UI:** Responsive Bootstrap interface with interactive upload, inline preview, and diagnostic output.
- [x] **Deployment:** Vercel serverless ready (`vercel.json` + `api/index.py` entry point).

---

<p center>
Built with care — <strong>NeuroScan | Alzheimer's Detection DL</strong>
<br>
<a href="https://alzheimers-detection-dl.vercel.app">Live Demo</a> | <a href="https://github.com/balaji-tp/alzheimers-detection-dl">GitHub Repository</a>
</p>
