# 🧠 NeuroScan — Early Alzheimer's Detection from MRI Scans

> Upload a brain MRI. Get a diagnostic read in seconds.

NeuroScan is a deep learning web app that analyzes brain MRI scans and classifies the stage of Alzheimer's Disease — from healthy controls to mild, moderate, and very mild dementia. Under the hood, it runs on an **InceptionV3** architecture, exported to **ONNX** for fast, lightweight inference, and served through a clean **Flask** interface.

No heavyweight ML server. No slow load times. Just drag, drop, and diagnose.

---

## ✨ How It Works

You upload an MRI scan → the image gets sanitized and resized to `224×224` → it's normalized and fed into the ONNX-optimized InceptionV3 model → the model returns a probability distribution across four classes → the highest-confidence class is rendered back to you alongside the scan, with next-step medical guidance.

The four possible outcomes:
- 🟢 **Non-Demented** — Healthy Control
- 🟡 **Very Mild Demented**
- 🟠 **Mild Demented**
- 🔴 **Moderate Demented**

That's it — upload to insight in one smooth pass.

---

## 🛠️ Built With

- **Inference:** ONNX Runtime + NumPy
- **Backend:** Python 3.8+, Flask
- **Templating:** Jinja2
- **Frontend:** Bootstrap, custom CSS & animations

---

## 📁 Project Layout

```
├── main.py                     # Flask app entry point & routing
├── model_inception.onnx        # Pre-trained InceptionV3 model (ONNX, ~84 MB)
├── requirements.txt            # Pinned production dependencies
├── .vercelignore                # Excludes dev-only assets from deployment
├── templates/
│   ├── main.html                # Base layout
│   ├── home.html                # Landing page
│   ├── login.html                # Auth portal
│   ├── index.html                # Upload console
│   └── prediction_result.html    # Results screen
└── static/
    ├── file/                     # User-uploaded scans
    └── media/                    # UI banners & logos
```

---

## 🚀 Run It Locally

**1. Clone it**
```bash
git clone https://github.com/balaji-tp/alzheimers-detection-dl.git
cd alzheimers-detection-dl
```

**2. Spin up a virtual environment**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

**3. Install the dependencies**
```bash
pip install -r requirements.txt
```

**4. Launch**
```bash
python main.py
```
Head to **http://127.0.0.1:6074** and start uploading scans.

---

## ☁️ Deploying to Vercel

Vercel caps Python serverless functions at 500 MB — so this project was deliberately slimmed down to fit comfortably inside that limit:

- Swapped **TensorFlow** for **ONNX Runtime**, cutting the footprint from ~800 MB down to ~185 MB
- Added a `.vercelignore` to strip out notebooks, training data, and simulation files — another ~165 MB saved
- Supports **two ways to load the model:**
  - **Local** *(default)* — just keep `model_inception.onnx` in the project root
  - **Remote** — host the model on Vercel Blob or Hugging Face, set a `MODEL_URL` environment variable, and add `model_inception.onnx` to `.vercelignore` so it's never bundled

**Deployment settings:**
- Framework Preset → `Other`
- Root Directory → `/`

---

## 🗺️ Roadmap

**Priority 1 — Model Correctness**
- [ ] Fix class contamination by excluding `train/output` before `flow_from_directory`
- [x] Load the model once at server boot instead of per-request
- [ ] Align preprocessing with `inception_v3.preprocess_input`

**Priority 2 — Security**
- [x] Restrict uploads to `.png` / `.jpg` / `.jpeg` with `secure_filename`
- [ ] Swap mock auth for hashed DB lookups + Flask session tokens

**Priority 3 — Polish**
- [x] Removed unrelated leftover copy (e.g. COPD references)
- [x] Synced template variables with route response keys
- [x] Deleted the old `/simulation file` backup directory

---

*Built for early detection, faster answers, and a little peace of mind.*
