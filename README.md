# ```
#  █████╗ ██╗     ███████╗██╗  ██╗███████╗██╗███╗   ███╗███████╗██████╗ 
# ██╔══██╗██║     ╚══███╔╝██║  ██║██╔════╝██║████╗ ████║██╔════╝██╔══██╗
# ███████║██║       ███╔╝ ███████║█████╗  ██║██╔████╔██║█████╗  ██████╔╝
# ██╔══██║██║      ███╔╝  ██╔══██║██╔══╝  ██║██║╚██╔╝██║██╔══╝  ██╔══██╗
# ██║  ██║███████╗███████╗██║  ██║███████╗██║██║ ╚═╝ ██║███████╗██║  ██║
# ╚═╝  ╚═╝╚══════╝╚══════╝╚═╝  ╚═╝╚══════╝╚═╝╚═╝     ╚═╝╚══════╝╚═╝  ╚═╝
# ```

## Early Alzheimer's Disease Detection Using MRI & Transfer Learning

A deep learning-powered web platform that evaluates brain MRI scans to classify the stage of Alzheimer's Disease. Leveraging an **InceptionV3** neural network framework integrated with a **Flask** microservice, it delivers rapid diagnostic evaluation.

---

### SYSTEM ARCHITECTURE & DATA FLOW

```
User MRI Image (JPG/PNG)
       │
       ▼
┌──────────────────────────────────────────────┐
│ STEP 1 · UPLOAD & PREPROCESSING              │
│ · Raw secure filename sanitization           │
│ · Resize to target dimension (224, 224, 3)   │
│ · Normalize pixel values (Inception scaling) │
└─────────────────────┬────────────────────────┘
                      │
                      ▼
┌──────────────────────────────────────────────┐
│ STEP 2 · MODEL INFERENCE                     │
│ · Warm load model_inception.onnx (global)    │
│ · Tensor conversion (expand dims)            │
│ · Multi-class probability distribution via ORT│
└─────────────────────┬────────────────────────┘
                      │
                      ▼
┌──────────────────────────────────────────────┐
│ STEP 3 · TARGET CLASSIFICATION                │
│ · Argmax indexing mapped to target classes:  │
│   - Mild Demented                            │
│   - Moderate Demented                        │
│   - Non-Demented (Healthy Control)           │
│   - Very Mild Demented                       │
└─────────────────────┬────────────────────────┘
                      │
                      ▼
┌──────────────────────────────────────────────┐
│ STEP 4 · VISUALIZATION & PORTAL               │
│ · Dynamic Jinja2 template rendering          │
│ · Side-by-side MRI visual feedback           │
│ · Medical consultation action links          │
└──────────────────────────────────────────────┘
```

---

### TECH STACK

*   **Deep Learning Inference**: ONNX Runtime, NumPy
*   **Web Services**: Python 3.8+, Flask, Jinja2 Templates
*   **Styling & UI**: Bootstrap, Vanilla CSS, Custom animations

---

### DIRECTORY STRUCTURE

```
├── main.py                 # Flask server main application and routing
├── model_inception.onnx    # Pre-trained and optimized InceptionV3 ONNX model (~84 MB)
├── .vercelignore           # Excludes heavy development assets from deployment
├── requirements.txt        # Lightweight pinned production dependencies
├── templates/              # HTML layout and client-facing pages
│   ├── main.html           # Base layout wrapper
│   ├── home.html           # Welcome page
│   ├── login.html          # Authentication portal
│   ├── index.html          # File upload console
│   └── prediction_result.html # Inference results screen
├── static/                 # Static assets directory
│   ├── file/               # Destination for user uploaded scans
│   └── media/              # UI banners and logos
```

---

### LOCAL INSTALLATION & RUN GUIDE

Follow these steps to set up the runtime environment on your local system.

#### 1. Clone the Repository
```bash
git clone https://github.com/balaji-tp/alzheimers-detection-dl.git
cd alzheimers-detection-dl
```

#### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

#### 3. Install Dependencies
Install the required packages. Ensure your virtual environment is active:
```bash
pip install -r requirements.txt
```

#### 4. Run the Application
Start the Flask local development server:
```bash
python main.py
```
The console will log the local address. Open your browser and navigate to:
`http://127.0.0.1:6074`

---

### VERCEL DEPLOYMENT GUIDE

To deploy this Flask application to Vercel, it has been optimized to fit within the 500 MB Python serverless function bundle limit:

*   **Lightweight Inference**: We migrated from TensorFlow (~800+ MB on disk) to **ONNX Runtime** (~185 MB on disk).
*   **Ignored Files**: We use `.vercelignore` to exclude development notebooks, datasets (`train/`), and simulation directories, saving ~165 MB of bundle space.
*   **Hybrid Model Loading**: The app supports loading the model locally (total size ~270 MB) or dynamically from a remote URL to save even more space:
    *   **Local Option**: Standard deployment. Keep `model_inception.onnx` in the root.
    *   **Remote Option**: Upload the model to Vercel Blob/Hugging Face, add the `MODEL_URL` environment variable in the Vercel Dashboard, and uncomment `model_inception.onnx` in `.vercelignore`.

To deploy, configure:
1. **Framework Preset**: Select **Other** (Vercel automatically detects the `vercel.json` routing rules).
2. **Root Directory**: Select `/` (default).

---

### ARCHITECTURAL AUDIT & ROADMAP

An intensive architectural review of the codebase was conducted, identifying key areas for production stabilization. Below is the project's development roadmap:

#### Phase A: Fix Model Loading & Class Contamination (Priority 1)
- [ ] **Remove Data Leakage**: Exclude the `train/output` path generated during augmentation from the dataset directory before feeding it to `flow_from_directory` to resolve 6-class mismatch issues.
- [x] **Optimize Model Memory**: Move `load_model()` to a global context at server boot time in `main.py` instead of running it on-demand inside the upload route.
- [ ] **Align Preprocessing**: Match model inputs using `tensorflow.keras.applications.inception_v3.preprocess_input` instead of manual pixel scaling.

#### Phase B: Secure File Handling & Sessions (Priority 2)
- [x] **Implement File Sanitization**: Enforce extension limits (strictly `.png`, `.jpg`, `.jpeg`) and wrap file inputs in Werkzeug's `secure_filename`.
- [ ] **Secure User Authentication**: Replace mock verification check with hashed database lookups and manage states via Flask session tokens.

#### Phase C: Interface & UI Clean-up (Priority 3)
- [x] **Polish Text Assets**: Remove copy-pasted references to respiratory diseases and COPD on the dashboard; align all content with Alzheimer's disease diagnosis.
- [x] **Parameter Harmonization**: Match variable names passed in route responses to the properties expected in the template files.
- [x] **Clean Redundancies**: Delete the obsolete code backup directory `/simulation file`.
