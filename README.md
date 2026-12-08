# GHOST — Graphometric Holistic Offline Signature Tomography

**GHOST** is an offline biometric signature verification and forgery-forensics application built with **TensorFlow / Keras**, available as both a **FastAPI + HTML5 Canvas Web Studio** (shareable via Hugging Face Spaces or Render) and a **PySide6 Desktop Application**.

It pairs a weight-tied **Siamese Convolutional Neural Network** (with Squeeze-and-Excitation residual attention and unit-hypersphere Contrastive / Cosine-Margin metric learning) with **Siamese Grad-CAM** stroke attribution and physical **Graphometric Telemetry**.

---

## Key Capabilities

1. **Verification Studio**
   - Interactive velocity-sensitive freehand drawing pads for Reference and Questioned signatures, alongside image upload (`.png`, `.jpg`, `.bmp`, `.tif`) and Biometric Signer Vault presets.
   - Automatic Otsu background suppression, tight ink cropping, aspect-preserving normalization (`96 × 144`), and center alignment.
   - **Siamese Grad-CAM Explainability**: computes spatial gradient attribution wrt pairwise Euclidean divergence (*Forgery Focus*) or cosine similarity (*Match Anchors*), plus an RGB aligned ink-difference overlay.
   - **Graphometric Telemetry**: compares ink density, bounding aspect ratio, Sobel stroke slant angle, connected components, and Hu invariant moment distance.

2. **Biometric Signer Vault & 1:N Identification**
   - Enroll new signers via live canvas capture or uploaded samples into a persistent local vault ([vault/](vault/)).
   - Identify unknown signatures against all enrolled signers ranked by nearest embedding distance and calibrated logistic confidence.

3. **Latent Embedding Manifold & Threshold Calibration**
   - 2D PCA projection of the 128-D L2-normalized embedding hypersphere showing enrolled signer clusters and live verified pairs.
   - Interactive decision threshold slider (`τ`) dynamically updating **FAR**, **FRR**, **Accuracy**, and **F1** across Genuine, Skilled Forgery, and Random Forgery distributions.

4. **Architecture, ROC Evaluation & CNN Inspector**
   - Layer-by-layer encoder topology and parameter breakdown, ROC curve, confusion matrix, training convergence history, and an interactive **Top-12 CNN Feature Map Inspector**.
   - Full interactive training lab is also available in the PySide6 desktop app ([main.py](main.py)).

---

## Project Structure

```text
ANN_DL PROJECT/
├── ghost_complete_standalone.py # Single-file self-contained executable ML + CLI suite
├── GHOST_ANN_DL_Presentation.pptx # 13-slide widescreen project presentation with figures
├── GHOST_Viva_Preparation_Guide.docx # Bullet-point Viva guide & Top 25 Q&As
├── export_static_site.py    # Fold Conv+BN weights & export static site assets (docs/)
├── deploy_hf.py             # Deploy Static (or Docker) Space to Hugging Face Spaces
├── web_app.py               # FastAPI web server & REST API for GHOST Web Studio
├── main.py                  # PySide6 desktop GUI entry point
├── train_baseline.py        # CLI training, EER calibration & artifact generator
├── run_web.bat              # Windows one-click Web Studio launcher
├── run_ghost.bat            # Windows one-click Desktop GUI launcher
├── Dockerfile               # Container spec for Hugging Face Spaces / Render
├── render.yaml              # Render.com Docker Blueprint
├── requirements.txt         # Full dependencies (Desktop + Web)
├── requirements-web.txt     # Lightweight headless dependencies for cloud deploy
├── web/
│   ├── index.html           # GHOST Web Studio SPA (FastAPI-backed)
│   ├── styles.css           # Dark-slate forensic theme
│   └── app.js               # HTML5 Pointer drawing pads & high-DPI Canvas charts
├── docs/                    # 100% client-side static site (HF Static Space & GitHub Pages)
│   ├── index.html
│   ├── styles.css
│   ├── ghost_engine.js      # Pure-JS ResNet-SE inference, Otsu preprocessing & Grad-CAM
│   ├── app.js
│   └── assets/              # Folded weights.bin (684 KB), manifest & precomputed analytics
├── ghost/
│   ├── config.py            # Paths, tensor geometry, ModelConfig
│   ├── preprocess.py        # Otsu ink segmentation, normalization, graphometrics
│   ├── synth.py             # Parametric Bezier + tremor skilled-forgery synthesizer
│   ├── model.py             # Siamese ResNet-SE / SigNet CNN, losses, Siamese Grad-CAM
│   ├── metrics.py           # ROC-AUC, EER, FAR/FRR, logistic confidence
│   ├── vault.py             # Persistent biometric signer vault & 1:N identification
│   ├── trainer.py           # Signer-disjoint split, training pipeline & artifact I/O
│   └── ui/                  # PySide6 dark-slate forensic desktop UI
├── tests/
│   ├── test_pipeline.py     # End-to-end ML pipeline & offscreen GUI verification
│   └── test_web_api.py      # FastAPI REST API & inference verification
├── artifacts/               # Pretrained weights, metadata, history & eval cache
├── dataset/                 # Exported complete ML dataset (NPZ, CSV, PNG zip, JSON)
└── vault/                   # Enrolled signer templates & demo forgery probes
```

---

## Quick Start

### 1. Launch the Web Studio (Recommended for Browser / Sharing)

Double-click [run_web.bat](run_web.bat), or start Uvicorn from the terminal:

```powershell
python -m uvicorn web_app:app --host 127.0.0.1 --port 7860
```

Then open `http://127.0.0.1:7860` in your browser (desktop or mobile).

### 2. Launch the Desktop Application

Double-click [run_ghost.bat](run_ghost.bat), or run:

```powershell
python main.py
```

### 3. Retrain the Baseline Model (Optional CLI)

```powershell
python train_baseline.py --backbone resnet_se --epochs 12 --signers 56 --pairs 24
```

### 4. Run Standalone All-in-One Script (`ghost_complete_standalone.py`)

Execute the entire ANN/DL pipeline from a single self-contained file ([ghost_complete_standalone.py](ghost_complete_standalone.py)):

```powershell
python ghost_complete_standalone.py --mode demo
python ghost_complete_standalone.py --mode train --backbone resnet_se --epochs 8
python ghost_complete_standalone.py --mode test
```

### 5. Run Automated Verification Tests

```powershell
python -m tests.test_pipeline
python -m tests.test_web_api
```

### 6. Project Presentation & Viva Guide

- Open [GHOST_ANN_DL_Presentation.pptx](GHOST_ANN_DL_Presentation.pptx) for the 13-slide widescreen presentation covering the problem, Siamese ResNet-SE architecture, Siamese Grad-CAM XAI, graphometric telemetry, unseen-signer results, and speaker notes.
- Open [GHOST_Viva_Preparation_Guide.docx](GHOST_Viva_Preparation_Guide.docx) for bullet-point revision of training, all 8 epochs, formulas, live demo script, and Top 25 lecturer viva Q&As.

### 7. Complete Exported Dataset (`dataset/`)

All exact training (`740` pairs / `37` signers), unseen-signer validation (`220` pairs / `11` signers), and biometric vault (`25` images / `5` signers) data are exported in [dataset/](dataset/):
- [ghost_dataset_complete.npz](dataset/ghost_dataset_complete.npz) — Compressed NumPy archive (`train_x1`, `train_x2`, `train_y`, `val_x1`, `val_x2`, `val_y`, `vault_images`)
- [ghost_dataset_pairs.csv](dataset/ghost_dataset_pairs.csv) — Excel/pandas-ready table of all `960` pairs with graphometric descriptors & validation L2 distances
- [ghost_dataset_images.zip](dataset/ghost_dataset_images.zip) — Portable ZIP of all `889` PNG signature images (`864` synthetic train/val + `25` vault)
- [dataset_summary.json](dataset/dataset_summary.json) — Machine-readable split counts & loader example

---

## Live Public Websites (100% Free, Zero Server Needed)

Both live links run the exact trained **ResNet-SE Siamese neural network (`176,475` params)**, **Siamese Grad-CAM**, **Otsu preprocessing**, **Graphometrics**, and **1:N Signer Vault** directly inside your browser:

- **Hugging Face Space (Live):** https://huggingface.co/spaces/hassan-malik-59610/ghost-signature-tomography
- **Hugging Face Direct Web App:** https://hassan-malik-59610-ghost-signature-tomography.static.hf.space
- **GitHub Pages (Live from `docs/`):** https://hassanmalik234.github.io/ghost-signature-tomography/

---

## Sharing & Cloud Deployment

### Option A: Free Static Hosting (Hugging Face Static Space & GitHub Pages)

1. Run `python export_static_site.py` to fold Conv2D + BatchNorm weights into [docs/assets/weights.bin](docs/assets/weights.bin) (`683.9 KB`, verified `8.94e-08` parity vs TensorFlow).
2. Run `python deploy_hf.py` to publish [docs/](docs/) to a free Hugging Face Static Space, and serve `main:/docs` via GitHub Pages.

### Option B: FastAPI + Docker Server (Local / Render / Hugging Face PRO)

1. Double-click [run_web.bat](run_web.bat) for local FastAPI hosting at `http://127.0.0.1:7860`.
2. Or deploy [Dockerfile](Dockerfile) / [render.yaml](render.yaml) on any Docker host exposing port `7860`.

---

## Web REST API Overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Model backbone, ROC-AUC, EER, active `τ`, vault count |
| `GET` | `/api/vault` | List enrolled signers and thumbnails |
| `GET` | `/api/vault/{signer_id}/sample/{kind}` | Fetch `reference`, `genuine`, or `forgery` sample |
| `POST` | `/api/verify` | Run Siamese verification, Grad-CAM, ink overlay, graphometrics |
| `POST` | `/api/vault/identify` | 1:N open-set identification against all enrolled signers |
| `POST` | `/api/vault/enroll` | Enroll a new signer (1–6 signature samples) |
| `DELETE` | `/api/vault/{signer_id}` | Remove an enrolled signer |
| `POST` | `/api/threshold` | Update active decision boundary `τ` |
| `GET` | `/api/analytics` | ROC curve, confusion matrix, PCA manifold, distributions, layer table |
| `GET` | `/api/feature-maps` | Extract Top-12 CNN filter activations for a signer & layer |
