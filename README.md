# AI Otoscope – Ear Disease Detection System


## Accuracy and confidence gate (updated)

- The current bundled metrics record reports **92.21% group cross-validation accuracy** for the selected Random Forest model and **99.01% held-out accuracy** on its recorded test split. These are existing recorded results, not a new evaluation performed during this update.
- The application now requires a **minimum 80% model score** before returning a named class. Scores below 80%, poor-quality images, and out-of-domain images are reported as inconclusive/withheld rather than being forced into a disease category.
- The displayed model score is not a clinically validated probability. An 80% threshold does not mean an 80% chance that the diagnosis is correct.
- The classical training script now fits its temperature-calibration parameter from group-held-out out-of-fold predictions. To apply that calibration to the bundled model and produce fresh metrics, retrain with the original labelled otoscope dataset using the command below.
- Do not claim clinical accuracy or deploy this as a diagnostic device without independent external validation by qualified clinicians on representative, patient-level-separated data.


Web app that analyses otoscope images (upload or camera), checks image quality, reports findings with their limits,
and produces a downloadable hospital-style PDF with the original image. **Screening and educational aid only – not a diagnosis.**

## Run it

**Easiest:** Windows - double-click `run_windows.bat`. macOS/Linux - `bash run_mac_linux.sh`. They create the environment, install the packages and start the app
(no activation step needed). Manual steps:

```bash
cd backend
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                                             # → http://localhost:8000
```

The trained model (`backend/models/model_classical.joblib`) is included. If loading fails because your scikit-learn version
differs, retrain it (about 2 minutes on a laptop CPU):

```bash
python ml/train_classical.py --data /path/to/folder_containing_Otoscopic_Data
```

* The frontend (React 18 + Babel in the browser, Tailwind CDN, `frontend/styles.css`) is served by Flask – no Node build needed,
  but the page needs internet access to load React, Tailwind and fonts from CDNs.
* **Camera access needs `https://` or `http://localhost`.** For phones on your network, put the app behind HTTPS.
* Optional env vars: `PORT`, `HOST`, `OTOSCOPE_DB` (SQLite path), `OTOSCOPE_CACHE_TTL` (seconds, default 3600),
  `ANTHROPIC_API_KEY` (+ `ANTHROPIC_MODEL`) to enable the optional multimodal observations (see below).

## How it works

```
upload / camera ─► PREPROCESSING (backend/preprocessing/): decode + validate (JPG PNG WEBP BMP, PDF image extraction) ─► quality check (blur, exposure, field) ─► centre-crop + resize to 224 px
   ─► out-of-domain check (kNN distance to training images) ─► classifier ─► finding / inconclusive / withheld
   ─► colour-region measurements + outlined regions ─► knowledge-base text ─► PDF (ReportLab)
```

* **Model:** Vision Transformer (ViT-B/16) by default. Also available: CLA-UNet (attention U-Net encoder-decoder with a classification head), a CNN-Transformer hybrid (ResNet-34 + ViT encoder)
  and a Vision Transformer (ViT-B/16), defined in `backend/ml/models.py`. `ml/train_deep.py` trains all three on your dataset with leak-safe
  train/validation/test splits, picks the best by validation accuracy, evaluates it once on the test photos, and exports
  `models/model_cnn.onnx` + `models/metrics_deep.json` (with confusion matrix). The app then uses that model automatically and shows its name,
  score and confusion matrix. **These were written but not run in the build environment (no PyTorch there), so no trained weights are included.**
* **Fallback:** until you train them, the app uses the Random Forest in `model_classical.joblib` (trained and tested here). It also powers the
  "unfamiliar image" check in both modes.
* **Not fabricated:** every result comes from the uploaded image. Poor-quality or unfamiliar images are rejected with a warning;
  predictions under 60% model score are reported as inconclusive; severity is never graded.
* **Annotated image:** outlines areas whose *colour* matches the finding (wax-yellow, red, white). It is colour segmentation, **not** a model attention map.
* **Privacy:** analyses live in a private temp folder for one hour. Images and patient details go to the SQLite history only
  when the user ticks the consent box and clicks *Save to history*. History items can be deleted.
* **Optional multimodal notes:** with `ANTHROPIC_API_KEY` set, a checkbox appears to add preliminary visual observations from a
  general-purpose multimodal model (the image is sent to that service). Clearly labelled as unvalidated. *Not tested in the build environment (no network).*

## Train the deep models

```bash
pip install torch torchvision onnx onnxruntime            # GPU strongly recommended; needs internet for pretrained weights
cd backend
python ml/train_deep.py --data /path/to/folder_containing_Otoscopic_Data --epochs 15
python app.py
```
By default only the Vision Transformer (ViT-B/16) is trained; add `--models vit claunet hybrid` to compare all three. Check the printed held-out numbers before trusting the result. "CLA-UNet" is implemented as an
attention U-Net classifier; the dataset has no segmentation masks, so it is trained on class labels only.

## Read this before trusting any number

* The dataset holds **3,000 images but only ~375 distinct source photos**: each photo appears ~6 times as flips/rotations/colour shifts.
  A normal random split scores 100% because near-copies land in both train and test. `ml/common.py` groups the copies so splits are leak-safe.
* Honest estimates on unseen photos: **~92% group cross-validation** (use this), 99% on one held-out group split (probably optimistic).
* The data looks like it comes from different devices/settings per class, so the model may partly learn the *device/lighting*, not only the pathology.
  **It has not been clinically validated** and may do much worse on your own otoscope.
* Only 5 categories are recognised. The other 18 conditions in your brief (otitis externa, otomycosis, perforation, cholesteatoma, foreign body, polyps, …)
  are **not assessed**, and the app and report say so. Add labelled data for them and retrain to extend the scope.
* "Model score" is the classifier's vote share, not a calibrated or validated probability (measured calibration error on held-out data ≈ 0.20).

## Preprocessing (`backend/preprocessing/`)

| File | What it does |
|---|---|
| `loader.py` | Validates the real file format, extracts images from PDFs, fixes EXIF orientation, converts to RGB, caps the size (1600 px), re-encodes as JPEG (strips metadata) |
| `quality.py` | Sharpness, brightness, glare and illuminated-field checks; unusable images get a warning instead of a prediction |
| `transforms.py` | Centre-crop to a square and resize to 224 x 224 (the model input); ImageNet normalisation for the deep models |
| `pipeline.py` | Runs the steps and records them; the result screen shows a **Preprocessed** view (exactly what the model sees) and the step list, and the PDF lists the steps |

No contrast enhancement or denoising is applied to the model input: the models were trained without it, and changing the input would hurt accuracy.
If you want it, add it in `transforms.py` and retrain.

## Features checklist

Upload (drag-and-drop, multiple files, remove/replace) · PDF image extraction · camera (permission, live preview, device picker, retake/use) ·
right/left ear per image · image-quality warnings · eardrum-visibility estimate · alternatives · simple-language vs clinical text ·
annotated regions · right-vs-left comparison · PDF report (patient info, images, results, interpretation, conclusion, disclaimer) ·
view / download / print · history with delete · compare with previous exam (same Patient ID).

## Before real-world use

Add authentication and audit logging, serve over HTTPS (`gunicorn -w 2 app:app` behind a reverse proxy), encrypt storage, and move history to PostgreSQL
(`backend/store.py` is the only file that touches the database – swap its SQLite calls, e.g. with SQLAlchemy). Obtain clinical validation and the regulatory
clearance your jurisdiction requires before any clinical use.

## Layout

```
backend/  app.py (API) · preprocessing/ (loader · quality · transforms · pipeline) · pipeline.py (analysis) · features.py · calibration.py · knowledge.py (clinical text) · report.py (PDF) · store.py
          ml/ common.py · models.py · train_deep.py · train_classical.py     models/ model_classical.joblib · metrics.json
frontend/ index.html · app.jsx · styles.css
```
