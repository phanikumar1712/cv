# Computer Vision Injury Detection + Hospital Pre-Briefing System

A final-year B.Tech prototype that classifies injury/wound images with a
MobileNetV2 transfer-learning model, lets an emergency responder confirm
patient details and severity, and pushes a **hospital pre-briefing** to a
hospital dashboard via Firebase Cloud Messaging (with a zero-setup local mock
mode for development).

> **Prototype only. AI classification is not a medical diagnosis. Clinical
> decisions must be made by qualified healthcare professionals.** The model
> performs *injury-image classification only*; severity is entered and
> confirmed by the human responder — it is never inferred from model confidence.

## 1. Project Overview

End-to-end flow:

```
Responder ──uploads injury image──> React Frontend
        ──POST /api/classify-injury──> FastAPI Backend
        ──> MobileNetV2 Transfer-Learning Model
        ──> Injury Type + Confidence (AI-assisted hint)
Responder accepts case ──enters patient info + confirms severity──
        ──POST /api/prebrief──> Firebase Cloud Messaging
        ──> Hospital Dashboard (incoming patient notification)
```

## 2. Architecture

```mermaid
flowchart TD
    subgraph Frontend [React + Vite + Tailwind]
        R[Responder Page<br/>upload → result → patient form]
        H[Hospital Dashboard<br/>/hospital]
    end
    subgraph Backend [FastAPI]
        A1[POST /api/classify-injury]
        A2[POST /api/prebrief]
        A3[GET /api/health]
        A4[GET /api/mock-cases]
    end
    M[(MobileNetV2 model<br/>models/best_model.keras)]
    F[Firebase Cloud Messaging<br/>topic: hospital-alerts]
    K[In-memory mock store<br/>when Firebase disabled]

    R -->|multipart image| A1 --> M
    R -->|JSON pre-brief| A2
    A2 -->|FIREBASE_ENABLED=true| F --> H
    A2 -->|FIREBASE_ENABLED=false| K -->|polling| H
```

## 3. Folder Structure

```
injury-detection-system/
├── backend/                  FastAPI service
│   ├── app/
│   │   ├── api/routes.py     /api/health, /api/classify-injury, /api/prebrief
│   │   ├── schemas/          pydantic request/response models
│   │   ├── services/         model_service.py, notification_service.py
│   │   ├── core/config.py    env-driven settings (pydantic-settings)
│   │   ├── utils/image_utils.py
│   │   └── main.py
│   ├── tests/                pytest + TestClient suite
│   ├── requirements.txt
│   └── .env.example
├── ml/                       training pipeline (no web code)
│   ├── train.py  evaluate.py  predict.py  dataset.py  utils.py
├── models/                   best_model.keras, class_names.json, metrics.json (generated)
├── data/
│   └── raw/<ClassName>/*.jpg   <- YOU place the Kaggle dataset here
├── frontend/                 React + Vite + Tailwind app
│   └── src/{components,pages,services}
├── scripts/                  check_dataset.py, check_model.py
└── README.md
```

## 4. Dataset Setup

Primary dataset — **"Collected and Categorized Wound Images Dataset"**:
https://www.kaggle.com/datasets/ibrahimfateen/wound-classification

The dataset is **not** downloaded automatically (no Kaggle credentials in this
repo, and datasets are never committed). Download it yourself, then arrange
one folder per class under `data/raw/`:

```
data/raw/
├── Abrasion/*.jpg
├── Bruise/*.jpg
├── Cut/*.jpg
└── ...
```

Class names are **discovered dynamically from folder names** — nothing is
hard-coded. If the zip has an extra nesting level, move the folders that
directly contain images up to `data/raw/` level. Then verify:

```bash
python scripts/check_dataset.py
```

Details: [`data/README.md`](data/README.md) · ML specifics: [`ml/README.md`](ml/README.md)

## 5. Python Environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
```

## 6. Training the Model

```bash
python scripts/check_dataset.py  # verify layout + counts + corrupt files
python ml/train.py               # two-stage transfer learning
```

What `train.py` does: discovers classes → filters corrupt images (PIL verify)
→ stratified 70/15/15 split → MobileNetV2 (ImageNet, no top) + GAP + Dropout +
Dense softmax → trains the frozen-base head (Adam 1e-3) → fine-tunes the last
block (Adam 1e-5) → saves `models/best_model.keras`, `class_names.json`,
`metrics.json`. Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau.
Augmentation is mild and realistic (flip, small rotation/zoom) and lives
*inside* the model graph, together with the MobileNetV2 `[-1,1]` rescaling, so
train/serve preprocessing can never skew.

## 7. Evaluating the Model

```bash
python ml/evaluate.py
```

Computes accuracy, precision/recall/F1 (**macro and weighted**), a per-class
report and the confusion matrix; updates `models/metrics.json` and saves
`models/confusion_matrix.png`. Nothing is invented — all numbers come from the
held-out test split.

## 8. Single-Image Prediction (sanity check)

```bash
python ml/predict.py data/raw/<SomeClass>/some_image.jpg
# -> {"injury_type": "...", "confidence": 0.XX}
```

## 9. Running FastAPI

```bash
cd backend
cp .env.example .env            # defaults work out of the box (Firebase off)
../.venv/bin/python -m uvicorn app.main:app --reload
```

- Swagger UI: http://localhost:8000/docs (all endpoints documented with examples)
- The API starts even without a trained model — `/api/classify-injury` then
  returns 503 until `models/best_model.keras` exists.

## 10. Running React

```bash
cd frontend
cp .env.example .env            # VITE_API_URL=http://localhost:8000
npm install
npm run dev                     # http://localhost:5173
```

## 11. Firebase Configuration

Notifications support two modes via `backend/.env`:

**Mock mode (default, zero setup):** `FIREBASE_ENABLED=false`. The payload is
logged and stored in memory; the hospital dashboard polls `GET /api/mock-cases`
every 5 s. The complete demo works locally without any Firebase project.

**Real FCM:** `FIREBASE_ENABLED=true`, `FIREBASE_CREDENTIALS_PATH=/safe/path/service-account.json`
(git-ignored — never commit it), optional `FIREBASE_PROJECT_ID`,
`HOSPITAL_FCM_TOPIC=hospital-alerts`. The hospital alert carries:

- Notification: title `Incoming Patient`, body `{injury_type} | Severity: {severity} | ETA: {eta_minutes} min`
- Data: `patient_id`, `injury_type`, `severity`, `eta_minutes`

Optional frontend client config (`VITE_FIREBASE_*` in `frontend/.env`) lets the
dashboard receive foreground FCM messages; without it the dashboard uses local
polling. The frontend never contains Firebase *Admin* credentials.
`notification_service.send_prebrief_notification()` is the single integration
point if a separate dispatch implementation (e.g. another team member's) is
dropped in.

## 12. API Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET  | `/api/health` | liveness probe → `{"status": "ok"}` |
| POST | `/api/classify-injury` | multipart `file` → `{injury_type, confidence}` |
| POST | `/api/prebrief` | responder-confirmed case → FCM/mock notification |
| GET  | `/api/mock-cases` | mock-mode case feed for the dashboard |
| DELETE | `/api/mock-cases` | clear mock feed (demo helper) |

Example prebrief request:

```json
{
  "patient_id": "P1001", "patient_name": "Demo Patient", "age": 27,
  "blood_group": "O+", "injury_type": "laceration", "confidence": 0.89,
  "severity": "high", "condition": "conscious",
  "location": "Visakhapatnam", "eta_minutes": 18, "responder_id": "R12"
}
```

## 13. Complete Demo Flow

1. Start the backend (`uvicorn app.main:app --reload`) and frontend (`npm run dev`).
2. Open http://localhost:5173 — Responder page.
3. Upload a dataset injury image → **Analyze Injury**.
4. Backend runs MobileNetV2 → shows *Detected Injury (AI-assisted)* + confidence.
5. **Continue** → fill patient info; **you choose the severity** (the model never sets it).
6. **Accept & Send to Hospital** → `POST /api/prebrief`.
7. Open http://localhost:5173/hospital — the case appears (mock mode polls;
   Firebase mode receives a push).
8. Click **View Case** for the full pre-brief.

## 14. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `classify-injury` returns 503 | Model not trained / not at `models/best_model.keras` — run `python ml/train.py` |
| `Expected >= 2 class folders` | Dataset not under `data/raw/<Class>/` — see `data/README.md` |
| Frontend shows network errors | Backend not on :8000 or CORS — set `VITE_API_URL`, restart both |
| Dashboard shows nothing | Submit a case first; mock mode polls every 5 s |
| `413 File too large` | Raise `MAX_UPLOAD_MB` in `backend/.env` (default 8) |
| Firebase init error | `FIREBASE_ENABLED=true` without valid `FIREBASE_CREDENTIALS_PATH` |

## 15. Limitations

- Prototype for a college demo — **not** a clinically certified medical system.
- Image classification only: no wound segmentation, depth or bleeding estimation.
- Severity is a human-entered triage field, not a model output.
- The mock case store is in-memory (not persistent, single-process).
- FCM topic delivery depends on a real Firebase project + network.
- Datasets are small and class-imbalanced; confidence values can be overconfident.

## 16. Future Improvements

- Fine-tune on more wound datasets; calibration (temperature scaling) before showing confidence.
- Severity-assist features (segmentation, burn-area %) — still decision *support*, never autonomous triage.
- Persistent case store (PostgreSQL) + responder authentication.
- Firestore/Realtime DB for the dashboard instead of polling.
- Dockerized deployment; monitoring; audit logging.

## 17. Running the Tests

```bash
cd backend
../.venv/bin/python -m pytest     # 18 tests: health, classify (valid/invalid/oversize), prebrief, mock FCM
```
