# Radcom Encrypted Traffic – Inference Service (Docker + UI + REST/OpenAPI)

This repo provides:
- **FastAPI inference service** with OpenAPI docs
- **Streamlit UI** to upload validation CSV and download predictions
- **XGBoost models** for both app and att tasks

> Competition submission rule says "code without models".  
> This repo supports that by keeping `./models/` **out of git** (you can delete it before submitting).
> The container loads pre-trained models from the `./models/` folder.

---

## Model Training

Models are trained using Jupyter notebooks:
- **App model**: `app_clasification.ipynb` → generates `models/app_model.joblib` and `models/label_encoder.joblib`
- **Att model**: `att_clasificatio.ipynb` → generates `models/att_model.joblib` and `models/label_encoder_att.joblib`

Both models use **XGBoost** with feature engineering:
- **App model**: Uses selected features + engineered features (variance, ratios)
- **Att model**: Uses selected features + engineered features (variance, ratios)

### Required model files:
- `models/app_model.joblib` - XGBoost model for app classification
- `models/label_encoder.joblib` - Label encoder for app model
- `models/att_model.joblib` - XGBoost model for att classification
- `models/label_encoder_att.joblib` - Label encoder for att model

## Quickstart (local)

### 1) Ensure models are in place
Make sure all model files are in the `models/` directory (see "Model Training" above).

### 2) Run Docker (API + UI)
```bash
docker compose up --build
```

- UI: http://localhost:8501
- API docs (OpenAPI): http://localhost:8000/docs
- Health: http://localhost:8000/health

### 3) Create submission CSV
Use the UI to upload the provided `*_val_without_labels.csv`.  
Download `validation_with_prediction.csv` (includes a `prediction` column).

---

## Architecture

### Models
- **App model**: XGBoost classifier with feature selection and engineering
- **Att model**: XGBoost classifier with feature selection and engineering
- Both models are fast and efficient for inference

### Features
- **App model features**: Selected from Random Forest importance + engineered features (variance, ratios)
- **Att model features**: Selected from RFE + engineered features (variance, ratios)
- Feature engineering happens at inference time in `prepare_app_features()` and `prepare_att_features()`

### API
- FastAPI service with `/predict_file` endpoint
- Supports both `app` and `att` tasks
- Models are loaded at startup from `models/` directory
- Health check endpoint at `/health` shows loaded models status

## Notes on scalability / inference efficiency

- Both models use **XGBoost** which is fast and efficient for inference
- Feature engineering is done on-the-fly during prediction
- API uses single worker by default. For production, consider increasing workers or using async job queues for very large files

---

## What to submit
- Source code only (this repo)
- The predicted validation CSV per track with a `prediction` column.

Do **not** upload the dataset to public repos.
