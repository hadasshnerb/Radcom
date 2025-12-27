from __future__ import annotations

import io
import os
from typing import Literal

import pandas as pd
import joblib
from fastapi import FastAPI, File, UploadFile, HTTPException

from radcom_ml.features import APP_TASK, ATT_TASK

app = FastAPI(title="Radcom Encrypted Traffic Inference", version="2.0.0 (XGBoost)")

_models = {}
_label_encoder = None  # For app model
_label_encoder_att = None  # For att model
_missing = []

# Selected features for the new app model (from notebook)
APP_SELECTED_FEATURES = [
    'Source_port', 'Timestamp', 'FIN_count', 'RST_count',
    'max_bwd_inter_arrival_time', 'first_packet_sizes_4',
    'first_packet_sizes_5', 'first_packet_sizes_6',
    'first_packet_sizes_7', 'first_packet_sizes_8',
    'first_packet_sizes_9', 'first_packet_sizes_10',
    'mean_packet_size', 'bandwidth_1', 'first_packet_sizes_19',
    'mean_delta_byte', 'min_fwd_packet', 'min_packet_size',
    'first_packet_sizes_1', 'first_packet_sizes_3'
]

# Selected features for the att model (from att_clasificatio.ipynb)
ATT_SELECTED_FEATURES = [
    'Source_port', 'Timestamp', 'min_fwd_packet', 'FIN_count', 'RST_count',
    'min_fwd_inter_arrival_time', 'mean_fwd_inter_arrival_time',
    'first_packet_sizes_2', 'first_packet_sizes_3', 'first_packet_sizes_6',
    'first_packet_sizes_7', 'first_packet_sizes_9', 'first_packet_sizes_10',
    'first_packet_sizes_12', 'first_packet_sizes_14',
    'first_packet_sizes_15', 'first_packet_sizes_21',
    'first_packet_sizes_22', 'STD_delta_byte', 'bandwidth_1'
]


def prepare_app_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare features for the new app model.
    Selects required features and creates engineered features.
    """
    # Check for missing features
    missing_features = [f for f in APP_SELECTED_FEATURES if f not in df.columns]
    if missing_features:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required features for app model: {missing_features}"
        )
    
    # Select base features
    X = df[APP_SELECTED_FEATURES].copy()
    
    # Create engineered features
    X['ratio_fwd_bwd_packet_size'] = X['mean_packet_size'] / (X['mean_delta_byte'] + 1e-5)
    
    first_packet_cols = [f'first_packet_sizes_{i}' for i in range(0, 20) if f'first_packet_sizes_{i}' in X.columns]
    if first_packet_cols:
        X['variance_of_first_packets'] = X[first_packet_cols].var(axis=1)
        X['max_min_diff_packet_size'] = X[first_packet_cols].max(axis=1) - X[first_packet_cols].min(axis=1)
    else:
        # If no first_packet_sizes columns, set to 0
        X['variance_of_first_packets'] = 0.0
        X['max_min_diff_packet_size'] = 0.0
    
    return X


def prepare_att_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare features for the att model.
    Uses the features that the actual trained model expects.
    Based on the model's feature_names_in_ attribute.
    """
    # Features the att model was actually trained with (from model.feature_names_in_)
    required_base_features = [
        'min_fwd_inter_arrival_time', 'STD_packet_size', 'bwd_packets_amount',
        'ACK_count', 'mean_packet_size', 'Source_port', 'first_packet_sizes_6',
        'fwd_packets_amount', 'first_packet_sizes_21', 'max_fwd_inter_arrival_time',
        'min_packet_size', 'mean_delta_byte', 'bandwidth_1', 'STD_delta_byte',
        'max_bwd_inter_arrival_time', 'first_packet_sizes_7', 'first_packet_sizes_10',
        'mean_fwd_inter_arrival_time', 'FIN_count', 'max_fwd_packet',
        'min_fwd_packet', 'first_packet_sizes_1', 'first_packet_sizes_2',
        'first_packet_sizes_3', 'first_packet_sizes_4', 'first_packet_sizes_5',
        'first_packet_sizes_9', 'first_packet_sizes_12', 'first_packet_sizes_14'
    ]
    
    # Create max_fwd_packet if it doesn't exist (from notebook)
    # Handle case where column might have trailing space: "max_fwd_packet "
    df = df.copy()
    if 'max_fwd_packet ' in df.columns:
        # Rename column with trailing space to remove it
        df = df.rename(columns={'max_fwd_packet ': 'max_fwd_packet'})
    
    if 'max_fwd_packet' not in df.columns:
        fwd_packet_cols = [col for col in df.columns if 'fwd_packet' in col.lower()]
        if fwd_packet_cols:
            df['max_fwd_packet'] = df[fwd_packet_cols].max(axis=1)
        else:
            df['max_fwd_packet'] = 0.0
    
    # Check for missing base features (excluding max_fwd_packet which we just created)
    missing_features = [f for f in required_base_features if f not in df.columns and f != 'max_fwd_packet']
    if missing_features:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required features for att model: {missing_features}"
        )
    
    # Start with base features
    X = df[required_base_features].copy()
    
    # Create engineered features that the model expects
    first_packet_cols = [
        col for col in df.columns if col.startswith("first_packet_sizes_")
    ]
    
    if first_packet_cols:
        X['variance_of_first_packets'] = df[first_packet_cols].var(axis=1)
        X['max_min_diff_packet_size'] = (
            df[first_packet_cols].max(axis=1) -
            df[first_packet_cols].min(axis=1)
        )
        # Additional engineered features from the model
        X['variance_first_packets'] = df[first_packet_cols].var(axis=1)  # Duplicate name in model
        X['max_min_diff_packets'] = (
            df[first_packet_cols].max(axis=1) -
            df[first_packet_cols].min(axis=1)
        )
    else:
        X['variance_of_first_packets'] = 0.0
        X['max_min_diff_packet_size'] = 0.0
        X['variance_first_packets'] = 0.0
        X['max_min_diff_packets'] = 0.0
    
    # Ratio features
    if 'mean_packet_size' in X.columns and 'mean_delta_byte' in X.columns:
        X['fwd_bwd_ratio'] = X['mean_packet_size'] / (X['mean_delta_byte'] + 1e-5)
    else:
        X['fwd_bwd_ratio'] = 0.0
    
    if 'ACK_count' in X.columns and 'FIN_count' in X.columns:
        # Check if RST_count exists
        if 'RST_count' in df.columns:
            X['ack_fin_rst_sum'] = X['ACK_count'] + X['FIN_count'] + df['RST_count']
        else:
            X['ack_fin_rst_sum'] = X['ACK_count'] + X['FIN_count']
    else:
        X['ack_fin_rst_sum'] = 0.0
    
    if 'STD_delta_byte' in X.columns and 'bandwidth_1' in X.columns:
        X['ratio_std_delta_bandwidth'] = X['STD_delta_byte'] / (X['bandwidth_1'] + 1e-5)
    else:
        X['ratio_std_delta_bandwidth'] = 0.0
    
    # Ensure all features are in the correct order as expected by the model
    expected_features = [
        'min_fwd_inter_arrival_time', 'STD_packet_size', 'bwd_packets_amount',
        'ACK_count', 'mean_packet_size', 'Source_port', 'first_packet_sizes_6',
        'fwd_packets_amount', 'first_packet_sizes_21', 'max_fwd_inter_arrival_time',
        'min_packet_size', 'mean_delta_byte', 'bandwidth_1', 'STD_delta_byte',
        'max_bwd_inter_arrival_time', 'first_packet_sizes_7', 'first_packet_sizes_10',
        'mean_fwd_inter_arrival_time', 'FIN_count', 'max_fwd_packet',
        'min_fwd_packet', 'first_packet_sizes_1', 'first_packet_sizes_2',
        'first_packet_sizes_3', 'first_packet_sizes_4', 'first_packet_sizes_5',
        'first_packet_sizes_9', 'first_packet_sizes_12', 'first_packet_sizes_14',
        'variance_of_first_packets', 'max_min_diff_packet_size',
        'variance_first_packets', 'max_min_diff_packets',
        'fwd_bwd_ratio', 'ack_fin_rst_sum', 'ratio_std_delta_bandwidth'
    ]
    
    # Reorder columns to match model expectations
    X = X[[col for col in expected_features if col in X.columns]]
    
    return X


@app.on_event("startup")
def _startup():
    """
    Load models:
    - app: Load from joblib files (models/app_model.joblib + models/label_encoder.joblib)
    - att: Load from joblib files (models/att_model.joblib + models/label_encoder_att.joblib)
    """
    base_dir = os.path.dirname(os.path.dirname(__file__))  # Go up from app/ to project root
    
    # Load app model from joblib
    app_model_path = os.path.join(base_dir, "models", "app_model.joblib")
    label_encoder_path = os.path.join(base_dir, "models", "label_encoder.joblib")
    # If not found, try relative to current working directory
    if not os.path.exists(app_model_path):
        app_model_path = os.path.join("models", "app_model.joblib")
    if not os.path.exists(label_encoder_path):
        label_encoder_path = os.path.join("models", "label_encoder.joblib")
    
    if os.path.exists(app_model_path) and os.path.exists(label_encoder_path):
        try:
            _models["app"] = joblib.load(app_model_path)
            global _label_encoder
            _label_encoder = joblib.load(label_encoder_path)
            print(f"[Startup] Loaded app model from {app_model_path}")
            print(f"[Startup] Loaded app label encoder from {label_encoder_path}")
        except Exception as e:
            print(f"[Startup] Error loading app model: {e}")
            _missing.append(f"app_model.joblib or label_encoder.joblib: {e}")
    else:
        _missing.append(f"app_model.joblib (path: {app_model_path})")
        _missing.append(f"label_encoder.joblib (path: {label_encoder_path})")
    
    # Load att model from joblib
    att_model_path = os.path.join(base_dir, "models", "att_model.joblib")
    label_encoder_att_path = os.path.join(base_dir, "models", "label_encoder_att.joblib")
    # If not found, try relative to current working directory
    if not os.path.exists(att_model_path):
        att_model_path = os.path.join("models", "att_model.joblib")
    if not os.path.exists(label_encoder_att_path):
        label_encoder_att_path = os.path.join("models", "label_encoder_att.joblib")
    
    if os.path.exists(att_model_path) and os.path.exists(label_encoder_att_path):
        try:
            _models["att"] = joblib.load(att_model_path)
            global _label_encoder_att
            _label_encoder_att = joblib.load(label_encoder_att_path)
            print(f"[Startup] Loaded att model from {att_model_path}")
            print(f"[Startup] Loaded att label encoder from {label_encoder_att_path}")
        except Exception as e:
            print(f"[Startup] Error loading att model: {e}")
            _missing.append(f"att_model.joblib or label_encoder_att.joblib: {e}")
    else:
        _missing.append(f"att_model.joblib (path: {att_model_path})")
        _missing.append(f"label_encoder_att.joblib (path: {label_encoder_att_path})")


@app.get("/health")
def health():
    return {"ok": (len(_missing) == 0), "missing": _missing, "loaded": list(_models.keys())}


@app.post("/predict_file")
async def predict_file(task: Literal["app", "att"], file: UploadFile = File(...)):
    import time
    
    if task not in _models:
        raise HTTPException(status_code=503, detail=f"Model for task={task} not loaded. Check /health")

    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    
    print(f"[Predict] Starting prediction for task='{task}', rows={len(df)}")

    spec = APP_TASK if task == "app" else ATT_TASK
    if spec.label_col in df.columns:
        df = df.drop(columns=[spec.label_col])

    start_time = time.time()
    
    # Both app and att now use XGBoost with similar logic
    if task == "app":
        # Prepare features for the app model
        print(f"[Predict] Preparing features for app model...")
        X = prepare_app_features(df)
        
        # Predict using XGBoost model
        print(f"[Predict] Running XGBoost prediction...")
        pred_encoded = _models["app"].predict(X)
        
        # Decode predictions using label encoder
        if _label_encoder is None:
            raise HTTPException(status_code=503, detail="Label encoder not loaded. Check /health")
        
        # Handle case where model classes don't match label encoder
        # The model might have been trained with more classes than the encoder
        import numpy as np
        pred_encoded = np.asarray(pred_encoded)
        le_classes = _label_encoder.classes_
        
        # Warn if label encoder has attribution classes (should have app classes)
        if len(le_classes) > 0 and le_classes[0] in ['VOD', 'file download', 'real_time_audio']:
            print(f"[WARNING] App label encoder has attribution classes: {le_classes}. This might be wrong!")
        
        # Clamp predictions to valid range for label encoder
        pred_clamped = np.clip(pred_encoded, 0, len(le_classes) - 1)
        pred = _label_encoder.inverse_transform(pred_clamped).tolist()
    else:
        # Prepare features for the att model
        print(f"[Predict] Preparing features for att model...")
        X = prepare_att_features(df)
        
        # Predict using XGBoost model
        print(f"[Predict] Running XGBoost prediction...")
        pred_encoded = _models["att"].predict(X)
        
        # Decode predictions using label encoder
        if _label_encoder_att is None:
            raise HTTPException(status_code=503, detail="Att label encoder not loaded. Check /health")
        pred = _label_encoder_att.inverse_transform(pred_encoded).tolist()
    
    elapsed = time.time() - start_time
    print(f"[Predict] Prediction completed in {elapsed:.2f}s ({elapsed/len(df)*1000:.2f}ms per row)")
    
    out = df.copy()
    out[spec.prediction_col] = pred

    buf = io.StringIO()
    out.to_csv(buf, index=False)
    return {"task": task, "rows": int(len(out)), "csv": buf.getvalue(), "prediction_col": spec.prediction_col}
