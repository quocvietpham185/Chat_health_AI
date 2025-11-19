# app/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path
import logging
from typing import Optional, Any
import json
import xgboost as xgb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("medical_triage_api")

app = FastAPI(title="Medical Triage API")

# ==== Paths (adjust if your project layout differs) ====
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = (BASE_DIR / ".." / "models" / "results").resolve()         # PhoBERT files expected here
EHR_ORIG_PKL = (BASE_DIR / ".." / "models" / "xgboost_ehr_model.pkl").resolve()
CONVERTED_DIR = (BASE_DIR / ".." / "models" / "converted").resolve()   # convert_ehr_model.py output
# possible preprocessor filenames (try several)
PREPROCESSOR_CANDIDATES = [
    BASE_DIR / ".." / "models" / "ehr_preprocessor.pkl",
    BASE_DIR / ".." / "models" / "ehr_preprocessor.joblib",
    CONVERTED_DIR / "ehr_preprocessor.joblib",
    CONVERTED_DIR / "ehr_preprocessor.pkl",
    BASE_DIR / ".." / "models" / "converted" / "ehr_preprocessor.joblib",
]

# Globals
tokenizer: Optional[AutoTokenizer] = None
phobert: Optional[AutoModelForSequenceClassification] = None
ehr_model: Optional[Any] = None   # can be sklearn pipeline, wrapper, or estimator with predict_proba
preprocessor: Optional[Any] = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Pydantic models
class ChatInput(BaseModel):
    text: str

class FullInput(BaseModel):
    text: str
    age: int
    gender: str
    bhyt: int
    # default empty strings so missing in request won't break transform
    past_medical_history: Optional[str] = ""
    final_diagnosis: Optional[str] = ""

label_map = {0: "nhẹ", 1: "trung bình", 2: "nặng"}

# ===== Utility fallback preprocessing (very naive) =====
def simple_ehr_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df2 = pd.DataFrame()
    df2["age"] = pd.to_numeric(df.get("age", 0)).astype(int)
    df2["bhyt"] = pd.to_numeric(df.get("bhyt", 0)).astype(int)
    # gender mapping
    df2["gender"] = df.get("gender", "nam").map({"nam": 0, "nu": 1}).fillna(0).astype(int) \
        if hasattr(df.get("gender"), "map") else df.get("gender").map({"nam": 0, "nu": 1}).fillna(0).astype(int)
    # text-derived naive features
    df2["past_hist_len"] = df.get("past_medical_history", "").fillna("").apply(lambda x: len(str(x)))
    df2["diag_len"] = df.get("final_diagnosis", "").fillna("").apply(lambda x: len(str(x)))
    return df2

# ===== Helper: wrapper to use XGBoost native saved model like sklearn.predict_proba =====
class XGBBoosterWrapper:
    def __init__(self, booster: xgb.Booster):
        self.booster = booster

    def predict_proba(self, X):
        # X should be 2D array-like
        dmat = xgb.DMatrix(X)
        raw = self.booster.predict(dmat)
        arr = np.array(raw)
        if arr.ndim == 1:
            # binary classification -> return [[1-p, p], ...]
            probs = np.vstack([1 - arr, arr]).T
        else:
            probs = arr
        return probs

# ===== Startup: load models =====
@app.on_event("startup")
def load_models():
    global tokenizer, phobert, ehr_model, preprocessor, device

    # ---- Load PhoBERT tokenizer + model (local files preferred) ----
    try:
        if MODEL_DIR.exists():
            logger.info("Loading PhoBERT from local folder: %s", MODEL_DIR)
            tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
            phobert = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), local_files_only=True)
        else:
            # fallback: try to download tokenizer + model from HF (only if env has internet)
            logger.warning("Local PhoBERT folder not found (%s). Attempting to download vinai/phobert-base.", MODEL_DIR)
            tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base")
            phobert = AutoModelForSequenceClassification.from_pretrained("vinai/phobert-base")
            # save them locally for next runs
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            tokenizer.save_pretrained(str(MODEL_DIR))
            phobert.save_pretrained(str(MODEL_DIR))
        phobert.to(device)
        phobert.eval()
        logger.info("PhoBERT loaded (device=%s)", device)
    except Exception as e:
        logger.exception("Failed to load PhoBERT: %s", e)
        # re-raise to prevent serving if you want strict behavior; otherwise keep running but raise on request
        raise RuntimeError(f"PhoBERT load failed: {e}")

    # ---- Load EHR classifier: try converted XGBoost native first, then joblib ----
    try:
        # try XGBoost native JSON model
        xgb_json = CONVERTED_DIR / "ehr_classifier.json"
        xgb_joblib = CONVERTED_DIR / "ehr_classifier.joblib"
        orig_pkl = EHR_ORIG_PKL

        if xgb_json.exists():
            logger.info("Loading XGBoost booster from %s", xgb_json)
            booster = xgb.Booster()
            booster.load_model(str(xgb_json))
            ehr_model = XGBBoosterWrapper(booster)
            logger.info("Loaded XGBoost booster wrapper")
        elif xgb_joblib.exists():
            logger.info("Loading classifier joblib from %s", xgb_joblib)
            ehr_model = joblib.load(str(xgb_joblib))
            logger.info("Loaded classifier (joblib)")
        elif orig_pkl.exists():
            logger.info("Attempting to load original EHR artifact %s (joblib)", orig_pkl)
            try:
                ehr_model = joblib.load(str(orig_pkl))
                logger.info("Loaded EHR model from original pickle")
            except Exception as e:
                logger.exception("Failed to load original pickle; please run convert_ehr_model.py to produce safe artifacts: %s", e)
                ehr_model = None
        else:
            logger.warning("No EHR classifier artifact found in converted/original locations")
            ehr_model = None
    except Exception as e:
        logger.exception("Unexpected error while loading EHR classifier: %s", e)
        ehr_model = None

    # ---- Load preprocessor if available (try multiple candidate names) ----
    preprocessor = None
    for candidate in PREPROCESSOR_CANDIDATES:
        try:
            if candidate.exists():
                logger.info("Attempting to load preprocessor from %s", candidate)
                preprocessor = joblib.load(str(candidate))
                logger.info("Loaded preprocessor from %s", candidate)
                break
        except Exception as e:
            logger.exception("Failed to load preprocessor candidate %s: %s", candidate, e)
            preprocessor = None
    if preprocessor is None:
        logger.warning("No usable preprocessor loaded. The API will use a simple fallback preprocessing which may not match training preprocessing.")

# ===== Inference helpers =====
def get_phobert_probs(text: str) -> np.ndarray:
    if tokenizer is None or phobert is None:
        raise HTTPException(status_code=500, detail="PhoBERT model/tokenizer not loaded")
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = phobert(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0].detach().cpu().numpy()
    return probs

def _extract_expected_cols_from_preprocessor(preproc) -> list:
    """
    Try to extract expected column names from a ColumnTransformer inside a Pipeline or direct ColumnTransformer.
    Returns list of column names (strings).
    """
    expected = []
    try:
        from sklearn.compose import ColumnTransformer
        ct = None
        if hasattr(preproc, "transformers_"):
            ct = preproc
        elif hasattr(preproc, "steps"):
            for name, step in preproc.steps:
                if isinstance(step, ColumnTransformer):
                    ct = step
                    break
        if ct is not None:
            for name, transformer, cols in ct.transformers_:
                if cols is None:
                    continue
                # cols can be Index, list, slice, etc.
                if hasattr(cols, "__iter__") and not isinstance(cols, (str, bytes)):
                    for c in cols:
                        expected.append(str(c))
                else:
                    expected.append(str(cols))
    except Exception:
        logger.debug("Could not extract ColumnTransformer expected cols via transformers_, will try feature_names_in_")
        if hasattr(preproc, "feature_names_in_"):
            expected = [str(c) for c in preproc.feature_names_in_]
    # dedupe preserve order
    return list(dict.fromkeys(expected))

def get_ehr_probs_from_row(row: pd.DataFrame) -> np.ndarray:
    """
    Robust wrapper to produce probabilities for EHR input row (DataFrame with 1 row).
    - aligns/makes missing columns
    - handles None/NaN
    - uses preprocessor & ehr_model loaded at startup
    """
    global preprocessor, ehr_model

    if ehr_model is None:
        raise HTTPException(status_code=500, detail="EHR classifier not available on server. Please check model artifacts.")

    # Ensure we have a DataFrame with columns as strings
    if not isinstance(row, pd.DataFrame):
        raise ValueError("row must be a pandas DataFrame")
    # ensure columns are strings
    row.columns = [str(c) for c in row.columns]

    # If no preprocessor, use fallback
    if preprocessor is None:
        logger.warning("Using simple fallback preprocessor (may not match training pipeline)")
        X = simple_ehr_preprocess(row)
        probs = ehr_model.predict_proba(X)[0]
        return probs

    # 1) determine expected columns
    expected_cols = _extract_expected_cols_from_preprocessor(preprocessor)
    if not expected_cols and hasattr(preprocessor, "feature_names_in_"):
        expected_cols = [str(c) for c in preprocessor.feature_names_in_]

    # 2) Add missing columns with safe defaults
    missing = [c for c in expected_cols if c not in row.columns]
    if missing:
        logger.info("Adding missing columns with safe defaults: %s", missing)
        for col in missing:
            lname = col.lower()
            if "age" in lname or col == "age" or "bhyt" in lname or col == "bhyt":
                row[col] = 0
            elif "gender" in lname or col == "gender":
                row[col] = "nam"
            else:
                # text-like default
                row[col] = ""

    # 3) Replace None/NaN for object/text columns
    for col in row.columns:
        if row[col].isnull().any():
            if row[col].dtype == object:
                row[col] = row[col].fillna("").astype(str)
            else:
                row[col] = row[col].fillna(0)

    # 4) Coerce numeric if present
    if "age" in row.columns:
        try:
            row["age"] = pd.to_numeric(row["age"], errors="coerce").fillna(0).astype(int)
        except Exception:
            logger.debug("Failed to coerce 'age' to int")
    if "bhyt" in row.columns:
        try:
            row["bhyt"] = pd.to_numeric(row["bhyt"], errors="coerce").fillna(0).astype(int)
        except Exception:
            logger.debug("Failed to coerce 'bhyt' to int")

    # 5) Transform and predict
    try:
        X = preprocessor.transform(row)
    except Exception as e:
        # Log detail and fallback
        logger.exception("preprocessor.transform failed: %s", e)
        # fallback to naive
        X = simple_ehr_preprocess(row)

    try:
        probs = ehr_model.predict_proba(X)[0]
    except Exception as e:
        logger.exception("ehr_model.predict_proba failed: %s", e)
        raise HTTPException(status_code=500, detail=f"EHR model prediction failed: {e}")

    return probs

# ===== Routes =====
@app.get("/health")
def health():
    status = {
        "pho_loaded": tokenizer is not None and phobert is not None,
        "ehr_model_loaded": ehr_model is not None,
        "preprocessor_loaded": preprocessor is not None,
    }
    return {"status": status}

@app.post("/predict_message")
def predict_message(data: ChatInput):
    probs = get_phobert_probs(data.text)
    label = int(np.argmax(probs))
    return {
        "source": "phobert_only",
        "label_id": label,
        "label": label_map.get(label, str(label)),
        "probs": probs.tolist()
    }

@app.post("/predict_ehr")
def predict_ehr(data: FullInput):
    # Build DataFrame with safe defaults
    row = pd.DataFrame([{
        "age": int(data.age),
        "gender": data.gender or "nam",
        "bhyt": int(data.bhyt),
        "past_medical_history": (data.past_medical_history or "").strip(),
        "final_diagnosis": (data.final_diagnosis or "").strip(),
    }])
    # ensure no None
    for c in ["past_medical_history", "final_diagnosis", "gender"]:
        if c in row.columns:
            row[c] = row[c].fillna("").astype(str)
    probs = get_ehr_probs_from_row(row)
    label = int(np.argmax(probs))
    return {
        "source": "ehr_only",
        "label_id": label,
        "label": label_map.get(label, str(label)),
        "probs": probs.tolist()
    }

@app.post("/predict_final")
def predict_final(data: FullInput):
    probs_chat = get_phobert_probs(data.text)
    row = pd.DataFrame([{
        "age": int(data.age),
        "gender": data.gender or "nam",
        "bhyt": int(data.bhyt),
        "past_medical_history": (data.past_medical_history or "").strip(),
        "final_diagnosis": (data.final_diagnosis or "").strip(),
    }])
    for c in ["past_medical_history", "final_diagnosis", "gender"]:
        if c in row.columns:
            row[c] = row[c].fillna("").astype(str)
    probs_ehr = get_ehr_probs_from_row(row)
    final_probs = (probs_chat + probs_ehr) / 2
    label = int(np.argmax(final_probs))
    return {
        "source": "combined_phobert_xgboost",
        "label_id": label,
        "label": label_map.get(label, str(label)),
        "probs_chat": probs_chat.tolist(),
        "probs_ehr": probs_ehr.tolist(),
        "final_probs": final_probs.tolist()
    }
