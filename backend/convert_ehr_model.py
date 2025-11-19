# convert_ehr_model.py
import joblib
import json
from pathlib import Path
import traceback
import xgboost as xgb
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline

MODEL_PKL = Path("models/xgboost_ehr_model.pkl").resolve()
OUT_DIR = Path("models/converted").resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

def save_xgb_native(clf, out_path):
    # clf could be xgboost.XGBClassifier (sklearn wrapper) or xgb.Booster
    try:
        if hasattr(clf, "get_booster"):  # XGBClassifier wrapper
            booster = clf.get_booster()
            out = out_path.with_suffix(".json")
            booster.save_model(str(out))
            print("Saved xgboost booster to", out)
            return True
        elif isinstance(clf, xgb.Booster):
            out = out_path.with_suffix(".json")
            clf.save_model(str(out))
            print("Saved xgboost booster to", out)
            return True
        else:
            return False
    except Exception:
        print("Failed to save xgboost native model:", traceback.format_exc())
        return False

def extract_pipeline(obj):
    """
    If obj is a sklearn Pipeline, extract steps and preprocessor (ColumnTransformer)
    Return dict with keys: 'is_pipeline', 'preprocessor', 'classifier'
    """
    res = {"is_pipeline": False, "preprocessor": None, "classifier": None}
    try:
        if isinstance(obj, Pipeline):
            res["is_pipeline"] = True
            # assume last step is classifier
            steps = obj.steps
            if len(steps) >= 1:
                res["classifier"] = steps[-1][1]
                if len(steps) > 1:
                    # preprocessor could be a Pipeline of earlier steps or ColumnTransformer
                    res["preprocessor"] = Pipeline(steps[:-1])
            return res
        else:
            # not a pipeline — maybe it's just estimator
            res["classifier"] = obj
            return res
    except Exception:
        print("Error extracting pipeline:", traceback.format_exc())
        return res

def dump_preprocessor_meta(preprocessor, out_path):
    """
    Try to extract useful metadata: for ColumnTransformer/OneHotEncoder => categories, feature names.
    Save as JSON to help rebuild in new env if joblib load fails.
    """
    meta = {}
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder
        if preprocessor is None:
            return
        # if preprocessor is Pipeline, get last transformer
        if hasattr(preprocessor, "transformers_"):
            ct = preprocessor
        elif hasattr(preprocessor, "steps"):
            # pipeline: try to find ColumnTransformer inside steps
            ct = None
            for name, step in preprocessor.steps:
                if isinstance(step, ColumnTransformer):
                    ct = step
                    break
        else:
            ct = None

        if ct is None:
            print("No ColumnTransformer found in preprocessor")
            return

        meta["transformers"] = []
        for name, transformer, cols in ct.transformers_:
            item = {"name": name, "cols": list(cols)}
            # if transformer is OneHotEncoder, we can save categories
            if hasattr(transformer, "categories_"):
                try:
                    cats = [list(map(str, c)) for c in transformer.categories_]
                    item["onehot_categories"] = cats
                    item["onehot_handle_unknown"] = getattr(transformer, "handle_unknown", None)
                except Exception:
                    pass
            meta["transformers"].append(item)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print("Saved preprocessor metadata to", out_path)
    except Exception:
        print("Failed to dump preprocessor meta:", traceback.format_exc())

def main():
    print("python:", sklearn.__version__)
    if not MODEL_PKL.exists():
        print("Model file not found:", MODEL_PKL)
        return
    print("Loading model from", MODEL_PKL)
    obj = joblib.load(str(MODEL_PKL))
    print("Loaded object type:", type(obj))

    extracted = extract_pipeline(obj)
    preprocessor = extracted.get("preprocessor")
    classifier = extracted.get("classifier")

    # 1) Save classifier
    if classifier is not None:
        print("Classifier type:", type(classifier))
        # try xgboost native save
        did_xgb = save_xgb_native(classifier, OUT_DIR / "ehr_classifier")
        if not did_xgb:
            # fallback: joblib save classifier alone
            joblib.dump(classifier, OUT_DIR / "ehr_classifier.joblib")
            print("Saved classifier via joblib to", OUT_DIR / "ehr_classifier.joblib")
    else:
        print("No classifier extracted; maybe object itself is classifier")
        # save whole obj fallback
        joblib.dump(obj, OUT_DIR / "ehr_model_fallback.joblib")
        print("Saved whole object to", OUT_DIR / "ehr_model_fallback.joblib")

    # 2) Save preprocessor (joblib)
    if preprocessor is not None:
        joblib.dump(preprocessor, OUT_DIR / "ehr_preprocessor.joblib")
        print("Saved preprocessor to", OUT_DIR / "ehr_preprocessor.joblib")
        # also dump metadata
        dump_preprocessor_meta(preprocessor, OUT_DIR / "preprocessor_meta.json")
    else:
        print("No preprocessor found in pipeline. If your model expects raw features, OK.")

    print("All done. Check folder:", OUT_DIR)
    print([p.name for p in OUT_DIR.iterdir()])

if __name__ == "__main__":
    main()
