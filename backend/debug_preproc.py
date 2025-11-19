# debug_preproc.py
import joblib
from pathlib import Path
from pprint import pprint
from sklearn.compose import ColumnTransformer

p = Path("models/converted/ehr_preprocessor.joblib")
if not p.exists():
    p = Path("models/converted/ehr_preprocessor.joblib")  # adjust path if different
    print("Checking:", p)

pre = joblib.load(str(p))
print("Preprocessor type:", type(pre))
# If it's a Pipeline, try to find ColumnTransformer inside
ct = None
if hasattr(pre, "transformers_"):
    ct = pre
elif hasattr(pre, "steps"):
    for name, step in pre.steps:
        if isinstance(step, ColumnTransformer):
            ct = step
            break
print("Found ColumnTransformer:", bool(ct))
if ct:
    print("transformers_ content:")
    for name, transformer, cols in ct.transformers_:
        print(" -", name, "cols:", cols, "type(transformer):", type(transformer))
else:
    # fallback: print attributes
    if hasattr(pre, "feature_names_in_"):
        print("feature_names_in_:", pre.feature_names_in_)
    if hasattr(pre, "get_feature_names_out"):
        try:
            print("get_feature_names_out sample:", pre.get_feature_names_out()[:20])
        except Exception as e:
            print("get_feature_names_out error:", e)
