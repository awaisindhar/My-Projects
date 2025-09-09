import pandas as pd
from joblib import load
from pathlib import Path
from ai_features import build_features

def load_model(model_path: str):
    p = Path(model_path)
    if not p.exists():
        return None
    return load(p)

def predict_win_prob(model, row_dict: dict) -> float:
    if model is None:
        return 1.0
    df = pd.DataFrame([row_dict])
    X = build_features(df)
    return float(model.predict_proba(X)[:,1][0])
