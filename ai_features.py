import pandas as pd
import numpy as np

PAIR_MAP = {"XAUUSD":0,"XAGUSD":1,"EURUSD":2,"GBPUSD":3,"US30":4,"NAS100":5,"GER40":6}

def _pair_id(sym:str)->int:
    sym = (sym or "").upper()
    return PAIR_MAP.get(sym, 99)

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expects columns (some may be missing):
      ts, side, pair, entry, sl, tp,
      bull_kw, bear_kw, asr_entry, asr_sl, asr_tp, ocr_entry, ocr_sl, ocr_tp
    """
    out = df.copy()

    # Time
    t = pd.to_datetime(out["ts"], utc=True, errors="coerce")
    out["hour"] = t.dt.hour.fillna(0).astype(int)
    out["wday"] = t.dt.weekday.fillna(0).astype(int)

    # Geometry from text
    entry = pd.to_numeric(out.get("entry"), errors="coerce")
    sl    = pd.to_numeric(out.get("sl"), errors="coerce")
    tp    = pd.to_numeric(out.get("tp"), errors="coerce")

    out["dist_sl"] = (entry - sl).abs()
    out["dist_tp"] = (tp - entry).abs()
    rr = (out["dist_tp"] / out["dist_sl"]).replace([np.inf,-np.inf], np.nan)
    out["rr"] = rr.fillna(1.0)

    # Media-derived proposed levels (fallback if text missing)
    asr_entry = pd.to_numeric(out.get("asr_entry"), errors="coerce")
    asr_sl    = pd.to_numeric(out.get("asr_sl"), errors="coerce")
    asr_tp    = pd.to_numeric(out.get("asr_tp"), errors="coerce")
    ocr_entry = pd.to_numeric(out.get("ocr_entry"), errors="coerce")
    ocr_sl    = pd.to_numeric(out.get("ocr_sl"), errors="coerce")
    ocr_tp    = pd.to_numeric(out.get("ocr_tp"), errors="coerce")

    # Consistency signals (how close are media levels to text)
    out["asr_entry_err"] = (entry - asr_entry).abs()
    out["asr_sl_err"] = (sl - asr_sl).abs()
    out["asr_tp_err"] = (tp - asr_tp).abs()
    out["ocr_entry_err"] = (entry - ocr_entry).abs()
    out["ocr_sl_err"] = (sl - ocr_sl).abs()
    out["ocr_tp_err"] = (tp - ocr_tp).abs()

    # Sentiment/keywords from media
    out["bull_kw"] = pd.to_numeric(out.get("bull_kw"), errors="coerce").fillna(0).astype(int)
    out["bear_kw"] = pd.to_numeric(out.get("bear_kw"), errors="coerce").fillna(0).astype(int)
    out["bull_minus_bear"] = (out["bull_kw"] - out["bear_kw"]).astype(int)

    # Categorical encodings
    out["side_is_buy"] = (out.get("side").astype(str).str.upper() == "BUY").astype(int)
    out["pair_id"] = out.get("pair").astype(str).str.upper().map(lambda s: _pair_id(s))
    out["is_xau"] = (out.get("pair").astype(str).str.upper()=="XAUUSD").astype(int)

    feats = out[[
        "hour","wday","dist_sl","dist_tp","rr",
        "side_is_buy","pair_id","is_xau",
        "bull_kw","bear_kw","bull_minus_bear",
        "asr_entry_err","asr_sl_err","asr_tp_err",
        "ocr_entry_err","ocr_sl_err","ocr_tp_err"
    ]].fillna(0.0)

    return feats
