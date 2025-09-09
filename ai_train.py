import os
from pathlib import Path
from datetime import datetime, timedelta, timezone
import pandas as pd
import MetaTrader5 as mt5
from dotenv import load_dotenv
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from joblib import dump

from ai_features import build_features

def env(name, default=""):
    v = os.getenv(name, default)
    return v if v is not None else default

def connect_mt5():
    login = int(env("MT5_LOGIN","0") or "0")
    pwd   = env("MT5_PASSWORD","")
    srv   = env("MT5_SERVER","")
    if not mt5.initialize():
        mt5.shutdown()
        if not mt5.initialize():
            raise RuntimeError("MT5 initialize failed")
    if login and pwd and srv:
        if not mt5.login(login, password=pwd, server=srv):
            raise RuntimeError("MT5 login failed")

def first_hit(side, entry, sl, tp, rates):
    if sl is None or tp is None: return None
    side = (str(side) or "").upper()
    for r in rates:
        hi, lo = r["high"], r["low"]
        if side == "BUY":
            if lo <= sl: return -1
            if hi >= tp: return +1
        else:
            if hi >= tp: return -1
            if lo <= sl: return +1
    return 0

def main():
    load_dotenv("config.env")
    csv_text = Path(env("CSV_PATH","data/trades_shadow.csv"))
    csv_media = Path("data/media_features.csv")
    model_path = Path(env("MODEL_PATH","data/models/clf_winprob.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if not csv_text.exists():
        print(f"[ai_train] No parsed text CSV at {csv_text}. Run main.py first."); return

    df_text = pd.read_csv(csv_text)
    # Only rows with levels
    df_text = df_text.dropna(subset=["entry","sl","tp"])

    # Merge media features if present
    if csv_media.exists():
        df_media = pd.read_csv(csv_media)
        df = pd.merge(df_text, df_media, on=["message_id","ts"], how="left")
    else:
        df = df_text.copy()

    if df.empty:
        print("[ai_train] Nothing to train."); return

    # Label with MT5 1m data (72h horizon)
    connect_mt5()
    labels = []
    for _, row in df.iterrows():
        symbol = str(row["pair"])
        info = mt5.symbol_info(symbol)
        if info is None and not mt5.symbol_select(symbol, True):
            labels.append(None); continue
        try:
            t0 = datetime.strptime(row["ts"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except Exception:
            labels.append(None); continue
        t1 = t0 + timedelta(hours=72)
        rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M1, t0, t1)
        if rates is None or len(rates)==0:
            labels.append(None); continue
        res = first_hit(row["side"], float(row["entry"]), float(row["sl"]), float(row["tp"]), rates)
        if res == +1: labels.append(1)
        elif res == -1: labels.append(0)
        else: labels.append(None)

    df["target"] = labels
    df = df.dropna(subset=["target"])
    if df.empty:
        print("[ai_train] No labeled rows (maybe flats)."); return

    X = build_features(df)
    y = df["target"].astype(int)

    # simple time split
    n = len(df); split = int(0.8*n)
    X_tr, X_va = X.iloc[:split], X.iloc[split:]
    y_tr, y_va = y.iloc[:split], y.iloc[split:]

    clf = GradientBoostingClassifier(random_state=42)
    clf.fit(X_tr, y_tr)

    if len(X_va):
        p = clf.predict_proba(X_va)[:,1]
        auc = roc_auc_score(y_va, p)
        acc = accuracy_score(y_va, (p>=0.5).astype(int))
        print(f"[ai_train] AUC={auc:.3f}  ACC@0.5={acc:.3f}  n_val={len(X_va)}")

    dump(clf, model_path)
    print(f"[ai_train] Saved model → {model_path}")

if __name__ == "__main__":
    main()
