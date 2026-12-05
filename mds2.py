import argparse
import threading
import time
from datetime import datetime, timedelta
from collections import Counter

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
from flask_cors import CORS
import MetaTrader5 as mt5
from extra_function import RobustPriceLabelerV3

# ─────────────────────────────────────────────
# CLI (Removed --features and --model)
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description="ML Prediction Server for MetaTrader 5 (dual-timeframe)")
parser.add_argument("--terminal", default="C:\\Program Files\\MetaTrader 5\\terminal64.exe", required=False,
                    help="Full path to terminal64.exe")
parser.add_argument("--symbol", default="XAUUSDc", required=False, help="Trading symbol")
parser.add_argument("--n_prev", type=int, default=10, help="Number of previous time steps as features (default: 10)")
parser.add_argument("--port", type=int, default=3457, help="Port for the Flask server (default: 3457)")
parser.add_argument("--retrain-interval", type=int, default=120, help="Minutes between automatic retrains (default: 120)")
parser.add_argument("--n_jobs", type=int, default=8, help="Number of parallel jobs (default: 16)")
args = parser.parse_args()

# ─────────────────────────────────────────────
# App & globals
# ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

print("MetaTrader5 package author: ", mt5.__author__)
print("MetaTrader5 package version: ", mt5.__version__)

main_col = ['open', 'high', 'low', 'close', 'volume']
time_col = ['hour', 'day', 'month', 'day_of_week', 'a_price']

n = args.n_prev

FEATURE_NAMES = []
FEATURE_NAMES.extend(main_col)
for fill in range(1, n):
    for col in main_col:
        FEATURE_NAMES.append(f"{col}_lag{fill}")
FEATURE_NAMES.extend(time_col)

MODEL_KEYS = ["H1", "M5"]
TF_MAP = {"H1": mt5.TIMEFRAME_H1, "M5": mt5.TIMEFRAME_M5}

def _empty_state():
    return {
        "model": None,
        "features": None,
        "last_trained": None,
        "error": None,
        "training": False,
        "next_train_at": None,
    }

MODELS = {k: _empty_state() for k in MODEL_KEYS}

_model_lock = threading.Lock()
_mt5_lock   = threading.Lock()

# ─────────────────────────────────────────────
# MT5 helpers
# ─────────────────────────────────────────────
def fetch_rates(symbol, timeframe, count=5000000):
    with _mt5_lock:
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 1, count)
    if rates is None:
        raise ValueError(f"MT5 returned None for {symbol} {timeframe}. Error: {mt5.last_error()}")

    df = pd.DataFrame(rates)
    df["time"] = df["time"].astype(np.int64)
    vol_col = next((c for c in df.columns if "volume" in c.lower() and c != "time"), None)
    if vol_col is None:
        raise KeyError(f"No volume column found among: {list(df.columns)}")

    keep = ["time", "open", "high", "low", "close", vol_col]
    df = df[keep].copy()
    for c in ["open", "high", "low", "close"]:
        df[c] = df[c].astype(np.float32)
    df.rename(columns={vol_col: "volume"}, inplace=True)
    return df.set_index("time")

def build_lagged_data(symbol, timeframe, n_prev=args.n_prev):
    df = fetch_rates(symbol, timeframe).reset_index()
    df = df.sort_values("time")

    price_cols = ["open", "high", "low", "close", "volume"]
    for lag in range(1, n_prev):
        for col in price_cols:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    return df.dropna().reset_index(drop=True)

def add_calendar(df):
    t = pd.to_datetime(df["time"], unit="s", errors="coerce")
    df["month"]       = t.dt.month
    df["day"]         = t.dt.day
    df["hour"]        = t.dt.hour
    df["day_of_week"] = t.dt.dayofweek
    return df

def make_model():
    # Hardcoded to RandomForest
    return RandomForestClassifier(n_estimators=700, class_weight="balanced",
                                  random_state=42, n_jobs=args.n_jobs, verbose= 1)

# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────
def _run_training(tf_key):
    state = MODELS[tf_key]
    print(f"\n[{datetime.now():%H:%M:%S}] ── Training {tf_key} ──")
    try:
        df = build_lagged_data(args.symbol, TF_MAP[tf_key], n_prev=args.n_prev)
        df = add_calendar(df)
        
        # Calculate a_price explicitly to match FEATURE_NAMES
        df["a_price"] = (df["open"] + df["close"] + df["high"] + df["low"]) / 4.0

        labeler = RobustPriceLabelerV3(
            atr_period=14, zigzag_atr_mult=0.5,
            hold_bars=1, min_streak=1, target_hold_pct=0.3,
        )
        df = labeler.label(df)

        feats = list(FEATURE_NAMES)
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats + ["label"])
        
        if len(df) < 50:
            raise ValueError(f"Only {len(df)} usable rows — cannot train {tf_key}")

        X = df[feats].values
        y = df["label"].values
        del df

        counts = Counter(y)
        strat = y if min(counts.values()) >= 5 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.05, random_state=45, stratify=strat
        )
        del X, y

        new_model = make_model()
        new_model.fit(X_train, y_train)
        del X_train, y_train

        y_pred = new_model.predict(X_test)
        print(f"  [{tf_key}] Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(classification_report(y_test, y_pred))
        del X_test, y_test, y_pred

        with _model_lock:
            state["model"]        = new_model
            state["features"]     = feats
            state["last_trained"] = datetime.now()
            state["error"]        = None

        print(f"[{datetime.now():%H:%M:%S}] ✓ {tf_key} model swapped in")

    except Exception as exc:
        import traceback
        print(f"[{datetime.now():%H:%M:%S}] ✗ {tf_key} training failed: {exc}")
        traceback.print_exc()
        with _model_lock:
            state["error"] = str(exc)
    finally:
        with _model_lock:
            state["training"] = False

def _training_scheduler(interval_minutes: int):
    while True:
        start = time.monotonic()
        for tf_key in MODEL_KEYS:
            with _model_lock:
                MODELS[tf_key]["training"] = True
            _run_training(tf_key)

        elapsed = time.monotonic() - start
        sleep_secs = max(0, interval_minutes * 60 - elapsed)
        next_wakeup = datetime.now() + timedelta(seconds=sleep_secs)
        with _model_lock:
            for tf_key in MODEL_KEYS:
                MODELS[tf_key]["next_train_at"] = next_wakeup

        print(f"  Next retrain scheduled at {next_wakeup:%Y-%m-%d %H:%M:%S} (sleeping {sleep_secs/60:.1f} min)")
        time.sleep(sleep_secs)

def init_mt5():
    if not mt5.initialize(args.terminal):
        print("MT5 initialisation failed.")
        mt5.shutdown()
        raise SystemExit(1)
    acct = mt5.account_info()
    term = mt5.terminal_info()
    print(f"  Account equity : {acct.equity}")
    print(f"  Terminal path  : {term.path}")

# ─────────────────────────────────────────────
# Flask endpoints
# ─────────────────────────────────────────────
@app.route("/predict", methods=["GET"])
def predict():
    tf_key = request.args.get("timeframe", "H1").upper()
    if tf_key not in MODELS:
        return "0", 200

    with _model_lock:
        state = MODELS[tf_key]
        current_model = state["model"]
        feats = state["features"]

    if current_model is None:
        return "0", 200

    try:
        values = []
        for name in feats:
            raw = request.args.get(name)
            if raw is None:
                print(f"Predict[{tf_key}]: missing feature '{name}' — Hold")
                return "0", 200
            try:
                values.append(float(raw))
            except (TypeError, ValueError):
                print(f"Predict[{tf_key}]: bad value for '{name}' — Hold")
                return "0", 200
        
        arr = np.array(values).reshape(1, -1)
        prediction = int(current_model.predict(arr)[0])
        print(f"Prediction[{tf_key}]: {prediction} [RF/raw]")
        return str(prediction), 200
    except Exception as e:
        print(f"Error in /predict[{tf_key}] — Hold: {e}")
        return "0", 200

@app.route("/training/status", methods=["GET"])
def training_status():
    now = datetime.now()
    out = {}
    with _model_lock:
        for tf_key in MODEL_KEYS:
            st = MODELS[tf_key]
            nxt = st["next_train_at"]
            if nxt and not st["training"]:
                remaining = str(timedelta(seconds=int(max(0, (nxt - now).total_seconds()))))
            else:
                remaining = "N/A — training in progress"
            out[tf_key] = {
                "training_in_progress": st["training"],
                "model_ready":          st["model"] is not None,
                "last_trained_at":      st["last_trained"].strftime("%Y-%m-%d %H:%M:%S") if st["last_trained"] else None,
                "next_train_at":        nxt.strftime("%Y-%m-%d %H:%M:%S") if nxt else None,
                "time_until_retrain":   remaining,
                "last_error":           st["error"],
            }
    return jsonify({
        "retrain_interval_mins": args.retrain_interval,
        "models":                out,
    }), 200

@app.route("/health", methods=["GET"])
def health():
    with _model_lock:
        ready = any(MODELS[k]["model"] is not None for k in MODEL_KEYS)
    return jsonify({"status": "healthy", "model_loaded": ready}), 200

@app.route("/model", methods=["GET"])
def model_info():
    out = {}
    with _model_lock:
        for tf_key in MODEL_KEYS:
            st = MODELS[tf_key]
            out[tf_key] = {
                "timeframe":       tf_key,
                "model":           "rf",
                "features":        "raw",
                "feature_count":   len(st["features"]) if st["features"] else 0,
                "model_ready":     st["model"] is not None,
                "last_trained_at": st["last_trained"].strftime("%Y-%m-%d %H:%M:%S") if st["last_trained"] else None,
            }
    return jsonify({"symbol": args.symbol, "models": out}), 200

@app.route("/test", methods=["GET"])
def test():
    return "Server is running! (H1 + M5 - Raw/RF only)", 200

if __name__ == "__main__":
    print("=" * 60)
    print("  ML Prediction Server — H1 + M5 (Raw / RandomForest)")
    print("=" * 60)

    init_mt5()

    scheduler = threading.Thread(
        target=_training_scheduler,
        args=(args.retrain_interval,),
        daemon=True,
        name="TrainingScheduler",
    )
    scheduler.start()

    app.run(host="0.0.0.0", port=args.port, debug=False)

    """
    curl http://127.0.0.1:3457/test
    curl http://127.0.0.1:3457/health
    curl http://127.0.0.1:3457/training/status
    curl -s "http://127.0.0.1:3457/predict?timeframe=H1&open=3645.25&high=3648.10&low=3643.50&close=3647.80&volume=1500&open_lag1=3644.00&high_lag1=3646.00&low_lag1=3642.00&close_lag1=3645.25&volume_lag1=1450&open_lag2=3643.10&high_lag2=3645.00&low_lag2=3641.00&close_lag2=3644.00&volume_lag2=1300&open_lag3=3642.50&high_lag3=3644.00&low_lag3=3640.00&close_lag3=3643.10&volume_lag3=1200&open_lag4=3640.00&high_lag4=3643.00&low_lag4=3638.50&close_lag4=3642.50&volume_lag4=1100&open_lag5=3638.00&high_lag5=3641.00&low_lag5=3636.00&close_lag5=3640.00&volume_lag5=1000&open_lag6=3635.50&high_lag6=3639.00&low_lag6=3634.00&close_lag6=3638.00&volume_lag6=950&open_lag7=3637.00&high_lag7=3638.00&low_lag7=3633.00&close_lag7=3635.50&volume_lag7=900&open_lag8=3639.00&high_lag8=3640.00&low_lag8=3636.00&close_lag8=3637.00&volume_lag8=850&open_lag9=3641.00&high_lag9=3642.00&low_lag9=3638.00&close_lag9=3639.00&volume_lag9=800&hour=14&day=15&month=5&day_of_week=3&a_price=3646.16"
    curl -s "http://127.0.0.1:3457/predict?timeframe=M5&open=3645.25&high=3648.10&low=3643.50&close=3647.80&volume=150&open_lag1=3644.00&high_lag1=3646.00&low_lag1=3642.00&close_lag1=3645.25&volume_lag1=145&open_lag2=3643.10&high_lag2=3645.00&low_lag2=3641.00&close_lag2=3644.00&volume_lag2=130&open_lag3=3642.50&high_lag3=3644.00&low_lag3=3640.00&close_lag3=3643.10&volume_lag3=120&open_lag4=3640.00&high_lag4=3643.00&low_lag4=3638.50&close_lag4=3642.50&volume_lag4=110&open_lag5=3638.00&high_lag5=3641.00&low_lag5=3636.00&close_lag5=3640.00&volume_lag5=100&open_lag6=3635.50&high_lag6=3639.00&low_lag6=3634.00&close_lag6=3638.00&volume_lag6=95&open_lag7=3637.00&high_lag7=3638.00&low_lag7=3633.00&close_lag7=3635.50&volume_lag7=90&open_lag8=3639.00&high_lag8=3640.00&low_lag8=3636.00&close_lag8=3637.00&volume_lag8=85&open_lag9=3641.00&high_lag9=3642.00&low_lag9=3638.00&close_lag9=3639.00&volume_lag9=80&hour=14&day=15&month=5&day_of_week=3&a_price=3646.16"
    curl -s "http://127.0.0.1:3457/predict?timeframe=H1&open=3645.25"
    
    """