import argparse
import threading
import time
from datetime import datetime, timedelta

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.ensemble import (RandomForestClassifier as SklearnRandomForestClassifier,
                              ExtraTreesClassifier,
                              GradientBoostingClassifier,
                              HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
from flask_cors import CORS
import MetaTrader5 as mt5
from extra_function import RobustPriceLabelerV3, engineer_features, plot_signals, predict_and_plot_signals
from extra_function import RobustPriceLabelerV4, RobustPriceLabelerV5, label_optimal_positions, evaluate_labels
from imblearn.under_sampling import RandomUnderSampler
from extra_function import fix_pivot_labels

# ─────────────────────────────────────────────
# RFX (chriskuchar/RFX) GPU Random Forest Import
# ─────────────────────────────────────────────
try:
    import rfx as rf
    RFX_AVAILABLE = True
    RFX_CUDA_ENABLED = bool(getattr(rf, "__cuda_enabled__", False))
    print(f">>> RFX v{rf.__version__} loaded | CUDA enabled: {RFX_CUDA_ENABLED} <<<")
except ImportError:
    rf = None
    RFX_AVAILABLE = False
    RFX_CUDA_ENABLED = False
    print(">>> RFX (rfx-ml) not found. Falling back to scikit-learn RandomForestClassifier. <<<")

# ─────────────────────────────────────────────
# Parse CLI arguments
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description="ML Prediction Server for MetaTrader 5 (RFX GPU Accelerated)")
parser.add_argument("--terminal", default="C:\\Program Files\\MetaTrader 5\\terminal64.exe", required=False,
                    help="Full path to terminal64.exe e.g. C:\\Program Files\\MetaTrader 5\\terminal64.exe")
parser.add_argument("--symbol", default="XAUUSDc", required=False,
                    help="Trading symbol to fetch data for e.g. XAUUSD")
parser.add_argument("--n_prev", type=int, default=4,
                    help="Number of previous time steps to include as features (default: 4)")
parser.add_argument("--port", type=int, default=3457,
                    help="Port for the Flask server (default: 3457)")
parser.add_argument("--retrain-interval", type=int, default=30,
                    help="Minutes between automatic retrains (default: 30 mins)")
parser.add_argument("--model", default="rf", choices=["et", "rf", "hgb", "gb", "logit"],
                    help="Classifier to train (default rf = RFX GPU RandomForest)")
parser.add_argument("--n_jobs", type=int, default=15,
                    help="Number of parallel CPU threads (default: 15)")
parser.add_argument("--ntree", type=int, default=300,
                    help="Number of trees for RFX/ensemble models (default: 300 for 8GB VRAM)")
parser.add_argument("--features", default="raw", choices=["engineered", "raw"],
                    help="engineered = stationary returns/ratios; raw = legacy raw-price features")
args = parser.parse_args()

# ─────────────────────────────────────────────
# App & globals
# ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

print("MetaTrader5 package author: ", mt5.__author__)
print("MetaTrader5 package version: ", mt5.__version__)

main_col = ['open', 'high', 'low', 'close', 'volume']
time_col = ['hour', 'minute', 'day', 'month', 'day_of_week', 'a_price']

n = args.n_prev

FEATURE_NAMES = []
FEATURE_NAMES.extend(main_col)
for fill in range(1, n):
    for col in main_col:
        FEATURE_NAMES.append(f"{col}_lag{fill}")
FEATURE_NAMES.extend(time_col)
print(FEATURE_NAMES)

# ── Shared training state (all access protected by a lock) ──
_model_lock          = threading.Lock()
model                = None                 # active model served to /predict
active_features      = list(FEATURE_NAMES)  # feature columns the active model expects
training_in_progress = False
last_trained_at      = None                 # datetime of last successful train
next_train_at        = None                 # datetime of next scheduled train
training_error       = None                 # last error message, if any


def fetch_rates(symbol, timeframe, count=1000000):
    """Pull rates from MT5 and return a tidy DataFrame."""
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)

    if rates is None:
        raise ValueError(f"MT5 returned None for {symbol}. Error: {mt5.last_error()}")

    df = pd.DataFrame(rates)
    print(f"Available columns: {list(df.columns)}")

    vol_col = next((c for c in df.columns if "volume" in c.lower()), None)
    if vol_col is None:
        raise KeyError(f"No volume column found among: {list(df.columns)}")

    df = df[["time", "open", "high", "low", "close", vol_col]].astype(np.float32)
    df.rename(columns={vol_col: "volume"}, inplace=True)
    return df.set_index("time")


def build_lagged_data(symbol, n_prev=args.n_prev):
    if not mt5.initialize(args.terminal):
        raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")

    df = fetch_rates(symbol, mt5.TIMEFRAME_M1).reset_index()
    df = df.sort_values("time")

    price_cols = ["open", "high", "low", "close", "volume"]

    for lag in range(1, n_prev + 1):
        for col in price_cols:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    df = df.dropna()
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# Engineered (stationary) feature pipeline
# ─────────────────────────────────────────────
ENG_FEATURES = [
    "ret1", "ret3", "ret6", "ret12", "ret24", "rng", "body", "upwick", "lowick",
    "c_sma20", "c_sma50", "sma20_50", "vol20", "atr_pct", "rsi", "vchg",
    "c_vs_4h", "c_vs_1d", "h4_ret", "d1_ret",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]


def add_calendar(df):
    t = pd.to_datetime(df["time"], unit="s", errors="coerce")
    df["month"] = t.dt.month
    df["day"] = t.dt.day
    df["hour"] = t.dt.hour
    df["minute"] = t.dt.minute
    df["day_of_week"] = t.dt.dayofweek
    return df


def add_engineered_features(df):
    """Stationary features that generalise across price levels."""
    eps = 1e-9
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    v = df["volume"].astype(float)

    df["ret1"] = c.pct_change()
    df["ret3"] = c.pct_change(3)
    df["ret6"] = c.pct_change(6)
    df["ret12"] = c.pct_change(12)
    df["ret24"] = c.pct_change(24)
    df["rng"] = (h - l) / (c + eps)
    df["body"] = (c - o) / (c + eps)
    df["upwick"] = (h - np.maximum(o, c)) / (c + eps)
    df["lowick"] = (np.minimum(o, c) - l) / (c + eps)

    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    df["c_sma20"] = c / (sma20 + eps) - 1
    df["c_sma50"] = c / (sma50 + eps) - 1
    df["sma20_50"] = sma20 / (sma50 + eps) - 1
    df["vol20"] = df["ret1"].rolling(20).std()

    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    df["atr_pct"] = tr.rolling(14).mean() / (c + eps)

    delta = c.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    dn = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = (100 - 100 / (1 + up / (dn + eps))) / 100.0

    df["vchg"] = v.pct_change().clip(-5, 5)
    df["c_vs_4h"] = c / (df["close_4h"] + eps) - 1
    df["c_vs_1d"] = c / (df["close_1d"] + eps) - 1
    df["h4_ret"] = df["close_4h"].pct_change()
    df["d1_ret"] = df["close_1d"].pct_change()

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    return df, list(ENG_FEATURES)


def make_model(name):
    """Classifier factory using chriskuchar/RFX on GPU when name == 'rf'."""
    name = (name or "rf").lower()
    if name == "rf":
        if RFX_AVAILABLE:
            print(f">>> Instantiating RFX RandomForestClassifier (use_gpu={RFX_CUDA_ENABLED}, ntree={args.ntree}) <<<")
            return rf.RandomForestClassifier(
                ntree=args.ntree,
                mtry=0,                       # 0 = auto sqrt(n_features)
                minndsize=1,
                nodesize=5,
                iseed=42,
                compute_proximity=False,      # Disabled to save 8GB RTX 4060 VRAM
                compute_importance=True,
                compute_local_importance=False,
                use_gpu=RFX_CUDA_ENABLED,     # Uses RTX 4060 CUDA kernels if compiled with CUDA
                batch_size=0,                 # 0 = auto-scale GPU batch size to available VRAM
                n_threads_cpu=args.n_jobs,
                show_progress=True,
            )
        else:
            return SklearnRandomForestClassifier(
                n_estimators=args.ntree,
                class_weight="balanced",
                random_state=42,
                n_jobs=args.n_jobs,
                verbose=1,
            )
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=42, max_iter=300, learning_rate=0.08)
    if name == "gb":
        return GradientBoostingClassifier(random_state=42)
    if name == "logit":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=1000, class_weight="balanced"))
    return ExtraTreesClassifier(n_estimators=args.ntree, class_weight="balanced",
                                random_state=45, n_jobs=args.n_jobs, verbose=1)


def build_predict_row(symbol, feats):
    """Compute the engineered feature vector for the latest bar, server-side."""
    try:
        df = fetch_rates(symbol, mt5.TIMEFRAME_M1, count=400).reset_index()
        df = engineer_features(df)
    except Exception as e:
        print(f"build_predict_row: fetch failed: {e}")
        return None
    df = add_calendar(df)
    df, _ = add_engineered_features(df)
    df = df[feats].replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) == 0:
        return None
    return np.ascontiguousarray(df.iloc[-1].values, dtype=np.float32)


# ─────────────────────────────────────────────
# Core training routine (runs in bg thread)
# ─────────────────────────────────────────────
def _run_training():
    """Fetch latest market data, label, train a fresh RFX GPU model, swap it in."""
    global model, training_in_progress, last_trained_at, training_error

    print(f"\n[{datetime.now():%H:%M:%S}] ── Starting training run ──")

    try:
        df = build_lagged_data(args.symbol)
        print(f"  Multi-TF merge complete: {len(df):,} rows, {len(df.columns)} columns")

        df = engineer_features(df)

        labeler = RobustPriceLabelerV3(
            atr_period      = 14,
            zigzag_atr_mult = 0.5,
            hold_bars       = 1,
            min_streak      = 1,
            target_hold_pct = 0.001,
        )
        df = labeler.label(df)

        global active_features
        if args.features == 'engineered':
            df, feats = add_engineered_features(df)
        else:
            feats = list(FEATURE_NAMES)

        # Ensure clean finite values and contiguous float32 / int32 arrays for RFX C++/CUDA
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats + ['label'])
        X = np.ascontiguousarray(df[feats].values, dtype=np.float32)
        y = np.ascontiguousarray(df['label'].values, dtype=np.int32)
        del df

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.1, random_state=45, stratify=y
        )
        del X, y

        # RFX relies on balanced sampling rather than sklearn's class_weight string
        if args.model == "rf" and RFX_AVAILABLE:
            rus = RandomUnderSampler(random_state=42)
            X_train, y_train = rus.fit_resample(X_train, y_train)
            X_train = np.ascontiguousarray(X_train, dtype=np.float32)
            y_train = np.ascontiguousarray(y_train, dtype=np.int32)
            print(f"  Balanced training set for RFX: {len(X_train):,} samples")

        # Fit new model
        new_model = make_model(args.model)
        new_model.fit(X_train, y_train)

        if args.model == "rf" and RFX_AVAILABLE:
            oob_err = new_model.get_oob_error()
            print(f"  RFX OOB Error: {oob_err:.4f} | OOB Accuracy: {1.0 - oob_err:.4f}")

        del X_train, y_train

        # Evaluate on holdout test split
        y_pred = np.asarray(new_model.predict(X_test), dtype=np.int32)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"  Test Accuracy: {accuracy:.4f}")
        print(f"  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
        print(f"  Classification Report:\n{classification_report(y_test, y_pred)}")
        del X_test, y_test, y_pred

        # Swap in the new model atomically
        with _model_lock:
            model           = new_model
            active_features = feats
            last_trained_at = datetime.now()
            training_error  = None

        print(f"[{datetime.now():%H:%M:%S}] ✓ Model swapped in successfully")

    except Exception as exc:
        import traceback
        err_msg = str(exc)
        print(f"[{datetime.now():%H:%M:%S}] ✗ Training failed: {err_msg}")
        traceback.print_exc()
        with _model_lock:
            training_error = err_msg

    finally:
        with _model_lock:
            training_in_progress = False


# ─────────────────────────────────────────────
# Background scheduler — fires every N minutes
# ─────────────────────────────────────────────
def _training_scheduler(interval_minutes: int):
    """Daemon thread: kick off a training run immediately, then every interval."""
    global training_in_progress, next_train_at

    while True:
        with _model_lock:
            training_in_progress = True
            next_train_at = datetime.now() + timedelta(minutes=interval_minutes)

        train_start = time.monotonic()
        _run_training()
        elapsed = time.monotonic() - train_start

        sleep_secs = max(0, interval_minutes * 60 - elapsed)
        next_wakeup = datetime.now() + timedelta(seconds=sleep_secs)
        with _model_lock:
            next_train_at = next_wakeup

        print(f"  Next retrain scheduled at {next_wakeup:%Y-%m-%d %H:%M:%S} "
              f"(sleeping {sleep_secs/60:.1f} min)")
        time.sleep(sleep_secs)


# ─────────────────────────────────────────────
# MT5 initialisation (called once at startup)
# ─────────────────────────────────────────────
def init_mt5():
    ok = mt5.initialize(args.terminal)
    if not ok:
        print("MT5 initialisation failed — check path and internet connection.")
        mt5.shutdown()
        raise SystemExit(1)

    acct = mt5.account_info()
    term = mt5.terminal_info()
    print(f"  Account equity : {acct.equity}")
    print(f"  Terminal path  : {term.path}")
    print(f"  Symbols total  : {mt5.symbols_total()}")


# ─────────────────────────────────────────────
# Flask endpoints
# ─────────────────────────────────────────────
@app.route('/predict', methods=['GET'])
def predict():
    """Return 0 (Hold), 1 (Buy), or 2 (Sell)."""
    try:
        with _model_lock:
            current_model = model
            feats         = active_features

        if current_model is None:
            print("Prediction requested but model not ready yet — returning Hold (0)")
            return "0", 200

        if args.features == 'engineered':
            row = build_predict_row(args.symbol, feats)
            if row is None:
                print("Predict: could not build engineered feature row — Hold (0)")
                return "0", 200
            arr = np.ascontiguousarray(row.reshape(1, -1), dtype=np.float32)
        else:
            features = []
            for name in feats:
                raw = request.args.get(name)
                if raw is None:
                    features.append(0.0)
                    continue
                try:
                    features.append(float(raw))
                except ValueError:
                    print(f"Invalid value for feature '{name}' — returning Hold (0)")
                    return "0", 200
            arr = np.ascontiguousarray(np.array(features, dtype=np.float32).reshape(1, -1))

        prediction = current_model.predict(arr)[0]
        if hasattr(prediction, "item"):
            prediction = prediction.item()

        label_map  = {0: "Hold", 1: "Buy", 2: "Sell"}
        print(f"Prediction: {int(prediction)} ({label_map.get(int(prediction), '?')})  [{args.features}/{args.model}]")
        return str(int(prediction)), 200

    except Exception as e:
        print(f"Error in /predict — returning Hold (0): {e}")
        return "0", 200


@app.route('/training/status', methods=['GET'])
def training_status():
    with _model_lock:
        in_progress  = training_in_progress
        last_at      = last_trained_at
        next_at      = next_train_at
        model_ready  = model is not None
        last_err     = training_error

    now = datetime.now()
    if next_at and not in_progress:
        remaining_secs = max(0, (next_at - now).total_seconds())
        remaining_str  = str(timedelta(seconds=int(remaining_secs)))
    else:
        remaining_secs = 0
        remaining_str  = "N/A — training in progress"

    return jsonify({
        "training_in_progress" : in_progress,
        "model_ready"          : model_ready,
        "last_trained_at"      : last_at.strftime("%Y-%m-%d %H:%M:%S") if last_at else None,
        "next_train_at"        : next_at.strftime("%Y-%m-%d %H:%M:%S") if next_at else None,
        "time_until_retrain"   : remaining_str,
        "retrain_interval_mins": args.retrain_interval,
        "last_error"           : last_err,
    }), 200


@app.route('/health', methods=['GET'])
def health():
    with _model_lock:
        ready = model is not None
    return jsonify({
        "status": "healthy",
        "model_loaded": ready,
        "rfx_available": RFX_AVAILABLE,
        "rfx_cuda_enabled": RFX_CUDA_ENABLED
    }), 200


@app.route('/model', methods=['GET'])
def model_info():
    with _model_lock:
        ready = model is not None
        feats = list(active_features)
        last_at = last_trained_at
    return jsonify({
        "model"          : args.model,
        "backend"        : "rfx-gpu" if (args.model == "rf" and RFX_CUDA_ENABLED) else ("rfx-cpu" if (args.model == "rf" and RFX_AVAILABLE) else "sklearn"),
        "features"       : args.features,
        "feature_count"  : len(feats),
        "model_ready"    : ready,
        "symbol"         : args.symbol,
        "last_trained_at": last_at.strftime("%Y-%m-%d %H:%M:%S") if last_at else None,
    }), 200


@app.route('/test', methods=['GET'])
def test():
    return "Server is running!", 200


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("  ML Prediction Server — RFX Integration")
    print(f"  Symbol   : {args.symbol}")
    print(f"  Model    : {args.model} (RFX CUDA: {RFX_CUDA_ENABLED})")
    print(f"  Features : {args.features}")
    print(f"  Terminal : {args.terminal}")
    print(f"  Port     : {args.port}")
    print(f"  Retrain  : every {args.retrain_interval} minutes")
    print("=" * 60)

    init_mt5()

    scheduler = threading.Thread(
        target=_training_scheduler,
        args=(args.retrain_interval,),
        daemon=True,
        name="TrainingScheduler"
    )
    scheduler.start()
    print(f"Background training scheduler started (interval: {args.retrain_interval} min)")

    app.run(host='0.0.0.0', port=args.port, debug=False)