# mtrade.py — M15 prediction server
import argparse
import re
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from collections import Counter

import numpy as np
import pandas as pd
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
import MetaTrader5 as mt5

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from extra_function import RobustPriceLabelerV3

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description="M15 ML prediction server")
parser.add_argument("--terminal", default=r"C:\Program Files\MetaTrader 5\terminal64.exe")
parser.add_argument("--symbol", default="XAUUSDc")
parser.add_argument("--port", type=int, default=3457)
parser.add_argument("--retrain-interval", type=int, default=120,
                    help="Minutes between M15 model retrains (default 120)")
parser.add_argument("--m15-retrain-interval", type=int, default=None,
                    help="Optional M15 retrain interval override")
parser.add_argument("--n_jobs", type=int, default=8)
parser.add_argument("--n_prev", type=int, default=10,
                    help="Previous M15 bars used for raw OHLCV features (default: 10)")
args = parser.parse_args()
if args.n_prev < 1:
    parser.error("--n_prev must be at least 1")

RETRAIN_INTERVAL = {
    "M15": args.m15_retrain_interval or args.retrain_interval,
}

app = Flask(__name__)
CORS(app)

MODEL_KEYS = ["M15"]
TF_MAP = {"M15": mt5.TIMEFRAME_M15}

PRICE_COLS = ["open", "high", "low", "close", "volume"]
TIME_COLS = ["hour", "day", "month", "day_of_week", "a_price"]
INDICATOR_COLS = [
    "atr", "adx", "ema21", "sma50",
    "ema21_distance_atr", "sma50_distance_atr",
]
FEATURE_COLS = list(PRICE_COLS)
for lag in range(1, args.n_prev):
    FEATURE_COLS.extend(f"{column}_lag{lag}" for column in PRICE_COLS)
FEATURE_COLS.extend(TIME_COLS)
FEATURE_COLS.extend(INDICATOR_COLS)

def _empty_state():
    return {
        "model": None, "features": None, "last_trained": None,
        "error": None, "training": False, "next_train_at": None,
        "train_accuracy": None, "n_train_rows": 0, "n_test_rows": 0,
    }

MODELS = {k: _empty_state() for k in MODEL_KEYS}
_model_lock = threading.Lock()
_mt5_lock   = threading.Lock()

CALENDAR_URL = "https://www.mql5.com/en/economic-calendar"
CALENDAR_REFRESH_SECONDS = 120
GOLD_RELEVANT_CURRENCIES = {"USD", "EUR", "GBP", "AUD", "JPY", "CNY"}
UTC_PLUS_ONE = timezone(timedelta(hours=1))
CALENDAR_VALUE_PATTERN = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_calendar_lock = threading.Lock()
_calendar_cache = {
    "previous": None,
    "current": None,
    "next": None,
    "updated_at": None,
    "error": "calendar update pending",
}

# ─────────────────────────────────────────────
# Raw-price, lagged, and trend/volatility features
# ─────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    f = df.copy()
    f = add_calendar(f)
    f["a_price"] = (f["open"] + f["close"] + f["high"] + f["low"]) / 4.0

    previous_close = f["close"].shift()
    true_range = pd.concat([
        f["high"] - f["low"],
        (f["high"] - previous_close).abs(),
        (f["low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    f["atr"] = true_range.rolling(14, min_periods=14).mean()

    up_move = f["high"].diff()
    down_move = -f["low"].diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di = 100.0 * plus_dm.rolling(14, min_periods=14).mean() / f["atr"]
    minus_di = 100.0 * minus_dm.rolling(14, min_periods=14).mean() / f["atr"]
    directional_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / directional_sum
    f["adx"] = dx.rolling(14, min_periods=14).mean()

    f["ema21"] = f["close"].ewm(span=21, adjust=False).mean()
    f["sma50"] = f["close"].rolling(50, min_periods=50).mean()
    f["ema21_distance_atr"] = (f["close"] - f["ema21"]) / f["atr"]
    f["sma50_distance_atr"] = (f["close"] - f["sma50"]) / f["atr"]

    for lag in range(1, args.n_prev):
        for column in PRICE_COLS:
            f[f"{column}_lag{lag}"] = f[column].shift(lag)
    return f

# ─────────────────────────────────────────────
# MT5 helpers
# ─────────────────────────────────────────────
def fetch_rates(symbol, timeframe, count=500000):
    with _mt5_lock:
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 1, count)  # skip forming bar
    if rates is None:
        raise ValueError(f"MT5 returned None for {symbol} {timeframe}: {mt5.last_error()}")
    df = pd.DataFrame(rates)
    df["time"] = df["time"].astype(np.int64)
    vol = next((c for c in df.columns if "volume" in c.lower() and c != "time"), None)
    if vol is None: raise KeyError(f"No volume column: {list(df.columns)}")
    df = df[["time", "open", "high", "low", "close", vol]].copy()
    for c in ("open", "high", "low", "close"): df[c] = df[c].astype(np.float32)
    df.rename(columns={vol: "volume"}, inplace=True)
    return df

def add_calendar(df):
    t = pd.to_datetime(df["time"], unit="s", errors="coerce")
    df["month"] = t.dt.month; df["day"] = t.dt.day
    df["hour"]  = t.dt.hour;  df["day_of_week"] = t.dt.dayofweek
    return df

def make_model():
    return RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced", random_state=42, n_jobs=args.n_jobs, verbose = 1
    )

# ─────────────────────────────────────────────
# Training per TF
# ─────────────────────────────────────────────
def _run_training(tf_key):
    st = MODELS[tf_key]
    print(f"\n[{datetime.now():%H:%M:%S}] ── Training {tf_key} ──")
    try:
        df = fetch_rates(args.symbol, TF_MAP[tf_key], count=5000000)
        df = df.sort_values("time").reset_index(drop=True)
        df = engineer_features(df)
        labeler = RobustPriceLabelerV3(
            atr_period=14,
            zigzag_atr_mult=0.5,
            hold_bars=1,
            min_streak=1,
            target_hold_pct=0.3,
        )
        df = labeler.label(df)
        label_counts = Counter(df["label"].to_numpy())
        print(f"  [{tf_key}] Labels: HOLD={label_counts.get(0, 0)}, "
              f"BUY={label_counts.get(1, 0)}, SELL={label_counts.get(2, 0)}")
        df = df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=FEATURE_COLS + ["label"]
        )

        if len(df) < 500:
            raise ValueError(f"Only {len(df)} usable rows — cannot train {tf_key}")

        split = int(0.70 * len(df))
        X, y  = df[FEATURE_COLS].values, df["label"].values
        #X_tr, y_tr, X_te, y_te = X[:split], y[:split], X[split:], y[split:]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.1, random_state=42
        )
        print(f"  [{tf_key}] Train dist: {y_tr.shape}")
        print(f"  [{tf_key}] Test  dist: {y_te.shape}")

        model = make_model()
        model.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, model.predict(X_te))
        print(f"  [{tf_key}] Holdout accuracy: {acc:.4f}")
        print(classification_report(y_te, model.predict(X_te), digits=3))
        top = sorted(zip(FEATURE_COLS, model.feature_importances_), key=lambda x: -x[1])[:6]
        print(f"  [{tf_key}] Top features: {top}")

        with _model_lock:
            st.update({
                "model": model, "features": list(FEATURE_COLS),
                "last_trained": datetime.now(), "error": None,
                "train_accuracy": float(acc),
                "n_train_rows": len(X_tr), "n_test_rows": len(X_te),
            })
        print(f"[{datetime.now():%H:%M:%S}] ✓ {tf_key} model ready")

    except Exception as exc:
        import traceback; traceback.print_exc()
        print(f"[{datetime.now():%H:%M:%S}] ✗ {tf_key} failed: {exc}")
        with _model_lock: st["error"] = str(exc)
    finally:
        with _model_lock: st["training"] = False

def _schedule_tf(tf_key):
    interval = RETRAIN_INTERVAL[tf_key]
    while True:
        start = time.monotonic()
        with _model_lock: MODELS[tf_key]["training"] = True
        _run_training(tf_key)
        elapsed = time.monotonic() - start
        sleep_s = max(0, interval * 60 - elapsed)
        nxt = datetime.now() + timedelta(seconds=sleep_s)
        with _model_lock: MODELS[tf_key]["next_train_at"] = nxt
        print(f"[{tf_key}] next retrain at {nxt:%Y-%m-%d %H:%M:%S} "
              f"(in {sleep_s/60:.1f} min)")
        time.sleep(sleep_s)

def init_mt5():
    if not mt5.initialize(args.terminal):
        print("MT5 init failed:", mt5.last_error()); mt5.shutdown(); raise SystemExit(1)
    print(f"  Equity: {mt5.account_info().equity}")
    print(f"  Terminal: {mt5.terminal_info().path}")

# ─────────────────────────────────────────────
# Per-TF prediction helper
# ─────────────────────────────────────────────
def _predict_tf(tf_key):
    with _model_lock:
        st = MODELS[tf_key]
        model, feats = st["model"], st["features"]
        training_in_progress = st["training"]

    if model is None:
        return {
            "ready": False, "prediction": 0, "raw_argmax": 0,
            "probabilities": {"hold": 1.0, "buy": 0.0, "sell": 0.0},
            "confidence": 0.0,
            "training_in_progress": training_in_progress,
            "bar_time": None, "bar_time_str": "—", "error": "model_not_ready",
        }

    try:
        bars = fetch_rates(args.symbol, TF_MAP[tf_key],
                           count=max(200, args.n_prev))
        bars = bars.sort_values("time").reset_index(drop=True)
        feats_df = engineer_features(bars)
        last = feats_df.iloc[[-1]]

        missing = [c for c in feats if c not in last.columns or last[c].isna().any()]
        if missing:
            return {
                "ready": True, "prediction": 0, "raw_argmax": 0,
                "probabilities": {"hold": 1.0, "buy": 0.0, "sell": 0.0},
                "confidence": 0.0,
                "training_in_progress": training_in_progress,
                "bar_time": int(bars["time"].iloc[-1]),
                "bar_time_str": datetime.fromtimestamp(int(bars["time"].iloc[-1]),
                                                        tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
                "error": f"insufficient_features:{missing}",
            }

        proba = model.predict_proba(last[feats].values)[0]
        pm = {int(c): float(p) for c, p in zip(model.classes_, proba)}
        ph, pb, ps = pm.get(0, 0.0), pm.get(1, 0.0), pm.get(2, 0.0)
        raw = max(pm.items(), key=lambda kv: kv[1])[0]
        conf = max(ph, pb, ps)

        bt = int(bars["time"].iloc[-1])
        return {
            "ready": True, "prediction": raw, "raw_argmax": raw,
            "probabilities": {"hold": round(ph, 4), "buy": round(pb, 4), "sell": round(ps, 4)},
            "confidence": float(conf),
            "training_in_progress": training_in_progress,
            "bar_time": bt,
            "bar_time_str": datetime.fromtimestamp(bt, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "error": None,
        }

    except Exception as e:
        import traceback; traceback.print_exc()
        return {
            "ready": False, "prediction": 0, "raw_argmax": 0,
            "probabilities": {"hold": 1.0, "buy": 0.0, "sell": 0.0},
            "confidence": 0.0,
            "training_in_progress": training_in_progress,
            "bar_time": None, "bar_time_str": "—", "error": f"exception:{e}",
        }

def _predict_history_tf(tf_key, count):
    with _model_lock:
        st = MODELS[tf_key]
        model, features = st["model"], st["features"]
        training_in_progress = st["training"]

    if model is None or features is None:
        raise RuntimeError(f"{tf_key} model_not_ready")

    warmup_bars = max(100, args.n_prev - 1)
    bars = fetch_rates(args.symbol, TF_MAP[tf_key], count=count + warmup_bars)
    bars = bars.sort_values("time").reset_index(drop=True)
    features_df = engineer_features(bars)
    valid = features_df.dropna(subset=features).tail(count).reset_index(drop=True)
    if valid.empty:
        raise ValueError(f"No usable {tf_key} bars for history prediction")

    probabilities = model.predict_proba(valid[features].values)
    class_indices = np.argmax(probabilities, axis=1)
    raw_predictions = model.classes_[class_indices].astype(np.int8)
    confidence = probabilities[np.arange(len(probabilities)), class_indices]
    return (valid["time"].to_numpy(dtype=np.int64), raw_predictions,
            confidence, training_in_progress)

# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────
def _model_info(tf_key):
    with _model_lock:
        st = MODELS[tf_key]
        last_trained = st["last_trained"]
        train_accuracy = st["train_accuracy"]
        n_train_rows = st["n_train_rows"]
        n_test_rows = st["n_test_rows"]
    return {
        "last_trained": last_trained.strftime("%Y-%m-%d %H:%M:%S")
                        if last_trained else None,
        "train_accuracy": round(float(train_accuracy or 0.0), 4),
        "n_train_rows": n_train_rows,
        "n_test_rows": n_test_rows,
        "retrain_interval_mins": RETRAIN_INTERVAL[tf_key],
    }

def _clean_calendar_text(value):
    if value is None:
        return ""
    text = str(value).replace("\u200b", "").replace("\xa0", " ")
    return " ".join(text.split())

def _calendar_number(value):
    match = CALENDAR_VALUE_PATTERN.search(value.replace(",", ""))
    return float(match.group(0)) if match else None

def _classify_gold_bias(currency, name, actual, forecast):
    event_name = name.lower()
    higher_is_weaker = (
        "unemployment rate", "unemployment change", "jobless claims",
        "initial claims", "continuing claims", "unemployment claims",
        "layoffs",
    )
    higher_is_stronger = (
        "employment", "payroll", "nonfarm", " nfp", "job openings",
        "jolts", "hourly earnings", "wage", "retail sales", "gdp",
        "pmi", "purchasing managers", "ism", "consumer price", "cpi",
        "pce", "inflation", "producer price", "ppi", "industrial production",
        "durable goods", "housing starts", "building permits",
        "consumer confidence", "consumer sentiment",
    )
    if any(term in event_name for term in higher_is_weaker):
        higher_is_currency_strength = False
    elif any(term in event_name for term in higher_is_stronger):
        higher_is_currency_strength = True
    else:
        return "unknown", "event type has no configured interpretation"

    actual_number = _calendar_number(actual)
    forecast_number = _calendar_number(forecast)
    if actual_number is None or forecast_number is None:
        return "unknown", "actual or forecast is unavailable"
    if actual_number == forecast_number:
        return "neutral", "actual matched forecast"

    surprise_is_positive = actual_number > forecast_number
    currency_is_stronger = (surprise_is_positive == higher_is_currency_strength)
    gold_is_bullish = currency_is_stronger if currency != "USD" else not currency_is_stronger
    bias = "bullish" if gold_is_bullish else "bearish"
    return bias, "actual " + ("above" if surprise_is_positive else "below") + " forecast"

def _fetch_gold_calendar():
    now = datetime.now(timezone.utc)
    start = (now - timedelta(days=7)).replace(hour=0, minute=0, second=0, microsecond=0)
    end = (now + timedelta(days=7)).replace(hour=23, minute=59, second=59, microsecond=0)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"
        ),
        "Referer": CALENDAR_URL,
        "X-Requested-With": "XMLHttpRequest",
    }

    with requests.Session() as session:
        landing = session.get(CALENDAR_URL, headers=headers, timeout=15)
        landing.raise_for_status()
        response = session.post(
            CALENDAR_URL + "/content",
            data={
                "date_mode": "0",
                "from": start.strftime("%Y-%m-%dT%H:%M:%S"),
                "to": end.strftime("%Y-%m-%dT%H:%M:%S"),
                "importance": "8",
                "currencies": "262143",
            },
            headers=headers,
            timeout=20,
        )
        response.raise_for_status()
        source_events = response.json()

    if not isinstance(source_events, list):
        raise ValueError("MQL5 calendar returned an unexpected response")

    events = []
    skipped = 0
    for source in source_events:
        if not isinstance(source, dict):
            skipped += 1
            continue
        currency = _clean_calendar_text(source.get("CurrencyCode")).upper()
        if (str(source.get("Importance", "")).lower() != "high"
                or currency not in GOLD_RELEVANT_CURRENCIES):
            continue
        try:
            release_time = datetime.fromtimestamp(
                float(source["ReleaseDate"]) / 1000, tz=timezone.utc
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            skipped += 1
            continue

        local_time = release_time.astimezone(UTC_PLUS_ONE)
        event_name = _clean_calendar_text(source.get("EventName"))
        actual = _clean_calendar_text(source.get("ActualValue"))
        forecast = _clean_calendar_text(source.get("ForecastValue"))
        gold_bias, bias_reason = _classify_gold_bias(
            currency, event_name, actual, forecast
        )
        events.append({
            "time_utc": release_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "release_epoch": int(release_time.timestamp()),
            "date_utc_plus_1": local_time.strftime("%Y-%m-%d"),
            "time_utc_plus_1": local_time.strftime("%H:%M"),
            "currency": currency,
            "name": event_name,
            "actual": actual,
            "forecast": forecast,
            "previous": _clean_calendar_text(source.get("PreviousValue")),
            "gold_bias": gold_bias,
            "bias_reason": bias_reason,
            "_release_time": release_time,
            "_local_date": local_time.date(),
        })

    if skipped:
        print(f"[Calendar] Skipped {skipped} malformed MQL5 calendar entries")
    events.sort(key=lambda event: event["_release_time"])
    today = now.astimezone(UTC_PLUS_ONE).date()
    today_events = [event for event in events if event["_local_date"] == today]
    upcoming_today = [event for event in today_events if event["_release_time"] >= now]
    current = upcoming_today[0] if upcoming_today else (
        today_events[-1] if today_events else None
    )

    def public_event(event):
        if event is None:
            return None
        return {
            key: value for key, value in event.items()
            if key not in {"_release_time", "_local_date"}
        }

    if current is None:
        previous_events = [event for event in events if event["_local_date"] < today]
        next_events = [event for event in events if event["_local_date"] > today]
        previous = previous_events[-1] if previous_events else None
        next_event = next_events[0] if next_events else None
    else:
        current_index = events.index(current)
        previous = events[current_index - 1] if current_index > 0 else None
        next_event = events[current_index + 1] if current_index + 1 < len(events) else None

    return {
        "previous": public_event(previous),
        "current": public_event(current),
        "next": public_event(next_event),
        "updated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

def _calendar_refresh_loop():
    while True:
        try:
            result = _fetch_gold_calendar()
            with _calendar_lock:
                _calendar_cache.update(result)
                _calendar_cache["error"] = None
            print("[Calendar] MQL5 high-impact gold events refreshed")
        except Exception as exc:
            with _calendar_lock:
                _calendar_cache["error"] = str(exc)
            print(f"[Calendar] MQL5 update failed: {exc}")
        time.sleep(CALENDAR_REFRESH_SECONDS)

@app.route("/economic-calendar", methods=["GET"])
def economic_calendar():
    with _calendar_lock:
        result = dict(_calendar_cache)
    result["ok"] = result["updated_at"] is not None
    result["stale"] = result["ok"] and result["error"] is not None
    result["currencies"] = sorted(GOLD_RELEVANT_CURRENCIES)
    return jsonify(result), 200

@app.route("/predict", methods=["GET"])
def predict_one():
    tf = request.args.get("timeframe", "M15").upper()
    if tf not in MODELS:
        return jsonify({"error": f"unknown timeframe {tf}"}), 400
    r = _predict_tf(tf)
    r["timeframe"] = tf
    r["symbol"]    = args.symbol
    r["model_info"] = _model_info(tf)
    return jsonify(r), 200

@app.route("/predict_history", methods=["GET"])
def predict_history():
    tf = request.args.get("timeframe", "M15").upper()
    if tf != "M15":
        return jsonify({"error": "historical chart predictions are available for M15 only"}), 400

    try:
        count = int(request.args.get("count", 500))
    except ValueError:
        return jsonify({"error": "count must be an integer"}), 400
    if count < 1 or count > 2000:
        return jsonify({"error": "count must be between 1 and 2000"}), 400

    try:
        m15_times, m15_predictions, m15_confidence, m15_training = (
            _predict_history_tf("M15", count)
        )

        signals = []
        buy_count = sell_count = 0
        for bar_time, prediction, confidence in zip(
                m15_times, m15_predictions, m15_confidence):
            signal = int(prediction)
            if signal == 1:
                buy_count += 1
            elif signal == 2:
                sell_count += 1
            if signal:
                signals.append({
                    "time": int(bar_time),
                    "signal": signal,
                    "confidence": float(confidence),
                })

        return jsonify({
            "symbol": args.symbol,
            "timeframe": "M15",
            "requested_bars": count,
            "evaluated_bars": len(m15_times),
            "buy_count": buy_count,
            "sell_count": sell_count,
            "training_in_progress": {"M15": m15_training},
            "model_info": {"M15": _model_info("M15")},
            "signals": signals,
        }), 200
    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"history_prediction_failed:{exc}"}), 500

@app.route("/training/status", methods=["GET"])
def training_status():
    now = datetime.now()
    out = {}
    with _model_lock:
        for k in MODEL_KEYS:
            st = MODELS[k]; nxt = st["next_train_at"]
            remaining = ("training…" if st["training"]
                         else str(timedelta(seconds=int(max(0, (nxt - now).total_seconds()))))
                              if nxt else "N/A")
            out[k] = {
                "training_in_progress": st["training"],
                "model_ready": st["model"] is not None,
                "last_trained_at": st["last_trained"].strftime("%Y-%m-%d %H:%M:%S")
                                   if st["last_trained"] else None,
                "next_train_at": nxt.strftime("%Y-%m-%d %H:%M:%S") if nxt else None,
                "time_until_retrain": remaining,
                "last_error": st["error"],
                "train_accuracy": st["train_accuracy"],
                "n_train_rows": st["n_train_rows"],
                "n_test_rows": st["n_test_rows"],
                "retrain_interval_mins": RETRAIN_INTERVAL[k],
            }
    return jsonify({
        "default_retrain_interval_mins": args.retrain_interval,
        "models": out,
    }), 200

@app.route("/health", methods=["GET"])
def health():
    with _model_lock:
        ready = [k for k in MODEL_KEYS if MODELS[k]["model"] is not None]
    return jsonify({"status": "healthy",
                    "ready_timeframes": ready,
                    "all_ready": len(ready) == len(MODEL_KEYS)}), 200

@app.route("/model", methods=["GET"])
def model_info():
    out = {}
    with _model_lock:
        for k in MODEL_KEYS:
            st = MODELS[k]
            out[k] = {
                "timeframe": k,
                "features": list(FEATURE_COLS),
                "feature_count": len(FEATURE_COLS),
                "model_ready": st["model"] is not None,
                "last_trained_at": st["last_trained"].strftime("%Y-%m-%d %H:%M:%S")
                                   if st["last_trained"] else None,
                "train_accuracy": st["train_accuracy"],
            }
    return jsonify({"symbol": args.symbol, "models": out}), 200

@app.route("/test", methods=["GET"])
def test():
    return "M15 prediction server running.", 200

# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(f"  M15 ML Server — {args.symbol}")
    print(f"  M15 retrain interval: {RETRAIN_INTERVAL['M15']} min")
    print("=" * 60)
    init_mt5()

    for tf in MODEL_KEYS:
        t = threading.Thread(target=_schedule_tf, args=(tf,),
                             daemon=True, name=f"Trainer-{tf}")
        t.start()

    calendar_thread = threading.Thread(
        target=_calendar_refresh_loop, daemon=True, name="EconomicCalendar"
    )
    calendar_thread.start()

    app.run(host="0.0.0.0", port=args.port, debug=False)

    # Quick test:
    #   curl "http://127.0.0.1:3457/predict?timeframe=M15"
    #   curl "http://127.0.0.1:3457/training/status"