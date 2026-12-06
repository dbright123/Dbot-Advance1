# mds2.py — dual-timeframe server (H1 trend + M5 entry)
import argparse
import re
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

# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Dual-TF ML prediction server (H1 trend + M5 entry)")
parser.add_argument("--terminal", default=r"C:\Program Files\MetaTrader 5\terminal64.exe")
parser.add_argument("--symbol", default="XAUUSDc")
parser.add_argument("--port", type=int, default=3457)
parser.add_argument("--retrain-interval", type=int, default=120,
                    help="Minutes between retrains for BOTH timeframes (default 120)")
parser.add_argument("--h1-retrain-interval", type=int, default=None,
                    help="Optional H1-only override for retrain interval")
parser.add_argument("--m5-retrain-interval", type=int, default=None,
                    help="Optional M5-only override for retrain interval")
parser.add_argument("--n_jobs", type=int, default=8)
parser.add_argument("--cost", type=float, default=0.40, help="Spread+slippage in price units")
parser.add_argument("--horizon", type=int, default=10,
                    help="Bars to look forward for triple-barrier (same # bars on each TF)")
parser.add_argument("--min-confidence", type=float, default=0.35,
                    help="Below this max-prob per timeframe, that TF falls back to HOLD")
args = parser.parse_args()

# Per-TF retrain interval resolution
RETRAIN_INTERVAL = {
    "H1": args.h1_retrain_interval or args.retrain_interval,
    "M5": args.m5_retrain_interval or args.retrain_interval,
}

app = Flask(__name__)
CORS(app)

MODEL_KEYS = ["H1", "M5"]
TF_MAP = {"H1": mt5.TIMEFRAME_H1, "M5": mt5.TIMEFRAME_M5}

FEATURE_COLS = [
    "ret1", "ret3", "ret5", "ret10",
    "atr_pct", "vol_of_vol",
    "dist20", "dist50", "rsi",
    "vol_ratio", "body", "up_wick", "dn_wick",
    "hour", "day_of_week",
]

PRED_NAME = {0: "HOLD", 1: "BUY", 2: "SELL"}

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
CALENDAR_REFRESH_SECONDS = 60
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
# Feature engineering (identical to training notebook)
# ─────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    f = df.copy()
    h, l, c = f["high"], f["low"], f["close"]

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr"] = tr.rolling(14, min_periods=14).mean()

    f["sma20"] = c.rolling(20).mean()
    f["sma50"] = c.rolling(50).mean()
    f["dist20"] = (c - f["sma20"]) / f["atr"]
    f["dist50"] = (c - f["sma50"]) / f["atr"]

    d  = c.diff()
    up = d.clip(lower=0).rolling(14).mean()
    dn = (-d.clip(upper=0)).rolling(14).mean()
    f["rsi"] = 100 - 100 / (1 + up / (dn + 1e-9))

    f["vol_ratio"]  = f["volume"] / f["volume"].rolling(20).mean()
    f["atr_pct"]    = f["atr"] / c
    f["vol_of_vol"] = f["atr_pct"] / f["atr_pct"].rolling(50).mean()

    rng = (h - l).replace(0, np.nan)
    body_top = c.where(c > f["open"], f["open"])
    body_bot = c.where(c < f["open"], f["open"])
    f["body"]    = (c - f["open"]).abs() / rng
    f["up_wick"] = (h - body_top) / rng
    f["dn_wick"] = (body_bot - l) / rng

    for k in (1, 3, 5, 10):
        f[f"ret{k}"] = c.pct_change(k)
    return f

def label_triple_barrier(df, horizon, up_mult, dn_mult, cost):
    df = df.copy()
    n = len(df)
    closes, highs, lows, atrs = df["close"].values, df["high"].values, df["low"].values, df["atr"].values
    labels = np.zeros(n, dtype=np.int8)
    for i in range(n):
        if i + horizon >= n: continue
        a = atrs[i]
        if not np.isfinite(a) or a <= 0: continue
        entry = closes[i]
        up, dn = entry + up_mult * a + cost, entry - dn_mult * a - cost
        fh = highs[i + 1 : i + 1 + horizon]
        fl = lows [i + 1 : i + 1 + horizon]
        hu = np.where(fh >= up)[0]; hd = np.where(fl <= dn)[0]
        tu = hu[0] if hu.size else None
        td = hd[0] if hd.size else None
        if   tu is not None and (td is None or tu <= td): labels[i] = 1
        elif td is not None and (tu is None or td < tu): labels[i] = 2
    df["label"] = labels
    return df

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
        df = fetch_rates(args.symbol, TF_MAP[tf_key], count=500_000)
        df = df.sort_values("time").reset_index(drop=True)
        df = add_calendar(df)
        df = engineer_features(df)
        df = label_triple_barrier(df, args.horizon, 1.5, 1.5, args.cost)
        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_COLS + ["label"])
        df = df.iloc[:-args.horizon].reset_index(drop=True)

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
            "confidence": 1.0, "threshold_met": True,
            "training_in_progress": training_in_progress,
            "bar_time": None, "bar_time_str": "—", "error": "model_not_ready",
        }

    try:
        bars = fetch_rates(args.symbol, TF_MAP[tf_key], count=200)
        bars = bars.sort_values("time").reset_index(drop=True)
        bars = add_calendar(bars)
        feats_df = engineer_features(bars)
        last = feats_df.iloc[[-1]]

        missing = [c for c in feats if c not in last.columns or last[c].isna().any()]
        if missing:
            return {
                "ready": True, "prediction": 0, "raw_argmax": 0,
                "probabilities": {"hold": 1.0, "buy": 0.0, "sell": 0.0},
                "confidence": 1.0, "threshold_met": True,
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

        if conf < args.min_confidence:
            final, met = 0, False
        else:
            final, met = raw, True

        bt = int(bars["time"].iloc[-1])
        return {
            "ready": True, "prediction": final, "raw_argmax": raw,
            "probabilities": {"hold": round(ph, 4), "buy": round(pb, 4), "sell": round(ps, 4)},
            "confidence": round(conf, 4), "threshold_met": met,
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
            "confidence": 1.0, "threshold_met": True,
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

    warmup_bars = 100
    bars = fetch_rates(args.symbol, TF_MAP[tf_key], count=count + warmup_bars)
    bars = bars.sort_values("time").reset_index(drop=True)
    bars = add_calendar(bars)
    features_df = engineer_features(bars)
    valid = features_df.dropna(subset=features).tail(count).reset_index(drop=True)
    if valid.empty:
        raise ValueError(f"No usable {tf_key} bars for history prediction")

    probabilities = model.predict_proba(valid[features].values)
    class_indices = np.argmax(probabilities, axis=1)
    raw_predictions = model.classes_[class_indices].astype(np.int8)
    confidence = probabilities[np.arange(len(probabilities)), class_indices]
    predictions = np.where(confidence >= args.min_confidence,
                           raw_predictions, 0).astype(np.int8)
    return valid["time"].to_numpy(dtype=np.int64), predictions, training_in_progress

# ─────────────────────────────────────────────
# Combined-signal logic (trend filter mode)
# ─────────────────────────────────────────────
def combine_signals(h1, m5):
    """
    STRICT trend-filter:
      signal=1 LONG  only when H1=BUT AND M5=BUY  (both post-gate)
      signal=2 SHORT only when H1=SELL AND M5=SELL
      otherwise signal=0 (no NEW entry — EA decides whether to keep or close)
    """
    h1p = h1["prediction"]; m5p = m5["prediction"]
    trend_lbl = PRED_NAME.get(h1p, "?")
    entry_lbl = PRED_NAME.get(m5p, "?")

    if h1p == 1 and m5p == 1:
        return {"trend": h1p, "entry": m5p, "signal": 1,
                "trend_label": trend_lbl, "entry_label": entry_lbl,
                "signal_label": "LONG",
                "reason": f"H1={trend_lbl} + M5={entry_lbl} → LONG"}
    if h1p == 2 and m5p == 2:
        return {"trend": h1p, "entry": m5p, "signal": 2,
                "trend_label": trend_lbl, "entry_label": entry_lbl,
                "signal_label": "SHORT",
                "reason": f"H1={trend_lbl} + M5={entry_lbl} → SHORT"}
    if h1p == 0 and m5p == 0:
        return {"trend": h1p, "entry": m5p, "signal": 0,
                "trend_label": trend_lbl, "entry_label": entry_lbl,
                "signal_label": "HOLD",
                "reason": "H1=HOLD + M5=HOLD → HOLD"}
    return {"trend": h1p, "entry": m5p, "signal": 0,
            "trend_label": trend_lbl, "entry_label": entry_lbl,
            "signal_label": "HOLD",
            "reason": f"H1={trend_lbl} vs M5={entry_lbl} → mismatch → HOLD"}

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
    tf = request.args.get("timeframe", "H1").upper()
    if tf not in MODELS:
        return jsonify({"error": f"unknown timeframe {tf}"}), 400
    r = _predict_tf(tf)
    r["timeframe"] = tf
    r["symbol"]    = args.symbol
    r["min_confidence"] = args.min_confidence
    r["model_info"] = _model_info(tf)
    return jsonify(r), 200

@app.route("/predict_both", methods=["GET"])
def predict_both():
    h1 = _predict_tf("H1")
    m5 = _predict_tf("M5")
    h1["model_info"] = _model_info("H1")
    m5["model_info"] = _model_info("M5")
    combined = combine_signals(h1, m5)
    return jsonify({
        "symbol": args.symbol,
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "min_confidence": args.min_confidence,
        "H1": h1,
        "M5": m5,
        "combined": combined,
    }), 200

@app.route("/predict_history", methods=["GET"])
def predict_history():
    tf = request.args.get("timeframe", "M5").upper()
    if tf != "M5":
        return jsonify({"error": "historical chart predictions are available for M5 only"}), 400

    try:
        count = int(request.args.get("count", 500))
    except ValueError:
        return jsonify({"error": "count must be an integer"}), 400
    if count < 1 or count > 2000:
        return jsonify({"error": "count must be between 1 and 2000"}), 400

    try:
        m5_times, m5_predictions, m5_training = _predict_history_tf("M5", count)
        h1_count = int(np.ceil(count * 5 / 60)) + 60
        h1_times, h1_predictions, h1_training = _predict_history_tf("H1", h1_count)

        h1_close_times = h1_times + 60 * 60
        m5_close_times = m5_times + 5 * 60
        h1_indices = np.searchsorted(h1_close_times, m5_close_times, side="right") - 1

        signals = []
        buy_count = sell_count = 0
        for i, h1_index in enumerate(h1_indices):
            if h1_index < 0:
                continue
            m5_prediction = int(m5_predictions[i])
            h1_prediction = int(h1_predictions[h1_index])
            signal = m5_prediction if m5_prediction == h1_prediction else 0
            if signal == 1:
                buy_count += 1
            elif signal == 2:
                sell_count += 1
            if signal:
                signals.append({"time": int(m5_times[i]), "signal": signal})

        return jsonify({
            "symbol": args.symbol,
            "timeframe": "M5",
            "requested_bars": count,
            "evaluated_bars": len(m5_times),
            "buy_count": buy_count,
            "sell_count": sell_count,
            "training_in_progress": {
                "H1": h1_training,
                "M5": m5_training,
            },
            "model_info": {
                "H1": _model_info("H1"),
                "M5": _model_info("M5"),
            },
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
        "min_confidence": args.min_confidence,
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
    return "Dual-TF server running (H1 trend + M5 entry).", 200

# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(f"  Dual-TF ML Server — {args.symbol}")
    print(f"  H1 retrain interval: {RETRAIN_INTERVAL['H1']} min")
    print(f"  M5 retrain interval: {RETRAIN_INTERVAL['M5']} min")
    print(f"  Min confidence per TF: {args.min_confidence}")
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
    #   curl "http://127.0.0.1:3457/predict_both"
    #   curl "http://127.0.0.1:3457/training/status"