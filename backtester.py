import yfinance as yf

MODEL_PARAMS = {
    "momentum_weight": 0.40,
    "sentiment_multiplier": 5.00,
    "last_accuracy_pct": None,
    "calibration_note": "Initial baseline weights active"
}

def run_backtest_and_calibrate(symbol: str, current_sentiment: float, preloaded_closes: list = None) -> dict:
    closes = preloaded_closes
    if not closes:
        try:
            hist = yf.Ticker(symbol).history(period="1mo")
            closes = [float(p) for p in hist["Close"]] if not hist.empty else []
        except Exception:
            closes = []

    if len(closes) < 6:
        return {
            "symbol": symbol,
            "tested_windows": 0,
            "directional_accuracy_pct": 0.0,
            "cumulative_strategy_return_pct": 0.0,
            "self_updated": False,
            "active_params": MODEL_PARAMS.copy()
        }

    correct_calls = 0
    total_windows = 0
    strategy_return = 0.0

    for i in range(3, len(closes) - 1):
        prior_momentum = ((closes[i] - closes[i - 3]) / closes[i - 3]) * 100
        predicted_move = (prior_momentum * MODEL_PARAMS["momentum_weight"]) + (
            current_sentiment * MODEL_PARAMS["sentiment_multiplier"]
        )
        actual_next_move = ((closes[i + 1] - closes[i]) / closes[i]) * 100

        if (predicted_move >= 0 and actual_next_move >= 0) or (predicted_move < 0 and actual_next_move < 0):
            correct_calls += 1
            strategy_return += abs(actual_next_move)
        else:
            strategy_return -= abs(actual_next_move) * 0.5

        total_windows += 1

    accuracy = round((correct_calls / total_windows) * 100, 1) if total_windows > 0 else 0.0
    self_updated = False

    if accuracy < 60.0 and total_windows >= 4:
        MODEL_PARAMS["momentum_weight"] = round(max(0.15, MODEL_PARAMS["momentum_weight"] - 0.05), 2)
        MODEL_PARAMS["sentiment_multiplier"] = round(min(7.50, MODEL_PARAMS["sentiment_multiplier"] + 0.40), 2)
        MODEL_PARAMS["calibration_note"] = (
            f"Auto-recalibrated on {symbol} (Accuracy {accuracy}% < 60%): "
            f"shifted weight toward NLP sentiment ({MODEL_PARAMS['sentiment_multiplier']}x)"
        )
        self_updated = True
    else:
        MODEL_PARAMS["calibration_note"] = f"Weights validated on {symbol} ({accuracy}% hit-rate)"

    MODEL_PARAMS["last_accuracy_pct"] = accuracy

    return {
        "symbol": symbol,
        "tested_windows": total_windows,
        "directional_accuracy_pct": accuracy,
        "cumulative_strategy_return_pct": round(strategy_return, 2),
        "self_updated": self_updated,
        "active_params": MODEL_PARAMS.copy()
    }
