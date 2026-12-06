import yfinance as yf

# Adaptive model weights (self-updates after backtesting discrepancies)
MODEL_PARAMS = {
    "momentum_weight": 0.40,
    "sentiment_multiplier": 5.00,
    "last_accuracy_pct": None,
    "calibration_note": "Initial baseline weights active"
}

def run_backtest_and_calibrate(symbol: str, current_sentiment: float) -> dict:
    """
    Runs a 30-day rolling direction backtest on historical price action.
    If directional hit-rate < 60%, automatically recalibrates model weights.
    """
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="1mo")

    if len(hist) < 8:
        return {
            "symbol": symbol,
            "tested_windows": 0,
            "directional_accuracy_pct": 0.0,
            "cumulative_strategy_return_pct": 0.0,
            "self_updated": False,
            "active_params": MODEL_PARAMS
        }

    closes = [float(p) for p in hist["Close"]]
    correct_calls = 0
    total_windows = 0
    strategy_return = 0.0

    # Walk-forward evaluation across historical windows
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

    # Self-updating feedback loop: adjust weights if historical accuracy lags
    if accuracy < 60.0 and total_windows >= 5:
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