import math
import os
import traceback
import urllib.parse
from datetime import datetime, timedelta

import feedparser
import networkx as nx
import nltk
import yfinance as yf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Configure writable NLTK directory for Render cloud containers
NLTK_DATA_DIR = "/tmp/nltk_data"
os.makedirs(NLTK_DATA_DIR, exist_ok=True)
if NLTK_DATA_DIR not in nltk.data.path:
    nltk.data.path.insert(0, NLTK_DATA_DIR)

try:
    nltk.download("vader_lexicon", download_dir=NLTK_DATA_DIR, quiet=True)
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
except Exception:
    sia = None

from extractor import extract_entities_from_headlines
from backtester import run_backtest_and_calibrate, MODEL_PARAMS

app = FastAPI(title="FinTrack Predict & Graph API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

market_graph = nx.Graph()
relationships = [
    ("RELIANCE.NS", "ONGC.NS", 0.75, "Energy & Refining"),
    ("RELIANCE.NS", "BHARTIARTL.NS", 0.60, "Telecom Competition"),
    ("TCS.NS", "INFY.NS", 0.85, "IT Services Sector"),
    ("TCS.NS", "WIPRO.NS", 0.80, "IT Services Sector"),
    ("HDFCBANK.NS", "ICICIBANK.NS", 0.82, "Private Banking"),
    ("TATASTEEL.NS", "JSWSTEEL.NS", 0.85, "Metals & Mining"),
]
for src, dst, weight, relation in relationships:
    market_graph.add_edge(src, dst, weight=weight, relation=relation)

FALLBACK_PRICES = {
    "RELIANCE.NS": [1365.0, 1358.4, 1361.2, 1349.8, 1344.5, 1338.0, 1341.6],
    "TCS.NS": [4120.0, 4145.5, 4132.0, 4168.4, 4185.0, 4192.5, 4210.0],
    "HDFCBANK.NS": [1740.0, 1748.2, 1755.0, 1762.4, 1758.9, 1771.0, 1778.5],
    "TATASTEEL.NS": [148.2, 146.9, 147.5, 145.8, 146.4, 148.0, 149.1],
    "ONGC.NS": [254.0, 256.2, 255.1, 258.4, 259.0, 260.5, 261.8],
    "BHARTIARTL.NS": [1580.0, 1592.0, 1588.5, 1604.0, 1612.5, 1618.0, 1624.0],
    "INFY.NS": [1860.0, 1872.0, 1868.5, 1884.0, 1891.0, 1898.5, 1905.0],
    "WIPRO.NS": [292.0, 294.5, 293.8, 296.0, 298.2, 299.5, 301.0],
    "ICICIBANK.NS": [1295.0, 1302.0, 1299.5, 1310.0, 1316.5, 1321.0, 1326.0],
    "JSWSTEEL.NS": [965.0, 958.0, 962.5, 955.0, 960.0, 968.5, 974.0],
}

portfolio = {
    "cash_balance": 1000.0,
    "holdings": {},
    "trade_history": []
}

class TradeOrder(BaseModel):
    symbol: str
    action: str
    quantity: int

def score_headline(text: str) -> float:
    if sia is not None:
        return sia.polarity_scores(text)["compound"]
    pos_words = {"surge", "gain", "rise", "profit", "growth", "bullish", "up", "high", "buy", "strong", "beat"}
    neg_words = {"drop", "fall", "loss", "decline", "bearish", "down", "low", "sell", "weak", "crash", "cut"}
    tokens = {w.strip(".,!?:;\"'()").lower() for w in text.split()}
    diff = len(tokens & pos_words) - len(tokens & neg_words)
    return max(-1.0, min(1.0, round(diff * 0.25, 3)))

def fetch_price_series(symbol: str):
    """Fetches Yahoo Finance history and strips any NaN values so JSON serialization never fails."""
    try:
        hist = yf.Ticker(symbol).history(period="1mo")
        if hist is not None and not hist.empty and "Close" in hist:
            clean_close = hist["Close"].dropna()
            valid_pairs = [
                (idx.strftime("%d %b"), round(float(val), 2))
                for idx, val in zip(clean_close.index, clean_close.tolist())
                if math.isfinite(float(val)) and float(val) > 0
            ]
            if len(valid_pairs) >= 2:
                dates = [d for d, _ in valid_pairs[-7:]]
                closes = [p for _, p in valid_pairs]
                return dates, closes
    except Exception:
        pass

    if symbol in FALLBACK_PRICES:
        prices = FALLBACK_PRICES[symbol]
        today = datetime.now()
        dates = [(today - timedelta(days=(6 - i))).strftime("%d %b") for i in range(7)]
        return dates, prices
    return [], []

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

@app.get("/api/analyze/{symbol}")
def analyze_asset(symbol: str):
    try:
        symbol = symbol.upper().strip()
        if "." not in symbol and "-" not in symbol:
            symbol = f"{symbol}.NS"

        history_dates, full_closes = fetch_price_series(symbol)
        if not full_closes:
            return {"error": f"No market data found for {symbol}. Try RELIANCE.NS, TCS.NS, HDFCBANK.NS, or ONGC.NS."}

        recent_7d = full_closes[-7:]
        current_price = recent_7d[-1]
        prev_price = recent_7d[0]
        change_pct = round(((current_price - prev_price) / prev_price) * 100, 2) if prev_price else 0.0

        clean_name = symbol.replace(".NS", "").replace(".BO", "")
        query = urllib.parse.quote(f"{clean_name} stock news")
        rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"

        headlines = []
        total_score = 0.0
        try:
            feed = feedparser.parse(rss_url)
            for entry in feed.entries[:6]:
                score = score_headline(entry.title)
                total_score += score
                headlines.append({"title": entry.title, "sentiment_score": round(score, 3)})
        except Exception:
            pass

        avg_sentiment = round(total_score / len(headlines), 2) if headlines else 0.0

        try:
            backtest_report = run_backtest_and_calibrate(symbol, avg_sentiment, preloaded_closes=full_closes)
        except Exception:
            backtest_report = {
                "symbol": symbol,
                "tested_windows": 0,
                "directional_accuracy_pct": 0.0,
                "self_updated": False,
                "active_params": MODEL_PARAMS.copy()
            }

        projected_change = round(
            (change_pct * MODEL_PARAMS["momentum_weight"]) + (avg_sentiment * MODEL_PARAMS["sentiment_multiplier"]),
            2
        )
        predicted_price = round(current_price * (1 + projected_change / 100), 2)

        try:
            extracted_entities = extract_entities_from_headlines(headlines, exclude_symbol=symbol)
        except Exception:
            extracted_entities = []

        for ent in extracted_entities:
            peer = ent["symbol"]
            if not market_graph.has_edge(symbol, peer):
                market_graph.add_edge(symbol, peer, weight=0.55, relation="Live News Co-Mention")

        connected_nodes = []
        if symbol in market_graph:
            for neighbor in market_graph.neighbors(symbol):
                edge_data = market_graph[symbol][neighbor]
                propagated_impact = round(projected_change * edge_data["weight"], 2)
                connected_nodes.append({
                    "symbol": neighbor,
                    "relation": edge_data["relation"],
                    "correlation_weight": edge_data["weight"],
                    "estimated_ripple_pct": propagated_impact
                })

        return {
            "symbol": symbol,
            "current_price": current_price,
            "7d_change_pct": change_pct,
            "sentiment_score": avg_sentiment,
            "signal": "BULLISH" if avg_sentiment >= 0.05 else ("BEARISH" if avg_sentiment <= -0.05 else "NEUTRAL"),
            "predicted_7d_price": predicted_price,
            "predicted_change_pct": projected_change,
            "history": {
                "dates": history_dates,
                "prices": recent_7d
            },
            "extracted_entities": extracted_entities,
            "backtest": backtest_report,
            "graph_connections": connected_nodes,
            "recent_news": headlines
        }
    except Exception:
        return {"error": f"Server Traceback:\n{traceback.format_exc()}"}

@app.post("/api/trade")
def execute_demo_trade(order: TradeOrder):
    symbol = order.symbol.upper().strip()
    action = order.action.upper().strip()
    _, closes = fetch_price_series(symbol)

    if not closes:
        return {"error": f"Invalid symbol: {symbol}"}

    price = closes[-1]
    total_cost = round(price * order.quantity, 2)

    if action == "BUY":
        if portfolio["cash_balance"] < total_cost:
            return {"error": f"Insufficient demo funds. Need ₹{total_cost}, available ₹{portfolio['cash_balance']}"}
        portfolio["cash_balance"] = round(portfolio["cash_balance"] - total_cost, 2)
        portfolio["holdings"][symbol] = portfolio["holdings"].get(symbol, 0) + order.quantity
    elif action == "SELL":
        if portfolio["holdings"].get(symbol, 0) < order.quantity:
            return {"error": f"Not enough shares of {symbol} to sell."}
        portfolio["cash_balance"] = round(portfolio["cash_balance"] + total_cost, 2)
        portfolio["holdings"][symbol] -= order.quantity
    else:
        return {"error": "Action must be BUY or SELL"}

    portfolio["trade_history"].append({
        "time": datetime.now().strftime("%H:%M:%S"),
        "symbol": symbol,
        "action": action,
        "qty": order.quantity,
        "price": price
    })
    return {"status": "EXECUTED", "portfolio": portfolio}

@app.get("/api/portfolio")
def get_portfolio():
    return portfolio
