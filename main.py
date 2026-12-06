from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import yfinance as yf
import feedparser
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import networkx as nx
import urllib.parse
from datetime import datetime

from extractor import extract_entities_from_headlines
from backtester import run_backtest_and_calibrate, MODEL_PARAMS

nltk.download('vader_lexicon', quiet=True)

app = FastAPI(title="FinTrack Predict & Graph API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

sia = SentimentIntensityAnalyzer()

# Sector & Supply-Chain Graph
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

portfolio = {
    "cash_balance": 1000.0,
    "holdings": {},
    "trade_history": []
}

class TradeOrder(BaseModel):
    symbol: str
    action: str
    quantity: int

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

@app.get("/api/analyze/{symbol}")
def analyze_asset(symbol: str):
    symbol = symbol.upper().strip()
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="7d")

    if hist.empty and "." not in symbol and "-" not in symbol:
        symbol = f"{symbol}.NS"
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="7d")

    if hist.empty:
        return {"error": f"No market data found for {symbol}. Try adding .NS for NSE stocks."}

    current_price = round(float(hist['Close'].iloc[-1]), 2)
    prev_price = round(float(hist['Close'].iloc[0]), 2)
    change_pct = round(((current_price - prev_price) / prev_price) * 100, 2)

    clean_name = symbol.replace('.NS', '').replace('.BO', '')
    query = urllib.parse.quote(f"{clean_name} stock news")
    rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    feed = feedparser.parse(rss_url)

    headlines = []
    total_score = 0.0
    for entry in feed.entries[:6]:
        score = sia.polarity_scores(entry.title)['compound']
        total_score += score
        headlines.append({"title": entry.title, "sentiment_score": round(score, 3)})

    avg_sentiment = round(total_score / len(headlines), 2) if headlines else 0.0

    # Run backtest & self-calibration loop
    backtest_report = run_backtest_and_calibrate(symbol, avg_sentiment)

    # Use dynamically calibrated weights for 7-day target projection
    projected_change = round(
        (change_pct * MODEL_PARAMS["momentum_weight"]) + (avg_sentiment * MODEL_PARAMS["sentiment_multiplier"]),
        2
    )
    predicted_price = round(current_price * (1 + projected_change / 100), 2)

    # Auto-extract co-mentioned companies from headlines & dynamically add news edges
    extracted_entities = extract_entities_from_headlines(headlines, exclude_symbol=symbol)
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

    history_dates = [d.strftime("%d %b") for d in hist.index]
    history_prices = [round(float(p), 2) for p in hist['Close']]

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
            "prices": history_prices
        },
        "extracted_entities": extracted_entities,
        "backtest": backtest_report,
        "graph_connections": connected_nodes,
        "recent_news": headlines
    }

@app.post("/api/trade")
def execute_demo_trade(order: TradeOrder):
    symbol = order.symbol.upper().strip()
    action = order.action.upper().strip()
    hist = yf.Ticker(symbol).history(period="1d")

    if hist.empty:
        return {"error": f"Invalid symbol: {symbol}"}

    price = round(float(hist['Close'].iloc[-1]), 2)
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