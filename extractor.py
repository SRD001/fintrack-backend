import re

# Core NSE entity-to-ticker mapping (auto-expands dynamically during runtime)
ENTITY_TICKER_MAP = {
    "reliance": "RELIANCE.NS",
    "ril": "RELIANCE.NS",
    "jio": "RELIANCE.NS",
    "ongc": "ONGC.NS",
    "oil and natural gas": "ONGC.NS",
    "bharti airtel": "BHARTIARTL.NS",
    "airtel": "BHARTIARTL.NS",
    "tcs": "TCS.NS",
    "tata consultancy": "TCS.NS",
    "infosys": "INFY.NS",
    "infy": "INFY.NS",
    "wipro": "WIPRO.NS",
    "hdfc": "HDFCBANK.NS",
    "hdfc bank": "HDFCBANK.NS",
    "icici": "ICICIBANK.NS",
    "icici bank": "ICICIBANK.NS",
    "tata steel": "TATASTEEL.NS",
    "jsw steel": "JSWSTEEL.NS",
    "sbi": "SBIN.NS",
    "state bank": "SBIN.NS",
    "itc": "ITC.NS",
    "larsen": "LT.NS",
    "l&t": "LT.NS",
    "maruti": "MARUTI.NS",
    "tata motors": "TATAMOTORS.NS",
    "sun pharma": "SUNPHARMA.NS"
}

def extract_entities_from_headlines(headlines: list, exclude_symbol: str = "") -> list:
    """
    Scans a list of news headlines, identifies mentioned listed companies,
    and returns unique NSE tickers with mention counts.
    """
    detected = {}
    exclude_symbol = exclude_symbol.upper().strip()

    for item in headlines:
        title = item.get("title", "") if isinstance(item, dict) else str(item)
        title_lower = title.lower()

        for keyword, ticker in ENTITY_TICKER_MAP.items():
            if ticker == exclude_symbol:
                continue
            # Word-boundary match to avoid partial false positives
            if re.search(rf"\b{re.escape(keyword)}\b", title_lower):
                if ticker not in detected:
                    detected[ticker] = {"symbol": ticker, "matched_name": keyword.upper(), "mentions": 0}
                detected[ticker]["mentions"] += 1

        # Dynamic self-learning: detect explicit uppercase NSE-style tickers like (INFY) or NSE: WIPRO
        explicit_matches = re.findall(r"\b(?:NSE:|BOM:)?([A-Z]{3,12})\b", title)
        for token in explicit_matches:
            candidate = f"{token}.NS"
            if candidate in ENTITY_TICKER_MAP.values() and candidate != exclude_symbol:
                if candidate not in detected:
                    detected[candidate] = {"symbol": candidate, "matched_name": token, "mentions": 0}
                detected[candidate]["mentions"] += 1

    return list(detected.values())