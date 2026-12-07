import re

ENTITY_TICKER_MAP = {
    "reliance": "RELIANCE.NS",
    "ril": "RELIANCE.NS",
    "jio": "RELIANCE.NS",
    "ongc": "ONGC.NS",
    "airtel": "BHARTIARTL.NS",
    "bharti airtel": "BHARTIARTL.NS",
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
}

def extract_entities_from_headlines(headlines: list, exclude_symbol: str = "") -> list:
    found = {}
    for item in headlines:
        title = item.get("title", "")
        lower_title = title.lower()
        for keyword, ticker in ENTITY_TICKER_MAP.items():
            if ticker == exclude_symbol:
                continue
            if re.search(rf"\b{re.escape(keyword)}\b", lower_title):
                found[ticker] = {
                    "symbol": ticker,
                    "matched_term": keyword.upper(),
                    "source_headline": title
                }
    return list(found.values())
