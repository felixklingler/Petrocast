# PETROCAST — Oil Price Monte Carlo Simulator

A Streamlit-powered oil price simulation portal with live Polymarket odds and Claude AI.

## Setup (PyCharm)

### 1. Clone / open the project folder in PyCharm

### 2. Create a virtual environment
```
python -m venv venv
```
Activate it in PyCharm: Settings → Python Interpreter → Add → Existing → select venv/bin/python

### 3. Install dependencies
```
pip install -r requirements.txt
```

### 4. Set your API key
Copy `.env.example` to `.env` and fill in your Anthropic API key:
```
ANTHROPIC_API_KEY=sk-ant-...
```

### 5. Run the app
In PyCharm terminal:
```
streamlit run app.py
```
Opens at http://localhost:8501

---

## Project Structure
```
petrocast/
├── app.py                  ← Main Streamlit app (run this)
├── requirements.txt
├── .env.example            ← Copy to .env with your API key
├── core/
│   ├── polymarket.py       ← Polymarket CLOB API client + filters
│   ├── simulation.py       ← Monte Carlo GBM engine (NumPy, capped 1.5M)
│   └── claude_agent.py     ← Claude AI onboarding agent
└── utils/
    ├── charts.py           ← Plotly chart builders
    └── export.py           ← Excel export (openpyxl)
```

## How it works

1. **Config** — Set oil metric (WTI/Brent/etc), spot price, horizon, sim count, and Polymarket filter (min hours remaining)
2. **Calibration** — For each of 6 geopolitical topics, the app fetches live Polymarket markets filtered by your expiry threshold. Claude AI matches the best market and explains it. You agree or override with your own probability.
3. **Simulation** — Two GBM Monte Carlo runs: one with pure Polymarket probabilities (baseline), one with your calibrated beliefs. Each topic probability shifts the GBM drift and volatility.
4. **Results** — Time-series percentile bands, side-by-side distribution histogram, scenario comparison table, AI commentary, and Excel export.

## Polymarket Filter
The `min_hours_remaining` slider filters out markets that expire soon. Set to 24h to exclude day-of markets, 168h for week+ only, etc.

## Simulation Cap
Max simulations: 1,500,000. Recommended: 100,000–500,000 for fast results.
