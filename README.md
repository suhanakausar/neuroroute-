# NeuroRoute: Quality-SLA LLM Router

NeuroRoute sends each user query to the cheapest AI model tier (`small`, `medium`, or `strong`) that meets a confidence threshold `tau`, shadow-audits 5% of cheap-tier answers against the strong model to catch mistakes (regret), and automatically raises or lowers `tau` using a Wilson upper confidence bound to keep quality loss below your SLA.

## Modes

1. **SIMULATED mode (default right now):**
   Runs automatically when `data/router.pkl`, `data/test.csv`, and `data/results_test.csv` do not exist yet. A background generator (`src/mock_data.py`) creates synthetic queries, model probabilities, latencies, and token counts so you can watch the closed-loop controller and drift recovery live.
2. **REAL MEASURED RESULTS (REPLAY) mode:**
   Activates automatically when `data/router.pkl`, `data/test.csv`, and `data/results_test.csv` are present (`src/replay.py`). Latency and token counts are measured from real Ollama runs, while dollar prices (`$0.05` / `$0.30` / `$1.50` per 1M tokens) remain simulated reference rates.
3. **Optional LIVE `/query` mode:**
   Send a `POST /query` JSON request (`{"query": "..."}`) to route a single prompt through `LearnedRouter` and call a local Ollama model via `src/executor.py`. If Ollama is not running, the API returns a clean JSON error without crashing.

## Running on Windows PowerShell

Requires Python 3.10+ (with `.venv` active) and Node.js 18+ (`node --version`).

### Terminal 1 — Backend (from project root, `.venv` active)

```powershell
python -m pip install -r requirements.txt
python -m uvicorn src.api:app --port 8000
```

### Terminal 2 — Frontend Dashboard

```powershell
cd dashboard
npm install
npm run dev
```

Then open **http://localhost:5173** in your browser.

## Generating Real Measured Results (PC with Ollama)

Run these commands in order from the project root with `.venv` active:

```powershell
python src/build_dataset.py
python src/run_all_tiers.py --split train --limit 5   # quick test first
python src/run_all_tiers.py --split train
python src/run_all_tiers.py --split test
python -m src.train_router
python -m src.evaluate
```

Then restart the backend (`python -m uvicorn src.api:app --port 8000`); the dashboard badge will switch automatically from `SIMULATED` to `REAL MEASURED RESULTS (REPLAY)`.

## Running Tests

```powershell
python tests/test_checker.py
python tests/test_controller.py
python tests/test_router.py
```
