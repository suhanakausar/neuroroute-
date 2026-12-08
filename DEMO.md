# NeuroRoute — 3-Minute Demo Script

## 1. The Pain (0:00 – 0:40)
- Sending every prompt to a large strong model is accurate, but expensive and slow.
- Sending prompts to a small model saves up to ~95% on token cost, but silently breaks accuracy when harder questions arrive.
- Static routers pick a threshold once and never check whether reality drifted underneath them.

## 2. Live Demo & Drift Recovery (0:40 – 2:00)
1. Point to the top bar on `http://localhost:5173`:
   - `Max quality loss` SLA badge (`2.0%`), `Live` status, and the `SIMULATED` / `REAL MEASURED RESULTS` mode badge.
2. Walk through the 4 KPI cards (`Cost saved %`, `Queries routed`, `Audited answers`, `Current threshold (tau)`) and the `Quality loss vs SLA` chart:
   - Right now, the Wilson upper confidence bound stays safely below the dashed red SLA line.
3. Click **"Simulate hard queries (drift)"**:
   - Hard queries enter the stream and small/medium models start making mistakes.
   - Shadow audits (5% of cheap answers) flag `Regret` events in the live feed table.
   - Watch the `Quality loss vs SLA` curve cross above the red SLA line, then watch `tau` automatically climb toward `0.99` to push hard traffic to the strong model, bringing the regret upper bound back under the SLA.
4. Drag the **SLA slider** (`0.5%`–`10%`) to show live policy tuning.

## 3. Proof Table & Baselines (2:00 – 2:35)
- Scroll to **NeuroRoute vs baselines**:
  - Compare `Always Strong`, `Always Small`, `Plain Router` (fixed `tau = 0.80`, no audit), `Cascade`, and `NeuroRoute` on the exact same query stream.
  - Highlight **Net savings (after audit)** vs **Audit overhead cost**, showing that the 5% shadow audit pays for itself while holding the SLA.

## 4. Close (2:35 – 3:00)
- NeuroRoute turns model routing from a blind one-time guess into a self-correcting SLA control loop.

---

## Honest Claims & Prior Art
- **Prices are simulated:** Because local Ollama models are free to run, reference prices (`$0.05` / `$0.30` / `$1.50` per 1M tokens) are simulated for fair cost comparison. In replay mode, latency and token counts are real measured values.
- **Sample size & ground truth:** Small audit sample sizes produce a wide Wilson upper bound at startup; measuring regret requires ground-truth answers (public benchmarks with checkers in `src/checker.py`, or a strong reference comparison).
- **Closest prior art** (see `notes.txt`):
  - **Conformal LLM Routing** and **RACER / Conformal Arbitrage** provide formal offline bounds or quota guarantees, without a continuous live audit-and-recalibration loop or SLA dashboard.
  - **LiteLLM shadow evaluation** logs comparisons via an LLM judge, but measures passively rather than auto-tuning routing thresholds to hold an SLA.
- **What is new here:** Putting the **live closed loop** (router -> 5% shadow audit -> Wilson UCB controller -> threshold `tau` update) together with a **real-time proof dashboard** that visibly detects and recovers from query drift.
