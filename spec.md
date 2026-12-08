# NeuroRoute: Quality-SLA LLM Router

## Goal
Build a system that sends each user query to the cheapest AI model that can answer it well,
audits its own mistakes, and automatically keeps quality loss below a limit set by the user (the SLA).

## Core idea (what makes this different)
Most routers pick a model once and never check if they were wrong.
NeuroRoute secretly double-checks a small sample of its cheap answers against the strong model,
measures how often the cheap answer was wrong (regret), and adjusts itself to stay within the SLA.

## Models (local, run with Ollama)
- small: fast and cheap
- medium: middle option
- strong: slowest, most accurate (used as the reference)

## Components
1. executor (src/executor.py)
   - Calls a local Ollama model with a prompt.
   - Returns: answer text, latency in seconds, token count.
2. router (src/router.py)
   - Predicts, per tier, the probability that the tier answers correctly.
   - Picks the cheapest tier whose probability is above threshold tau.
   - If no tier qualifies, use the strong tier.
3. auditor (src/auditor.py)
   - For about 5% of answers from cheap tiers, also runs the strong tier.
   - Compares both answers and logs regret (cheap was wrong, strong was right).
4. controller (src/controller.py)
   - Computes the Wilson upper confidence bound of the regret rate.
   - If the bound is above the SLA, raise tau (send more traffic to better models).
   - If there is plenty of headroom, lower tau (save more money).
   - Needs a minimum number of audited samples and smoothing so it does not oscillate.
5. api (src/api.py)
   - FastAPI server with endpoints: POST /query, GET /metrics, GET /recent
6. dashboard (dashboard/)
   - Shows live path chosen per query, cost saved, regret vs SLA line, tau over time,
     and a comparison bar chart against baselines.

## Data flow
query -> router picks tier -> executor answers -> (sometimes) auditor re-runs on strong
-> regret logged -> controller updates tau -> metrics shown on dashboard

## Datasets (public, with known correct answers)
- GSM8K subset (math), ARC (multiple choice), TriviaQA (facts), about 20 easy hand-written queries
- Split: two thirds train, one third held-out test. Never tune on the test set.

## Baselines to beat
1. Always use the strong model
2. Always use the small model
3. Threshold router without audit
4. Fixed cascade (small first, then strong if unsure)

## Metrics
- Cost per 1000 queries and percent saved vs always-strong
- Accuracy relative to always-strong
- Latency p50 and p95
- SLA violation rate
- Audit overhead as a percent of savings (net savings)
- Escalation rate

## Cost model
Fixed table of reference prices per 1M tokens for each tier (simulated).
State clearly in the demo that prices are simulated while latency and tokens are measured.

## Rules for AI coding agents
- Read this file first.
- Work in small steps: one file or one function at a time.
- Keep tests passing.
- Never rewrite an existing file without asking me first.
- After each change, tell me how to run it and test it.
- Explain things in simple words; I am a beginner.
