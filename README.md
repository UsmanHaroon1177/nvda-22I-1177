# nvda-22I-1177 — NVDA Market Intelligence

Self-operating MLOps service that estimates, at the close of each NVDA trading session,
the probability that the **next session closes higher** (`probability_up`), submits it to the
instructor's central API, monitors data drift / model bias, and retrains + promotes models
automatically behind a fixed quality gate.

> Simulated research service only — not investment advice, no trading, no guaranteed returns.

| | |
|---|---|
| Roll number | `22I-1177` |
| Stock | NVIDIA (NVDA) only |
| Development data | `data/raw/all_stocks_5yr.csv` → NVDA rows 2013-02-08 … 2018-02-07 (1,259 sessions) |
| Model | L2 logistic regression, signal shrunk onto the causal 60-label base rate |
| Status | 🚧 being built step by step — see the implementation log below |

---

## Implementation log (every step, in commit order)

Each step below lists what was built, why, how it was verified and the commits that landed it.
Progress is tracked against the 8-step plan in [PLAN.md](PLAN.md).

### Step 1 — Repository, plan, data ingestion & validation ✅ (≈15%)

**What was done**
1. Created the Git repository with `.gitignore` (keeps `.env`, secrets, runtime state and the
   29 MB raw CSV out of Git) and `.gitattributes` (LF endings so scripts work in Linux containers).
2. Committed the **initial plan** ([PLAN.md](PLAN.md)) *before* any code — 18 work items and the
   risks identified up front (leakage, near-random target, duplicate submissions, malformed bars,
   blocking retraining, secret leakage).
3. `src/nvda/config.py` — runtime settings come from environment variables
   (`ROLL_NO`, `DATA_MODE`, `DATASET_PATH`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`,
   `POLL_SECONDS`, `BARS_LIMIT`, `EVIDENCE_PATH`, …). All **decision thresholds are Python
   constants**, so runtime configuration can never change them during replay.
   Replay mode refuses to start without URL/token/session and says which are missing.
4. `src/nvda/data.py`
   * **Ingestion/normalization:** reads the multi-stock Kaggle file, keeps `Name == NVDA`,
     lower-cases columns, outputs exactly `date,open,high,low,close,volume`.
   * **Validation (every contract rule):** ISO date; finite positive prices; `low ≤ open,close ≤ high`;
     `high ≥ low`; volume a non-negative integer (0 allowed). Invalid rows are **dropped, never
     repaired**. Identical duplicate dates collapse; conflicting duplicates (or a date that also
     has an invalid copy) are dropped as ambiguous. Out-of-order input is flagged and sorted.
   * **History merge:** the newest snapshot is authoritative for the dates it covers; older
     history outside its window is kept; nothing is blindly appended.
   * **Split-adjustment guard:** if a snapshot is on a different price basis than stored history
     (e.g. split-adjusted replay vs the unadjusted dev CSV) the series are not stitched together.
   * **Canonical hash:** `data_sha256` exactly as the contract's reference
     `json.dumps(bars, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)`.
5. `src/nvda/features.py` — 15 past-only features (1/5/10/20-day log returns, 10/20-day
   volatility and their ratio, high-low range, open-close return, close position in range,
   overnight gap, 20-day volume z-score, distance from 20/50-day means, RSI-14).
   Label = `close[t+1] > close[t]` (ties DOWN); the last visible row has no label.
   `baseline_probability` reproduces the instructor's baseline (UP fraction of ≤60 labels, clipped 0.05–0.95).

**Data inspection findings** (real NVDA rows): 1,259 sessions, unique and chronological dates,
no missing values, no OHLC violations, no gaps beyond weekends/holidays. Largest moves
(+26% on 2016-11-11, +16% on 2017-05-10) are genuine earnings jumps and are kept.
Historical UP rate 54.05%. Prices are unadjusted (≈$12 → $247; no split inside this window).

**Verification:** `pytest tests/test_data_quality.py tests/test_leakage.py` → 34 passed.

**Commits:** `chore: initialize repository…`, `docs: add initial project plan…`,
`chore: enforce LF line endings…`, `feat(config)…`, `feat(data)…`, `test(data)…`,
`feat(features)…`, `test(leakage)…`

### Step 2 — Model, evaluation, MLflow, registry & quality gate ✅ (≈30%)

**What was done**
1. **Model selection with walk-forward evaluation** (`src/nvda/model.py`): 5 expanding-window
   folds × 120 sessions (600 out-of-sample days, 2015-08 → 2018-02). Each fold trains only on
   rows whose label matured before the test block starts (asserted in code and tests).

   | Candidate | Brier ↓ | Accuracy | Brier skill vs baseline |
   |---|---|---|---|
   | Instructor baseline (60-label UP rate) | 0.2494 | 54.7% | — |
   | L2 logistic regression (C=0.05) | 0.2523 | 51.5% | −1.2% ❌ |
   | Gradient boosting (depth 3) | 0.2710 | 52.5% | −8.7% ❌ |
   | **Shrunk logistic (C=0.01, λ=0.5) — chosen** | **0.2479** | **56.5%** | **+0.6% ✅** |

   The chosen model predicts `p = clip(baseline_t + 0.5·(p_lr(x_t) − mean_train p_lr), 0.05, 0.95)`:
   next-day direction is close to a coin flip, so the model anchors on the recent base rate and
   adds only a regularised, shrunk signal. This is what the live score (Brier vs baseline) rewards.
2. **Model registry** (`src/nvda/registry.py`): every candidate saved as
   `state/models/nvda-vN/model.joblib` + `meta.json` (data hash, training cutoff, gate
   results, features, params) with its SHA-256. `registry.json` holds the serving pointer, the
   previous versions and every PROMOTE / REJECT / ROLLBACK record. A serving model that fails
   to load or whose hash changed is automatically rolled back to the previous version.
3. **Quality gate** (`src/nvda/training.py`, thresholds frozen in `config.py`): candidate is
   refit without the most recent 60 labeled sessions and must, on that unseen holdout,
   (a) produce finite probabilities in [0,1], (b) have ≥40 holdout sessions,
   (c) Brier ≤ baseline Brier + 0.005, (d) Brier ≤ incumbent Brier + 0.005.
   Pass → refit on all matured labels and **promote automatically** (and verify it is serving);
   fail → registered for audit but **rejected**, incumbent keeps serving.
4. **MLflow:** each training run logs parameters (family, C, λ, rows, training cutoff,
   data hash, data version, trigger), metrics (gate + walk-forward), tags (version, decision,
   model hash, incumbent, git SHA) and artifacts (model, meta, training report).
   Tracking failures never block retraining.

**Verification:** `pytest` → 43 passed (incl. promotion, rejection, corrupted-model rollback,
blocked retraining with <300 labels, training cutoff ≤ as_of, real MLflow run id).

**Commits:** `feat(model)…`, `test(leakage): walk-forward…`, `feat(registry)…`,
`feat(training)…`, `build: pin mlflow-skinny…`, `test(lifecycle)…`, `docs(plan)…`

### Step 3 — Agent, REST API, mock instructor API ⏳ next
### Step 4 — DVC on Azure Blob (snapshot v1 → v2) ⏳
### Step 5 — Docker & Compose ⏳
### Step 6 — Prometheus, Grafana, Alertmanager → Slack ⏳
### Step 7 — GitHub Actions CI/CD + GHCR ⏳
### Step 8 — Documentation & gap review ⏳

---

## Quick start (local, development)

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows (use bin/activate on Linux/macOS)
pip install -r requirements.txt
pytest                                              # full test suite
```

Docker Compose, `make train`, `make test` and monitoring instructions are added in steps 5–6.
