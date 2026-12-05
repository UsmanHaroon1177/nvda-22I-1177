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
| Status | 🚧 being built step by step — see the implementation log below (≈75%) |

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

### Step 2b — Data pitfall fix: dev CSV ends 2018, replay may start years later ✅
The development file ends on **2018-02-07** and is small (1,259 NVDA sessions); the instructor's
replay can continue from a much later date (≈2020–2021) and possibly on a split-adjusted basis.
Stitching 2018 rows onto 2021 rows would create one fake giant "return" that corrupts features,
drift statistics and retraining. `scale_consistent()` now refuses to bridge a calendar gap
> 10 days or a different price basis; the replay snapshot then becomes the whole history and the
agent immediately retrains on it during the WAITING warm-up (`RETRAIN_REQUESTED: warmup_rebase`),
still behind the quality gate. Tests: `test_merge_history_does_not_bridge_multi_year_gap`,
`test_replay_starting_years_after_dev_csv_rebases_and_retrains`.
Commit: `fix(data): never bridge multi-year gaps…`

### Step 3 — Agent, REST API, mock instructor API ✅ (≈50%)

**What was done**
1. **Drift & bias** (`src/nvda/drift.py`): two-sample Kolmogorov–Smirnov tests, last 20
   valid sessions vs the 250 before them, on log return (price behaviour), |log return|
   (volatility) and log volume. Drift if p < 0.0033 (α = 0.01 Bonferroni-corrected for 3 tests).
   Bias: Brier of matured predictions (last ≤20, needs ≥10) vs the baseline on the same
   outcomes; alert if worse by > 0.05. Malformed rows are removed by validation first, so bad
   data is never mistaken for drift.
2. **Evidence store** (`src/nvda/evidence.py`): `predictions.jsonl` (one line per POST attempt,
   incl. failures), `agent_events.jsonl` (every tool call), `agent_receipts.jsonl`,
   `decisions/<session>/<event>.json` (exact payload saved **before** sending, receipt attached
   after), write-once raw `snapshots/`, and an `outbox/` for central evidence delivery.
3. **Market client** (`src/nvda/client.py`): bearer token on every request, never logged;
   classifies transport/429/5xx as transient vs 401/403/409/413/422 as non-retryable.
4. **Agent** (`src/nvda/agent.py`) — decision policy per OPEN event:
   `FETCH → (verify session/event/as_of match, else discard & re-poll) → VALIDATE (archive raw,
   merge valid rows) → settle matured labels → DRIFT_CHECK → [RETRAIN_REQUESTED in background
   thread] → PREDICT | ABSTAIN → SUBMIT`.
   * Exactly one accepted decision per event: repeated polls and restarts reuse the stored
     decision; a lost receipt is recovered by re-sending the **identical** payload (HTTP 200).
   * Transient failures retried with back-off / `Retry-After` until 3 s before the deadline.
   * Abstains only for `INVALID_DATA` (as-of bar unsafe), `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE`.
   * New actionable alert = drift rising edge, or still active after 10 events → retraining.
     Too few labels → `TRAIN: BLOCKED_INSUFFICIENT_DATA`, remembered and resumed automatically.
   * Retraining runs in a thread, so polling and submission never wait for it.
   * Phases: WAITING (warm-up fetch, model ready), OPEN, CLOSED (only identical-retry receipt
     recovery), FINISHED (final bar settles labels, evidence delivery continues to the cutoff).
   * Agent states: `STARTING, BOOTSTRAPPING, OFFLINE_READY, WAITING, PROCESSING, SUBMITTED,
     ABSTAINED, CLOSED, FINISHED, ERROR, CONFIG_ERROR`.
5. **REST API** (`src/nvda/api.py`, port 8000): `/health`, `/ready` (503 until a model is
   loaded), `/prediction/latest` (404 before first attempt), `/metrics`, `/agent/status`, plus
   `/model` (serving version, previous versions, promotion records). Starting the app starts
   the agent automatically — no manual command in either mode.
6. **Metrics** (`src/nvda/metrics.py`): all six required names plus drift statistic/p-value per
   series, bias, matured Brier (model vs baseline), model info, promotions, blocked retrains,
   retrain-in-progress, submission attempts by class, evidence delivered/failed/pending, agent state.
7. **Mock instructor API** (`src/nvda/mock_server.py`) built from the contract: auth, phases,
   deadlines, idempotent predictions (201 / identical 200 / conflicting 409), schema checks (422),
   agent-events endpoint, plus scenarios `clean`, `shift` (returns ×4, volume ×3) and `malformed`
   (null close on the as-of bar + duplicate date) and injectable 503s. Development only.

**Verification:** `pytest` → 57 passed, including end-to-end replays against the mock:
one accepted prediction per event, no resubmission on repeated poll or restart, lost-receipt
recovery, 503→503→201 retry with identical payload, INVALID_DATA abstention with raw snapshot
preserved, drift → retrain → quality check → promote/reject, central evidence receipts,
offline mode without network, replay rejecting missing credentials.

**Commits:** `feat(drift)…`, `feat(evidence)…`, `feat(client)…`, `feat(metrics)…`,
`feat(agent)…`, `feat(api)…`, `feat(mock)…`, `test(agent)…`, `test(api)…`

### Step 4 — DVC on Azure Blob (snapshot v1 → v2) ⏳ next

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

### Run the service (Docker)
```bash
cp .env.example .env            # fill ROLL_NO; replay: DATA_MODE=replay + URL/token/session
dvc pull -r public              # fetch data/nvda.csv (no credentials needed)
docker compose up --build -d    # app :8000, MLflow :5000
make test                       # test suite inside the running container
make train                      # retrain on currently visible data (gate decides promotion)
docker compose down             # stop; named volumes (state, evidence, mlflow) are kept
```
