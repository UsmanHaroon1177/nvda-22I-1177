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
| Status | All steps implemented and deployed; only the in-lab `challenge.md` remains |

---

## Live deployment for the instructor

VM `nvda-vm`, Azure East Asia, static IP `104.208.84.213`, running until about 2026-12-19.

Deployed commit: `c42b9e5bde5f758fa0a371e81caf1a3f9f8f5a94` (image `ghcr.io/usmanharoon1177/nvda-22i-1177:sha-c42b9e5`).

**Start here:** http://nvda-22i-1177.eastasia.cloudapp.azure.com:8000/ opens a pop-up where you can
enter your market API URL, token and session id. The running service then replays against your
server and submits its predictions there (see [Replay day](#replay-day-no-source-changes)).

![Connection pop-up: only the API base URL is required](evidence/connect_popup.png)

| What | URL |
|---|---|
| API health | http://nvda-22i-1177.eastasia.cloudapp.azure.com:8000/health |
| Readiness / model | http://nvda-22i-1177.eastasia.cloudapp.azure.com:8000/ready · `/model` |
| Agent status | http://nvda-22i-1177.eastasia.cloudapp.azure.com:8000/agent/status |
| Latest decision | http://nvda-22i-1177.eastasia.cloudapp.azure.com:8000/prediction/latest |
| On-demand inference | http://nvda-22i-1177.eastasia.cloudapp.azure.com:8000/predict?as_of=2018-01-05 |
| Metrics | http://nvda-22i-1177.eastasia.cloudapp.azure.com:8000/metrics |
| Drift demo agent (mock replay with shift) | http://nvda-22i-1177.eastasia.cloudapp.azure.com:8001/agent/status · `:8001/model` |
| Grafana dashboard (anonymous viewer) | http://nvda-22i-1177.eastasia.cloudapp.azure.com:3000 |
| MLflow UI | http://nvda-22i-1177.eastasia.cloudapp.azure.com:5000 |
| Prometheus (targets, alerts) | http://nvda-22i-1177.eastasia.cloudapp.azure.com:9090 |
| Alertmanager | http://nvda-22i-1177.eastasia.cloudapp.azure.com:9093 |

`/predict` never submits anything; `in_sample: true` warns when the requested date lies inside the
model's training window, and `actual_direction` shows the realised outcome when known.

Drift and retraining on the public demo agent (port 8001) were verified on 2026-12-05: the shifted mock replay ran 14 events to `FINISHED`, `drift_detected: true`, and the registry shows `PROMOTE nvda-v1 (bootstrap)` then `PROMOTE nvda-v2 (data_drift)`, with 14 matured outcomes.

---

## Implementation log (every step, in commit order)

Each step below lists what was built, why, how it was verified and the commits that landed it.
The steps follow the plan in [PLAN.md](PLAN.md).

### Step 1 — Repository, plan, data ingestion & validation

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

**Challenges & justification**
* *Challenge:* the supplied file is a multi-stock Kaggle CSV (extra `Name` column), not the
  contract's single-stock file. *Decision:* filter `Name == NVDA` inside the same loader that also
  accepts the contract format, so the instructor's CSV works unchanged.
* *Challenge:* malformed replay rows. *Decision:* drop invalid rows instead of repairing them —
  the contract forbids fabricating observations; a conflicting duplicate date is dropped because
  the true value is unknowable.
* *Challenge:* the dev CSV is unadjusted and ends in 2018. *Decision:* canonical hashing exactly as
  the contract reference, plus a price-basis guard on merges (see Step 2b).
* *Justification of thresholds:* frozen in code (not env) because the spec forbids runtime
  overrides of decision criteria during replay.

### Step 2 — Model, evaluation, MLflow, registry & quality gate

**What was done**
1. **Model selection with walk-forward evaluation** (`src/nvda/model.py`): 5 expanding-window
   folds × 120 sessions (600 out-of-sample days, 2015-08 → 2018-02). Each fold trains only on
   rows whose label matured before the test block starts (asserted in code and tests).

   | Candidate | Brier ↓ | Accuracy | Brier skill vs baseline |
   |---|---|---|---|
   | Instructor baseline (60-label UP rate) | 0.2494 | 54.7% | — |
   | L2 logistic regression (C=0.05) | 0.2523 | 51.5% | −1.2% (worse than baseline) |
   | Gradient boosting (depth 3) | 0.2710 | 52.5% | −8.7% (worse than baseline) |
   | **Shrunk logistic (C=0.01, λ=0.5) — chosen** | **0.2479** | **56.5%** | **+0.6%** |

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

**Challenges & justification**
* *Challenge:* next-day direction is almost a coin flip; the first two models were **worse than
  the baseline** on Brier. *Decision:* shrink a heavily regularised logistic signal onto the causal
  60-label base rate — the live score is Brier skill vs exactly that baseline.
* *Why not gradient boosting:* −8.7 % skill, over-confident on 1.2k rows. *Why not the train-mean
  anchor (+0.9 %):* adapts slowly to injected regime shifts; robustness preferred.
* *Why walk-forward, not K-fold:* K-fold leaks future regimes into training.
* *Why these gate thresholds:* 60 sessions ≈ 3 months is the most recent regime while still ≥40
  samples; ±0.005 Brier is about the fold-to-fold noise seen in walk-forward.
* *Challenge:* MLflow 3 refuses the file store → explicit opt-in for tests, server in deployment.

### Step 2b — Data pitfall fix: dev CSV ends 2018, replay may start years later
The development file ends on **2018-02-07** and is small (1,259 NVDA sessions); the instructor's
replay can continue from a much later date (≈2020–2021) and possibly on a split-adjusted basis.
Stitching 2018 rows onto 2021 rows would create one fake giant "return" that corrupts features,
drift statistics and retraining. `scale_consistent()` now refuses to bridge a calendar gap
> 10 days or a different price basis; the replay snapshot then becomes the whole history and the
agent immediately retrains on it during the WAITING warm-up (`RETRAIN_REQUESTED: warmup_rebase`),
still behind the quality gate. Tests: `test_merge_history_does_not_bridge_multi_year_gap`,
`test_replay_starting_years_after_dev_csv_rebases_and_retrains`.
Commit: `fix(data): never bridge multi-year gaps…`

**Challenges & justification**
* *Challenge:* warned that NVDA data is small and ends years before the replay. *Decision:* never
  bridge a gap > 10 days or a different price basis; retrain on the replay's own visible history
  during warm-up instead (still gated). Features are scale-free so a split-adjusted replay keeps
  their meaning.

### Step 3 — Agent, REST API, mock instructor API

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

**Challenges & justification**
* *Challenge:* exactly-once submission across retries, crashes and restarts. *Decision:* persist the
  exact payload **before** sending and only ever resend identical bytes; receipts recovered via the
  identical-retry 200.
* *Challenge:* retraining must not miss deadlines. *Decision:* background training thread; polling
  continues.
* *Why KS tests (20 vs 250 sessions, Bonferroni α=0.01):* distribution-free, cheap, interpretable
  statistic/p-value; one trading month reacts quickly, one trading year is a stable reference;
  three series cover returns, volatility and volume — the shifts the instructor can inject.
* *Why a deterministic policy instead of an LLM agent:* reproducible, auditable, no paid keys,
  allowed by the spec ("a decision-making policy with actual tool calls is acceptable").
* *Why a self-built mock:* no instructor API exists during development; the mock implements the
  contract (auth, 201/200/409/422, phases, deadlines) so the real client code is exercised.

### Step 4 — DVC on Azure Blob: snapshot v1 → v2, two MLflow runs

**Cloud storage (Azure for Students)**

| Resource | Value |
|---|---|
| Resource group | `nvda-mlops-rg` (tag `project=nvda-22I-1177`) |
| Storage account | `nvda22i1177dvc` — Standard_LRS, StorageV2, TLS 1.2, region **eastasia** |
| Container | `dvcstore` — anonymous **read** (public dataset); writes need the account key |
| DVC remotes | `azure` → `azure://dvcstore/nvda` (default, push) · `public` → `https://nvda22i1177dvc.blob.core.windows.net/dvcstore/nvda` (anonymous pull) |

Issues met and fixed: (1) `SubscriptionNotFound` → registered the `Microsoft.Storage` provider;
(2) `RequestDisallowedByAzure` → the student subscription only allows `eastasia, malaysiawest,
polandcentral, koreacentral, indiasouthcentral`; (3) a fresh-clone `dvc pull` used the local Azure
CLI login instead of anonymous access (`AuthorizationPermissionMismatch`) → added the plain HTTPS
`public` remote. The account key lives only in the git-ignored `.dvc/config.local`.

**Pipeline** (`dvc.yaml`, parameter `prepare.until` in `params.yaml`): `prepare` (raw multi-stock
CSV → contract-shaped `data/nvda.csv`) → `train` (registry `artifacts/state` with `persist: true`,
MLflow store `mlruns/`, `evidence/model_manifest.json`, `metrics/train_metrics.json`).

| Snapshot | Git tag | Range | Rows | file SHA-256 | DVC md5 | Model | MLflow run | WF Brier model / baseline |
|---|---|---|---|---|---|---|---|---|
| v1 (initial) | `data-v1` | 2013-02-08 → 2017-02-07 | 1,007 | `4f32dd79…1f11` | `41d3fbba…` | `nvda-v1` promoted | `75eaa884…` | 0.2497 / 0.2508 |
| v2 (changed) | `data-v2` | 2013-02-08 → 2018-02-07 | 1,259 | `7d6111d0…7d48` | `42b76342…` | `nvda-v2` promoted over v1 | `073da15b…` | 0.2479 / 0.2494 |

v2 passed every gate check including `not_worse_than_incumbent` (vs nvda-v1). Full hashes,
commits and lineage: [evidence/data_manifest.json](evidence/data_manifest.json),
[evidence/model_manifest.json](evidence/model_manifest.json).

```bash
pip install "dvc[azure]"
git checkout data-v1 && dvc pull -r public      # snapshot v1 (+ registry, MLflow runs)
git checkout main    && dvc pull -r public      # snapshot v2
dvc repro                                        # rebuild data → model
```
**Verification:** fresh clone → `dvc pull -r public` for both tags returned files whose SHA-256
equals the manifest. A hand-typed row count (1006) was caught and corrected to 1007.

**Commits:** `chore(dvc): initialize DVC…`, `data: track raw all-stocks CSV…`, `feat(prepare)…`,
`feat(train)…`, `build(dvc): prepare→train pipeline…`, `data: snapshot v1…`, `data: snapshot v2…`,
`evidence: record DVC snapshot hashes…`, `fix(evidence)…`, `chore(dvc): add anonymous HTTPS…`

**Challenges & justification**
* *Challenges:* unregistered resource provider, region policy, and DVC picking the local Azure
  login instead of anonymous access (all fixed above).
* *Why Azure Blob:* the student subscription is available, cheap (cents/month) and can serve
  anonymous HTTPS reads, so the evaluator can `dvc pull` with no credentials.
* *Why two snapshots by date cut-off:* gives a genuine "initial vs changed" dataset and two real
  MLflow runs where the second must beat the first through the gate (promotion lineage).

### Step 5 — Docker & Docker Compose

* `Dockerfile` — `python:3.13-slim`, pinned requirements, non-root user, git-SHA label,
  `HEALTHCHECK` on `/health`; no state baked into the image.
* `compose.yaml` (project `nvda`):

  | Service | Port | Purpose | Named volume |
  |---|---|---|---|
  | `app` | 8000 | REST API + autonomous agent (starts automatically) | `nvda-state`, `nvda-evidence` |
  | `mlflow` | 5000 | MLflow 3.18 tracking server (SQLite + artifacts), healthchecked | `mlflow-data` |
  | `prometheus` | 9090 | metrics + alert rules | `prometheus-data` |
  | `alertmanager` | 9093 | Slack routing | `alertmanager-data` |
  | `grafana` | 3000 | operations dashboard | `grafana-data` |
  | `mock` (profile) | 9000 | development mock of the instructor API | — |

  `./data` is mounted read-only at `/data`; all configuration comes from `.env`;
  `app` waits for MLflow to be healthy.
* `.env.example` documents every variable; the real `.env` is git-ignored.
* `Makefile`: `make test`, `make train` (run inside the container when called from the host),
  `make up`, `make down` (keeps volumes), `make logs`, `make export-evidence`.

**Problems found and fixed:** Docker Desktop's Kubernetes hung at "Starting" → disabled (not
needed), "Reset cluster" deliberately not used, WSL Ubuntu integration skipped, unrelated volumes
untouched; build died with `rpc error: EOF` (engine restart) → rebuilt; `make test` in the container
wrote synthetic runs into the real MLflow server → tests forced onto a throwaway store, 11 polluted
runs deleted; app raced MLflow at start-up → healthcheck + `service_healthy`.

**Verification:** `docker compose up --build -d` → app/mlflow healthy; `/health` ok; `/ready` 200
`nvda-v1`; `/agent/status` `OFFLINE_READY`; `docker compose exec app make test` → all passed;
restart and full rebuild → still `nvda-v1`, no retraining (state persisted).

**Commits:** `build(docker)…`, `build(compose)…`, `chore(config)…`, `build(make)…`, `fix(tests)…`

**Challenges & justification**
* *Challenges:* Docker Desktop Kubernetes hang, WSL integration error, engine restart mid-build,
  test runs leaking into production MLflow, start-up race (all fixed above).
* *Why named volumes:* the spec requires `docker compose down` not to lose state; registry,
  evidence and MLflow survive restarts and rebuilds (verified).
* *Why an MLflow server instead of a file store:* concurrent writers (agent + `make train`) and a UI
  for the evaluator.

### Step 6 — Monitoring: Prometheus, Grafana, Alertmanager → Slack

* `monitoring/prometheus/prometheus.yml` scrapes `app:8000/metrics` every 5 s.
* `monitoring/prometheus/alert_rules.yml`: `NvdaDataValidationFailure`, `NvdaDriftDetected`,
  `NvdaSubmissionFailures`, `NvdaModelNotReady`, `NvdaServiceDown`, `NvdaCandidateRejected`,
  `NvdaModelPromoted` (added later: a retrained model passed the gate and is now serving).
* `monitoring/alertmanager/alertmanager.yml` routes to Slack via `api_url_file`; the webhook is
  written from `.env` to `/tmp/slack_url` at container start — never committed.
* `monitoring/grafana/` — provisioned Prometheus datasource and a 27-panel dashboard (data
  quality, drift & bias, submissions & evidence delivery, latency p50/p95, model lifecycle, agent
  state). Grafana http://localhost:3000 (anonymous viewer), Prometheus :9090, Alertmanager :9093.

**End-to-end demonstration (mock replay, isolated state `/state/demo-mock3`)** — dev CSV ending
2017-12-08, mock replaying 12 events with returns ×4 / volume ×3 and one injected HTTP 503
([evidence/demo-mock-replay/](evidence/demo-mock-replay/)): bootstrap `nvda-v1` → events predicted
and accepted (the 503 retried with the identical payload) → **event 10: DRIFT_CHECK DETECTED
(KS 0.416) → RETRAIN_REQUESTED → TRAIN → QUALITY_CHECK PASS → PROMOTE nvda-v2** → events 10–12
served by nvda-v2; 71 agent events delivered centrally with receipts.
**Slack received** `[FIRING] NvdaSubmissionFailures` and `[FIRING] NvdaDriftDetected`
(Alertmanager: 2 sent, 0 failed) — [evidence/slack_alert_delivery.md](evidence/slack_alert_delivery.md).
Candidate **rejection** and rollback are demonstrated by tests (`tests/test_promotion.py`).

**Bugs found by the demo and fixed:** a future-trained model now triggers a self-healing retrain
on data ≤ as_of; leaky incumbents are excluded from the gate; fixed no-model tolerance
(DECISIONS §6, §9). Git Bash path conversion (`MSYS_NO_PATHCONV=1`) broke the first demo paths.

**Commits:** `monitoring(prometheus)…`, `monitoring(alertmanager)…`, `monitoring(grafana)…`,
`build(compose): add Prometheus…`, `fix(gate)…`, `fix(agent)…`, `test: cover leaky-incumbent…`,
`evidence: mock replay…`, `evidence: redacted Alertmanager-to-Slack…`

**Challenges & justification**
* *Challenge:* keep the Slack webhook out of Git. *Decision:* `api_url_file` written from `.env` at
  container start.
* *Challenge:* the demo initially abstained on every event (future-trained model) and Git Bash
  rewrote container paths. *Decision:* fixes in DECISIONS §9; demo state isolated from real state.
* *Why these alerts:* they map 1:1 to the failure modes the business cares about — bad data,
  drift, failed submissions, no model, service down, rejected candidate.
* *Added later — `NvdaModelPromoted`:* the drift alert only said "retraining was triggered", so Slack
  never showed how a retrain ended unless it was rejected. The new alert fires on
  `nvda_model_retrain_promotions_total`, a counter that counts only promotions caused by automatic
  retraining (drift, bias, warm-up rebase, cutoff guard) and names the new serving version. The
  start-up bootstrap model is not counted, so container restarts do not post "promoted" messages.
  Slack now shows the full chain: drift detected → retrain → new model promoted (or rejected).

### Step 7 — GitHub Actions CI/CD
`.github/workflows/ci.yml` on every push/PR: pinned deps → `pytest` (JUnit artifact) →
`docker compose config` validation → Buildx build → on `main`/tags push to
**GHCR `ghcr.io/usmanharoon1177/nvda-22i-1177`** tagged `sha-<short>`, `1.0.<run>`, `latest`
(and `vX` on tags) with the built-in `GITHUB_TOKEN` (no registry secret in source) → smoke test of
the published image. First run: test passed, build+push passed, smoke failed (upper-case owner in the image
reference) → fixed with a lowercase image name.
**Commits:** `ci: test, build and publish…`, `fix(ci): use lowercase GHCR image name…`

**Challenges & justification**
* *Challenge:* upper-case GitHub owner vs lower-case registry names. *Decision:* explicit lowercase
  image name.
* *Why GHCR + `GITHUB_TOKEN`:* no registry secret stored anywhere; versioned tags (`1.0.<run>`,
  `sha-*`) make every deployment traceable to a commit.

### Step 8 — Documentation & submission files
[DECISIONS.md](DECISIONS.md) (alternatives, policies, risks, debugging log),
[prompts.jsonl](prompts.jsonl) (AI interaction log + reflection), [submission.json](submission.json),
[challenge.md](challenge.md) (template for the in-lab exercise), this README. While writing this
step a documentation bug was found: the step 4/5 README edits had silently not applied (text
match failed) although commits were made — the sections above were rewritten and checked.

**Challenges & justification**
* *Challenge:* a README edit silently failed while its commit succeeded. *Decision:* verify headings
  after every documentation change (now done for every step).

### Step 9 — Public deployment on Azure (instructor access, ~14 days)

Public URLs: see [Live deployment](#live-deployment-for-the-instructor) at the top of this README.

**How it was deployed:** `deploy/azure/cloud-init.yaml` installs Docker/Compose, clones this
repository and downloads DVC snapshot v2 anonymously (SHA-256 verified); `.env` (Slack webhook,
random Grafana admin password) is copied over SSH only; the stack runs the **CI-published image
`ghcr.io/usmanharoon1177/nvda-22i-1177:sha-12e6d72`** via `APP_IMAGE`, not a local build.
SSH (22) is restricted to the student's IP; service ports 8000/8001/3000/5000/9090/9093 are public.

**Cost (Azure retail prices, East Asia, Linux)** — VM Standard_B2als_v2 $0.0526/h ≈ **$17.7 /
14 days**, 32 GB Standard SSD ≈ $1.3, static IP $0.005/h ≈ $1.7, DVC blob storage and traffic
< $0.5 → **≈ $21 for 14 days (≈ $1.5/day)**, billed to the Azure for Students credit.
The VM is **not auto-deleted**; remove it afterwards with
`az vm delete -g nvda-mlops-rg -n nvda-vm --yes` (or delete the resource group, which also removes
the DVC storage).

**Challenges & justification**
* `Standard_B2s` had **no capacity** in East Asia (`SkuNotAvailable`) → `Standard_B2als_v2`
  (same 2 vCPU / 4 GB, cheaper). A VM (not Container Apps) was chosen so the evaluator can open the
  whole stack — API, Grafana, MLflow, Prometheus, Alertmanager — not just the API.
* Azure CLI rejected a non-ASCII character in cloud-init, `--generate-ssh-keys` failed → dedicated
  `nvda_vm` key; `scp` failed → `.env` streamed over SSH; Windows home path with a space broke
  unquoted SSH commands.
* Pinned image tag instead of `latest` so the running build is traceable to a commit.
* A live end-to-end check (2026-12-05) found the MLflow UI returning 403 "Invalid Host header":
  MLflow 3 rejects host names it was not told about. Fixed with `MLFLOW_PUBLIC_HOSTS` in `.env`
  (public DNS name and IP); the MLflow volume was kept.
* Live end-to-end result after the fixes: 25/25 checks passed. The checks covered the API endpoints,
  `/predict` and its error cases, the connection pop-up validation, drift → retrain → `nvda-v2`
  promotion on the demo agent, Prometheus targets and 7 rules, Alertmanager's Slack receiver,
  Grafana and MLflow (5 runs). The automated suite passed too (64 tests). Both DVC snapshots download
  anonymously from Azure and match their manifest hashes: v1 has 1,007 rows to 2017-02-07, v2 has
  1,259 rows to 2018-02-07.
* Grafana admin password randomised (anonymous viewers still allowed) so the public dashboard
  cannot be taken over; MLflow/Prometheus left open by the student's choice.

---

## Architecture

```
            instructor API (replay only, bearer token)                       Slack #new-channel
               ▲  GET /v1/session, /v1/bars                                         ▲ webhook
               │  POST /v1/predictions, /v1/agent-events                            │
┌──────────────┴──────────────── app container (:8000) ──────────────┐  ┌──────────┴─────────┐
│ FastAPI /health /ready /prediction/latest /metrics /agent/status    │  │ Alertmanager :9093 │
│ agent thread : FETCH→VALIDATE→DRIFT_CHECK→PREDICT|ABSTAIN→SUBMIT    │  └──────────▲─────────┘
│ retrain thread: TRAIN→QUALITY_CHECK→PROMOTE|REJECT (+ROLLBACK)      │  ┌──────────┴─────────┐
│ evidence thread: outbox → /v1/agent-events                          │─▶│ Prometheus :9090   │─▶ Grafana :3000
│ volumes: nvda-state (registry, history), nvda-evidence (logs)       │  └────────────────────┘
└──────────────┬──────────────────────────────────────────────────────┘
               ▼ params, metrics, artifacts
        MLflow server :5000 (mlflow-data)         DVC ⇄ Azure Blob nvda22i1177dvc/dvcstore
```

## Student endpoints (port 8000)
| Endpoint | Response |
|---|---|
| `GET /health` | `{"status":"ok","roll_no":"22I-1177"}` |
| `GET /ready` | 200 `{"ready":true,"model_version":"nvda-vN"}`, 503 before a model is loaded |
| `GET /prediction/latest` | last attempted envelope, 404 before the first attempt |
| `GET /metrics` | Prometheus exposition (6 required metrics + operational extras) |
| `GET /agent/status` | `{roll_no,last_event_id,state,last_action,model_version,drift_detected,last_receipt_id,…}` |
| `GET /model` | serving/previous versions and promotion records |
| `GET /predict?as_of=YYYY-MM-DD` | on-demand inference for one date (never submitted) |
| `GET /` | home page with status, links and the connection pop-up |
| `GET /config/replay` | current mode, API URL and session (token never shown) |
| `POST /config/replay` | `{market_api_url, market_api_token, session_id?, current_token?}`: checks the server, then switches the agent to replay |
| `POST /config/offline` | `{current_token}`: disconnect and return to offline mode |

Agent `state`: `STARTING, BOOTSTRAPPING, OFFLINE_READY, WAITING, PROCESSING, SUBMITTED, ABSTAINED,
CLOSED, FINISHED, ERROR, CONFIG_ERROR`; `last_action` uses the contract action enum.

## Replay day (no source changes)
**From the browser (evaluator):** open http://nvda-22i-1177.eastasia.cloudapp.azure.com:8000/.
A pop-up asks for the API base URL (without `/v1`), the bearer token and optionally the session id.
If the student has placed the issued token in `.env` (`MARKET_API_TOKEN`, optionally restricted
with `MARKET_API_ALLOWED_HOSTS`), only the base URL is needed: the token is used server-side and
the session id is read from the server.
On **Connect** the service checks `GET /v1/session` with that token and, if it answers, switches the
running agent to replay: it warms up, predicts and submits every event to that server. The badge in
the top right shows `replay: connected`; reopening the pop-up with the current token allows changing
or disconnecting. Details and safeguards: DECISIONS.md §11.

**From `.env` (student):**
1. In `.env`: `DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` (and the
   instructor CSV at `./data/nvda.csv` if supplied).
2. `docker compose up --build -d` — the listener starts automatically, warms up, retrains on the
   visible replay history if it does not connect to the dev CSV, and submits every event.
3. Watch: `docker compose logs app`, http://localhost:8000/agent/status, Grafana :3000.
4. After FINISHED: `make export-evidence` copies the evidence volume to `evidence/runtime/`.
   `docker compose down` keeps all named volumes (never use `-v`).

## Evidence index
| File | Content |
|---|---|
| `evidence/model_manifest.json` | serving model path/version/SHA-256, training cutoff, dataset hash + DVC md5, MLflow run id, gate & walk-forward metrics |
| `evidence/data_manifest.json` | DVC snapshot v1/v2 tags, commits, hashes, promotion lineage |
| `evidence/demo-mock-replay/` | predictions.jsonl, agent_events.jsonl, agent_receipts.jsonl, decisions, raw snapshots, registry |
| `evidence/slack_alert_delivery.md` | redacted Slack delivery record |
| `mlruns/`, `artifacts/state/` (DVC) | MLflow runs + registry for snapshots v1/v2 (`dvc pull -r public`) |

## Limitations (commercial)
Near-coin-flip target: small measured edge (+0.6 % Brier skill) that may vanish in new regimes;
daily bars of one stock only; depends on upstream data quality; abstains rather than guesses on
unsafe data. Simulated research service — not investment advice, no guarantee of returns.

## Gap review against the lab README
| Requirement | Status |
|---|---|
| Required files (README, PLAN, DECISIONS, compose, .env.example, Dockerfile, workflows, DVC, src/tests, monitoring, evidence, prompts.jsonl, submission.json) | Done: |
| Initial plan + evolution in Git history | Done: PLAN.md first commit + evolution entries |
| DVC initial + changed snapshot, hashes, accessible storage | Done: tags data-v1/data-v2, public Azure remote, clean-clone pull verified |
| MLflow initial + subsequent runs, deployed model, promotion record | Done: v1→v2 runs, registry records, manifest |
| Endpoints + required metrics | Done: `tests/test_api.py` |
| Compose boot, persistence, env config, offline/replay switch | Done: restart/rebuild persistence verified |
| CI tests + build + versioned GHCR publish, no registry secrets | Done: Actions green; `GITHUB_TOKEN` only; tags `1.0.1…1.0.7`, `sha-*`, `latest` |
| Agent tools, traces, idempotent authenticated submission, central evidence | Done: mock replay + e2e tests |
| Drift → automatic retrain → gate → promote / reject / fallback | Done: demo + tests |
| Alertmanager → Slack real delivery | Done: 2 alerts delivered |
| Tests: data quality, leakage, contract, duplicates, promotion/fallback | Done: 60 tests |
| `challenge.md` individualized exercise | Pending: template — fill in during the lab |
| Slack screenshot file | Done: `evidence/slack_alert.png` (FIRING + RESOLVED) |
| GHCR package visibility | Done: public — `docker pull ghcr.io/usmanharoon1177/nvda-22i-1177:latest` works anonymously |
| Public URL for the instructor (~14 days) | Done: Step 9 |
| Kubernetes bonus | Not attempted (Docker Desktop Kubernetes unstable here; optional) |

## Quick start
```bash
cp .env.example .env            # replay: DATA_MODE=replay + URL/token/session
pip install "dvc[azure]" && dvc pull -r public   # data/nvda.csv, no credentials needed
docker compose up --build -d    # app :8000, MLflow :5000, Prometheus :9090, Alertmanager :9093, Grafana :3000
make test                       # test suite inside the running container
make train                      # retrain on currently visible data (gate decides promotion)
docker compose down             # stop; named volumes are kept
```
Local development without Docker: `python -m venv .venv`, `pip install -r requirements.txt`,
`pip install -e .`, `pytest`.
