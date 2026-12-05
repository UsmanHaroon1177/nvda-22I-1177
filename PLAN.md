# PLAN — NVDA Market Intelligence (roll 22I-1177)

This file records the **initial plan** (v0, committed first) and its **evolution** (appended
below as the work progressed). Git history shows each step landing.

## v0 — Initial plan (start of development)

### Goal
A self-operating service that, for every OPEN replay event, fetches the visible NVDA daily bars,
validates them, checks drift, predicts `P(close[t+1] > close[t])`, submits the envelope to the
central API exactly once, and records auditable evidence. It must retrain automatically on
drift and only promote candidates that pass a fixed quality gate.

### Work breakdown (in order)
| # | Step | Output | Done when |
|---|------|--------|-----------|
| 1 | Repo scaffold, plan | `.gitignore`, `PLAN.md` | first commit pushed |
| 2 | Data versioning | DVC init, raw CSV + NVDA snapshot v1 tracked | `dvc status` clean |
| 3 | Ingestion + normalization | `src/nvda/data.py` | NVDA rows extracted, typed, sorted |
| 4 | Validation | row-level rules from the spec | unit tests for every rule |
| 5 | Features + labels | past-only features, next-close label | leakage tests pass |
| 6 | Model + evaluation | walk-forward CV, baseline comparison | Brier/accuracy reported |
| 7 | MLflow tracking | params, metrics, data hash, artifact per run | runs visible in MLflow UI |
| 8 | Registry + gate | versioned artifacts, promotion/rollback | promotion + rejection tests |
| 9 | Drift detector | KS on returns/volatility/volume + matured Brier | drift unit tests |
| 10 | Evidence + client | JSONL logs, receipts, retrying HTTP client | idempotence tests |
| 11 | Agent | event loop: FETCH→VALIDATE→DRIFT→PREDICT→SUBMIT (+RETRAIN) | end-to-end test with mock API |
| 12 | REST API + metrics | `/health /ready /prediction/latest /metrics /agent/status` | contract tests |
| 13 | Docker + Compose | app, mlflow, prometheus, grafana, alertmanager, mock | `docker compose up` healthy |
| 14 | Monitoring | scrape config, alert rules, dashboard, Slack route | alert fires to Slack |
| 15 | CI/CD | pytest + image build + GHCR publish | green workflow |
| 16 | Changed data snapshot | DVC v2 + second MLflow run + promotion record | manifests in `evidence/` |
| 17 | Docs | README, DECISIONS, challenge, prompts, submission.json | checklist complete |
| 18 | Bonus | Kubernetes manifests with probes + HPA | `kubectl apply` works |

### Key risks identified up front
- **Label leakage** (features using t+1) → strict shift tests.
- **Non-stationary, near-random target** → judge on Brier vs base-rate baseline, not accuracy.
- **Duplicate submissions on restart** → persist payload *before* sending; replay same bytes.
- **Malformed replay bars** → validate per row, abstain if the as-of bar is unsafe.
- **Training blocking polling** → retrain in a background thread.
- **Secrets leaking** → `.env` ignored, Slack URL injected at runtime only.

## Evolution log
(appended as the plan changed — see bottom of file)

### Evolution 1 — model choice changed after real walk-forward results
Plain L2 logistic regression scored Brier 0.2523 vs baseline 0.2494 (skill −1.2%) over 600
out-of-sample sessions; gradient boosting −8.7%. Next-day direction is near-random, so the
model was redesigned as a *shrunk* classifier: baseline_t + 0.5·(p_lr − mean_train), C=0.01.
Result: Brier 0.2479 vs 0.2494 (skill +0.6%), accuracy 56.5% vs 54.7%. Recorded in DECISIONS.md.

### Evolution 2 — split-adjustment guard
Data inspection showed the development CSV is unadjusted (2013–2018, no splits inside it) while
replay bars may be split-adjusted (4:1 in 2021, 10:1 in 2024). `merge_history` now refuses to
stitch series on different price bases and keeps the authoritative snapshot only.

### Evolution 3 — MLflow 3 file-store
MLflow 3.18 rejects the file store by default; deployment uses an MLflow tracking server,
tests opt in with MLFLOW_ALLOW_FILE_STORE=true.

### Evolution 4 — DVC storage on Azure
Planned "accessible DVC storage" became Azure Blob (student subscription). Region policy forced
eastasia; an extra anonymous HTTPS remote was added after a fresh-clone pull test showed the
azure remote used the local CLI identity. Snapshots tagged `data-v1` / `data-v2`.

### Evolution 5 — evaluator connects from the browser
The public deployment had no way for the evaluator to point it at their own replay server without
SSH. Added a home page with a connection pop-up (`GET /`, `POST /config/replay`,
`POST /config/offline`), validated against `GET /v1/session` before switching, persisted in the
state volume, token never echoed, changes to an active connection need its token (DECISIONS.md §11).
