# DECISIONS — alternatives, risks, debugging and policy rationale (roll 22I-1177)

All thresholds below are **frozen constants in `src/nvda/config.py`**; environment variables
cannot change them, so replay behaviour is fully determined by the submitted commit.

## 1. Problem framing
* Binary target `close[t+1] > close[t]` (ties DOWN), probability output `probability_up`.
* Live score = Brier skill vs the instructor baseline (UP fraction of ≤60 labels, clipped
  0.05–0.95); abstaining costs Brier 1. **Primary metric: Brier**; accuracy, balanced
  accuracy, AUC and log-loss are reported as secondary.

## 2. Data decisions
| Decision | Alternatives considered | Why |
|---|---|---|
| Drop invalid rows, never repair/interpolate | forward-fill, clip to range | contract: "reject unsafe data rather than fabricate observations" |
| Conflicting duplicate dates → drop the date | keep first / keep last | unknowable which copy is true |
| Latest snapshot authoritative inside its date range; keep older history | append-only, replace whole history | contract allows repaired rows; short `limit` must not erase training history |
| Do not stitch series across a gap > 10 days or a price-basis change | always merge | dev CSV ends 2018-02-07 while replay may start ~2020+ and be split-adjusted (4:1 in 2021, 10:1 in 2024) → a fake −97 % "return" would poison features, drift tests and training |
| Raw snapshot archived write-once per (event, hash) | overwrite | contract: preserve the original received snapshot even after repairs |

Data findings: 1,259 NVDA sessions (2013-02-08 → 2018-02-07), no missing values, no OHLC
violations, no gaps beyond weekends/holidays; earnings jumps (+26 % 2016-11-11) are real and kept.

## 3. Evaluation design
Expanding-window **walk-forward**, 5 folds × 120 sessions = 600 out-of-sample days. A fold
trains only on rows whose label matured on or before the first test date (asserted in code and
in `tests/test_leakage.py`). Random K-fold was rejected: it leaks future regimes into training.

## 4. Model selection
| Model | Brier | Accuracy | Skill vs baseline |
|---|---|---|---|
| Baseline (60-label UP rate) | 0.2494 | 54.7 % | — |
| L2 logistic, C = 0.05 | 0.2523 | 51.5 % | −1.2 % |
| Hist gradient boosting (depth 3) | 0.2710 | 52.5 % | −8.7 % |
| L2 logistic, C=0.001, anchored on train mean | — | — | +0.9 % |
| **Shrunk logistic, C = 0.01, λ = 0.5, anchored on causal baseline (chosen)** | **0.2479** | **56.5 %** | **+0.6 %** |

`p = clip(baseline_t + 0.5·(p_lr(x_t) − mean_train p_lr), 0.05, 0.95)`.
Why: next-day direction is near-random, so un-shrunk models are over-confident and lose to the
base rate on Brier. Anchoring on the *recent* (60-label) base rate adapts to regime changes the
instructor may inject; the train-mean anchor scored slightly higher in-sample history but adapts
slowly, so it was rejected for robustness. CPU-only, < 1 s to train, single model family.
Features (15) are all scale-free (log returns, ratios, z-scores), so a split-adjusted replay
does not change their meaning.

## 5. Drift and bias policy
* **Data drift:** two-sample KS, last 20 valid sessions vs the 250 before them, on log return,
  |log return| and log volume. Detected if any p < 0.01/3 (Bonferroni, family-wise α = 0.01).
  20 sessions ≈ one trading month (enough samples for KS, fast reaction); 250 ≈ one year of
  reference. Needs ≥ 271 valid rows, otherwise "not evaluated".
* **Bias (performance drift):** on matured outcomes only (labels become known on the next
  release), last ≤20 predictions, ≥10 required; alert if model Brier > baseline Brier + 0.05.
* Malformed rows are removed by validation first ⇒ data-quality problems are counted as
  validation failures, never as drift.
* **Actionable alert** = rising edge of drift, or drift still active 10 events after the last
  trigger (avoids retraining every event during a long regime while still adapting).

## 6. Retraining, quality gate, promotion and fallback
* Every actionable alert ⇒ `RETRAIN_REQUESTED` in a background thread (polling continues).
* < 300 labeled safe rows ⇒ `TRAIN: BLOCKED_INSUFFICIENT_DATA`; the request is persisted and
  automatically resumed on later events.
* **Gate** (most recent 60 labeled sessions held out, candidate refit without them):
  1. ≥ 40 holdout sessions; 2. probabilities finite in [0, 1];
  3. candidate Brier ≤ baseline Brier + 0.005;
  4. candidate Brier ≤ incumbent Brier + 0.005 — **only if the incumbent did not train on the
     holdout** (otherwise the comparison is leaky; recorded as `incumbent_excluded`);
  5. when **no model can serve** (none exists, or its training cutoff is after the event's
     as_of) the baseline tolerance is 0.02 instead of 0.005, because every abstention costs
     Brier 1.0 while a near-baseline model costs ≈ 0.25.
* Pass ⇒ refit on all matured labels, register, promote, reload and assert it is serving.
  Fail ⇒ artifact kept for audit, `REJECT`, incumbent keeps serving.
* Fallback: hash-checked loading; a corrupt/missing serving artifact or a prediction exception
  rolls back to the previous promoted version (`ROLLBACK` record); a model whose
  `trained_through` > as_of is never used (abstain + immediate retrain on data ≤ as_of).

## 7. Submission reliability
Exact payload persisted before the first POST; identical bytes resent after timeouts/restarts;
transient (transport/429/5xx) retried with back-off and `Retry-After` until 3 s before the
deadline; 401/403/409/413/422 logged, not blindly retried; never marked accepted without a
receipt. Evidence delivery runs in its own thread and never delays predictions.

## 8. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Label/date leakage | past-only features, label NaN on last row, cutoff ≤ as_of guard, leakage tests |
| Near-random target | Brier-first evaluation, shrinkage to base rate |
| Replay discontinuous with dev CSV | gap/scale guard + warm-up retrain on replay bars |
| Malformed bars | per-row validation, abstain only if the as-of bar is unsafe |
| Duplicate/conflicting submissions | decision store + identical retry, tests for restart/lost receipt |
| Retraining blocks deadline | background thread, `Poll even when training is running` |
| Secret leakage | `.env` ignored, token never logged, Slack URL injected at runtime, DVC key in `config.local` |
| Bad candidate promoted | fixed gate, rollback, audit trail in registry + MLflow |

## 9. Debugging log (what went wrong and how it was found)
1. **Plain logistic lost to baseline** (walk-forward) → shrinkage design (§4).
2. **pip stuck resolving `dvc-s3`/`aiobotocore`** → split installs, DVC in its own venv.
3. **MLflow 3 rejects file store** → tests opt in via `MLFLOW_ALLOW_FILE_STORE`; deployment uses a server.
4. **Azure:** `SubscriptionNotFound` (provider unregistered) → registered `Microsoft.Storage`;
   `RequestDisallowedByAzure` (student region policy) → eastasia; fresh-clone `dvc pull` used the
   local CLI identity (`AuthorizationPermissionMismatch`) → anonymous HTTPS `public` remote.
5. **Hand-typed row count** in the data manifest (1006) contradicted the data (1007) → corrected.
6. **Tests wrote into the production MLflow server** from inside the container → forced local store, deleted 11 polluted runs.
7. **App raced MLflow at start-up** → healthcheck + `service_healthy`.
8. **Mock demo abstained on every event**: the bootstrap model was trained through 2018-02-07 but the mock replayed Dec 2017 → the cutoff guard correctly refused it. Fixes: self-healing retrain on data ≤ as_of; exclude leaky incumbents from the gate; no-model tolerance (§6).
9. **Git Bash rewrote container paths** (`/state/x` → `C:/Program Files/Git/state/x`) → `MSYS_NO_PATHCONV=1`; initial misdiagnosis ("gate rejected bootstrap") was checked and disproved by running the gate on both CSVs (both promoted).
10. **CI smoke test** failed on an upper-case GHCR repository name → lowercase image name.

## 11. Evaluator connection pop-up (runtime replay switch)
**Decision:** the home page (`GET /`) opens a pop-up where the evaluator enters their market API
base URL, bearer token and (optionally) session id. `POST /config/replay` switches the running
agent to replay mode without SSH or a redeploy.

**Justification and safeguards**
* The evaluator has no SSH access to the VM, so the `.env` switch alone would need the student to
  apply it; the pop-up lets them test against their own server at any time. The `.env` path is
  unchanged and still takes priority (if `DATA_MODE=replay` is set in the environment, it is used).
* The connection is checked first (`GET /v1/session` with the token): unreachable server (502),
  rejected token (400), session mismatch (400) and invalid URL (422) leave the running agent untouched.
* The session id may be left empty: the id the server reports is used, which avoids typing errors.
* **URL-only connection:** if the student puts the issued token in `.env` (`MARKET_API_TOKEN`) while
  staying in offline mode, the evaluator can leave the token empty and type only the base URL. The
  preset token is used server-side, never shown, not copied into `replay_config.json`, and sent
  only to hosts in `MARKET_API_ALLOWED_HOSTS` (if set), so a visitor cannot make the service
  leak it to their own server. Without a preset token the pop-up answers `TOKEN_REQUIRED`.
* The token is stored only in the state volume (`replay_config.json`, mode 600) and is never returned
  by any endpoint or written to logs. The connection survives container restarts.
* The first connection is open (the service is public by design); **changing or disconnecting an
  active connection requires its current token** (constant-time comparison), so a random visitor
  cannot redirect or stop the evaluator's run.
* Only the connection can change. Drift and gate thresholds stay frozen in `config.py`.
* The switch stops the old agent (its sleeps wake immediately) and waits for it to exit before the
  new one starts, so two listeners never submit at once (409 BUSY if it is mid-submission).

## 12. Slack notification when a retrained model is promoted
**Decision:** new alert `NvdaModelPromoted` (severity info) on
`increase(nvda_model_retrain_promotions_total[10m]) > 0`, labelled with the retrain reason and the
Prometheus job (main app or drift demo), and naming the new serving version from `nvda_model_info`.

**Justification:** before this, Slack showed drift (retrain started) and gate rejections, but a
successful retrain was only visible on `/model` or Grafana. A separate counter is used instead of
`nvda_model_retrains_total{outcome="promoted"}` because that one also counts the bootstrap model,
which would post a misleading "promoted" message on every restart. The label series are created at
start-up so `increase()` sees the very first promotion. The rule is validated with
`promtool check rules` (7 rules).

## 13. Commercial limitations
Probabilities are close to the base rate by design; the measured edge is small (+0.6 % Brier
skill out of sample) and may vanish in new regimes. Daily bars only, one stock, no news or
fundamentals. Not investment advice; no guarantee of returns; data availability and quality
depend on the upstream API.
