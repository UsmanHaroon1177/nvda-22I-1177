"""Prometheus metrics. Required names from the contract first, then extra operational ones.
All label combinations are pre-initialised so dashboards show zeros before the first event."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry(auto_describe=True)

# ---- required -----------------------------------------------------------------------
PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records by status",
                      ["status"], registry=REGISTRY)
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total",
                              "Invalid bars rejected by data validation", registry=REGISTRY)
DRIFT = Gauge("nvda_drift_detected", "1 if the latest drift/bias check detected drift", registry=REGISTRY)
RETRAINS = Counter("nvda_model_retrains_total", "Retraining outcomes", ["outcome"], registry=REGISTRY)
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration excluding polling",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 90), registry=REGISTRY)
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction submission attempts",
                              registry=REGISTRY)

# ---- additional ---------------------------------------------------------------------
DRIFT_STAT = Gauge("nvda_drift_statistic", "Max KS statistic across monitored series", registry=REGISTRY)
DRIFT_PVALUE = Gauge("nvda_drift_min_pvalue", "Min KS p-value across monitored series", registry=REGISTRY)
DRIFT_SERIES = Gauge("nvda_drift_series_statistic", "KS statistic per monitored series", ["series"],
                     registry=REGISTRY)
BIAS = Gauge("nvda_bias_detected", "1 if matured-outcome Brier exceeds baseline by the margin", registry=REGISTRY)
MATURED_BRIER = Gauge("nvda_matured_brier", "Rolling Brier on matured outcomes", ["model"], registry=REGISTRY)
MATURED_TOTAL = Gauge("nvda_matured_outcomes", "Predictions whose label has matured", registry=REGISTRY)
EVENTS = Counter("nvda_events_processed_total", "OPEN events processed", ["result"], registry=REGISTRY)
INVALID_LAST = Gauge("nvda_invalid_rows_last_snapshot", "Invalid rows in the latest snapshot", registry=REGISTRY)
MODEL_INFO = Gauge("nvda_model_info", "Serving model (value 1)", ["version", "sha256"], registry=REGISTRY)
MODEL_READY = Gauge("nvda_model_ready", "1 when a serving model is loaded", registry=REGISTRY)
PROMOTIONS = Counter("nvda_model_promotions_total", "Serving-model changes", registry=REGISTRY)
# Promotions caused by automatic retraining only (start-up bootstrap excluded) -> Slack alert
RETRAIN_PROMOTIONS = Counter("nvda_model_retrain_promotions_total",
                             "Retrained models promoted after passing the quality gate", ["reason"],
                             registry=REGISTRY)
RETRAIN_REASONS = ("data_drift", "bias", "warmup_rebase", "model_cutoff_after_as_of")
RETRAIN_BLOCKED = Counter("nvda_retrain_blocked_total", "Retrain requests blocked by insufficient data",
                          registry=REGISTRY)
RETRAIN_RUNNING = Gauge("nvda_retrain_in_progress", "1 while a retraining job runs", registry=REGISTRY)
LAST_PROB = Gauge("nvda_last_probability_up", "Most recent probability_up", registry=REGISTRY)
SUBMIT_ATTEMPTS = Counter("nvda_submission_attempts_total", "Prediction POST attempts by HTTP class",
                          ["result"], registry=REGISTRY)
EVIDENCE_DELIVERED = Counter("nvda_evidence_delivered_total", "Agent events accepted centrally",
                             registry=REGISTRY)
EVIDENCE_FAILED = Counter("nvda_evidence_delivery_failures_total", "Agent-event delivery failures",
                          registry=REGISTRY)
EVIDENCE_PENDING = Gauge("nvda_evidence_pending", "Agent events waiting in the outbox", registry=REGISTRY)
POLL_ERRORS = Counter("nvda_poll_errors_total", "Failed session/bars polls", registry=REGISTRY)
AGENT_STATE = Gauge("nvda_agent_state", "Current agent state (value 1)", ["state"], registry=REGISTRY)
LAST_EVENT_TS = Gauge("nvda_last_event_timestamp_seconds", "Unix time of last processed event",
                      registry=REGISTRY)

AGENT_STATES = ["STARTING", "BOOTSTRAPPING", "OFFLINE_READY", "WAITING", "PROCESSING", "SUBMITTED",
                "ABSTAINED", "CLOSED", "FINISHED", "ERROR", "CONFIG_ERROR"]

for s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(status=s)
for o in ("promoted", "rejected", "failed"):
    RETRAINS.labels(outcome=o)
for r in RETRAIN_REASONS:              # pre-create series so increase() sees the first promotion
    RETRAIN_PROMOTIONS.labels(reason=r)
for s in ("log_return", "abs_return", "log_volume"):
    DRIFT_SERIES.labels(series=s)
for m in ("model", "baseline"):
    MATURED_BRIER.labels(model=m)
for r in ("accepted", "conflict", "client_error", "transient"):
    SUBMIT_ATTEMPTS.labels(result=r)
for r in ("predicted", "abstained", "failed"):
    EVENTS.labels(result=r)


def set_state(state: str) -> None:
    for s in AGENT_STATES:
        AGENT_STATE.labels(state=s).set(1 if s == state else 0)


def set_model(version: str | None, sha: str | None) -> None:
    MODEL_INFO.clear()
    if version:
        MODEL_INFO.labels(version=version, sha256=(sha or "")[:12]).set(1)
    MODEL_READY.set(1 if version else 0)


set_state("STARTING")
