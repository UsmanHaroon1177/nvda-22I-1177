"""Runtime configuration (environment) and FROZEN decision policy (code constants).

Runtime settings (URLs, tokens, paths, poll interval) come from the environment so the
instructor can change them without touching source. Decision criteria (drift thresholds,
quality-gate thresholds, sample requirements) are module constants: they are frozen in the
submitted commit and deliberately NOT read from the environment, so runtime configuration
can never override them during replay. Rationale for every value is in DECISIONS.md.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------------------
# FROZEN POLICY — see DECISIONS.md §4 (features/model), §5 (drift), §6 (quality gate)
# --------------------------------------------------------------------------------------
SYMBOL = "NVDA"
SCHEMA_VERSION = "1.0"

# Feature / model policy
MIN_HISTORY_FOR_FEATURES = 60      # rows needed before the first feature row is defined
MIN_VALID_ROWS_FOR_PREDICTION = 61  # visible valid rows required to predict at all
MODEL_C = 0.01                      # inverse L2 strength of the logistic regression
SHRINK_LAMBDA = 0.5                 # weight of the model signal added to the causal baseline
PROB_CLIP = (0.05, 0.95)            # final probability clipping (Brier risk control)

# Walk-forward evaluation
WF_FOLDS = 5
WF_TEST_SIZE = 120                  # sessions per fold (~6 months)

# Drift policy
DRIFT_REF_WINDOW = 250              # reference sessions (≈1 trading year) before recent window
DRIFT_RECENT_WINDOW = 20            # recent sessions compared to the reference
DRIFT_KS_PVALUE = 0.01 / 3          # Bonferroni-corrected two-sample KS significance, 3 tests
PERF_MIN_MATURED = 10               # matured predictions before performance drift is judged
PERF_WINDOW = 20                    # most recent matured predictions considered
PERF_BRIER_MARGIN = 0.05            # model Brier worse than baseline Brier by this ⇒ bias alert
RETRAIN_COOLDOWN_EVENTS = 10        # a still-active alert re-triggers retraining after N events

# Retraining / quality gate policy
MIN_LABELED_FOR_RETRAIN = 300       # safe labeled rows required to attempt retraining
GATE_HOLDOUT = 60                   # most recent labeled sessions held out for the gate
GATE_MIN_HOLDOUT = 40
GATE_BASELINE_TOLERANCE = 0.005     # candidate Brier ≤ baseline Brier + tol
GATE_INCUMBENT_TOLERANCE = 0.005    # candidate Brier ≤ incumbent Brier + tol
GATE_NO_MODEL_TOLERANCE = 0.02      # baseline tolerance when NO usable model exists (abstain = Brier 1)
BASELINE_LOOKBACK = 60              # instructor's baseline: UP fraction over ≤60 labels

# Submission policy
SUBMIT_SAFETY_SECONDS = 3           # stop retrying this close to the deadline
HTTP_TIMEOUT_SECONDS = 10


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


@dataclass
class Settings:
    roll_no: str = "22I-1177"
    data_mode: str = "offline"
    dataset_path: Path = Path("/data/nvda.csv")
    market_api_url: str | None = None
    market_api_token: str | None = None
    session_id: str | None = None
    poll_seconds: float = 5.0
    bars_limit: int = 750
    evidence_path: Path = Path("/evidence")
    state_path: Path = Path("/state")
    mlflow_tracking_uri: str | None = None
    agent_enabled: bool = True
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        roll = _env("ROLL_NO", "22I-1177")
        bars_limit = int(_env("BARS_LIMIT", "750"))
        if not 1 <= bars_limit <= 1500:
            raise ValueError("BARS_LIMIT must be in 1..1500")
        poll = float(_env("POLL_SECONDS", "5"))
        if poll <= 0:
            raise ValueError("POLL_SECONDS must be positive")
        mode = (_env("DATA_MODE", "offline") or "offline").lower()
        if mode not in ("offline", "replay"):
            raise ValueError("DATA_MODE must be 'offline' or 'replay'")
        url = _env("MARKET_API_URL")
        return cls(
            roll_no=str(roll),
            data_mode=mode,
            dataset_path=Path(_env("DATASET_PATH", "/data/nvda.csv")),
            market_api_url=url.rstrip("/") if url else None,
            market_api_token=_env("MARKET_API_TOKEN"),
            session_id=_env("SESSION_ID"),
            poll_seconds=poll,
            bars_limit=bars_limit,
            evidence_path=Path(_env("EVIDENCE_PATH", "/evidence")),
            state_path=Path(_env("STATE_PATH", "/state")),
            mlflow_tracking_uri=_env("MLFLOW_TRACKING_URI"),
            agent_enabled=(_env("AGENT_ENABLED", "true") or "true").lower() != "false",
        )

    def validate_for_replay(self) -> None:
        """Replay mode must reject missing credentials clearly (spec §Deployment)."""
        missing = [
            name
            for name, value in (
                ("MARKET_API_URL", self.market_api_url),
                ("MARKET_API_TOKEN", self.market_api_token or self.extra.get("token_optional")),
                ("SESSION_ID", self.session_id),
                ("ROLL_NO", self.roll_no),
            )
            if not value
        ]
        if missing:
            raise RuntimeError(
                "DATA_MODE=replay requires these environment variables: " + ", ".join(missing)
            )

    @property
    def models_dir(self) -> Path:
        return self.state_path / "models"

    def ensure_dirs(self) -> None:
        for p in (self.evidence_path, self.state_path, self.models_dir,
                  self.evidence_path / "snapshots"):
            p.mkdir(parents=True, exist_ok=True)
