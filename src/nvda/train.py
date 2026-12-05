"""`make train` / DVC `train` stage.

Development: trains on the DVC-tracked CSV (DATASET_PATH).
Inside the deployment during replay: `--source history` (or auto) trains on the currently
visible valid history the agent has persisted, never on anything beyond it.

Writes:
    <state>/models/nvda-vN/...        registry artifact (+ promotion/rejection record)
    evidence/model_manifest.json      deployed model path/version/hash, cutoff, data hash,
                                      DVC revision, MLflow run id, validation metrics
    metrics/train_metrics.json        DVC-tracked metrics
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

from .config import Settings
from .data import file_sha256, load_csv
from .registry import Registry
from .training import run_training


def dvc_data_rev(path: Path) -> dict:
    """Read the md5 that DVC recorded for the dataset (from the .dvc file or dvc.lock)."""
    info = {"dvc_file": None, "dvc_md5": None, "git_rev": None}
    dvc_file = Path(str(path) + ".dvc")
    if dvc_file.exists():
        txt = dvc_file.read_text()
        info["dvc_file"] = str(dvc_file)
        for line in txt.splitlines():
            if "md5:" in line:
                info["dvc_md5"] = line.split("md5:")[1].strip()
                break
    lock = Path("dvc.lock")
    if info["dvc_md5"] is None and lock.exists():
        lines = lock.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.strip().startswith("- path:") and line.strip().endswith(path.name):
                for nxt in lines[i + 1:i + 4]:
                    if "md5:" in nxt:
                        info["dvc_file"] = "dvc.lock"
                        info["dvc_md5"] = nxt.split("md5:")[1].strip()
                        break
                break
    try:
        info["git_rev"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                                  stderr=subprocess.DEVNULL).strip()
    except Exception:
        pass
    return info


def main(argv=None) -> int:
    s = Settings.from_env()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=s.dataset_path)
    ap.add_argument("--state", type=Path, default=s.state_path)
    ap.add_argument("--manifest", type=Path, default=s.evidence_path / "model_manifest.json")
    ap.add_argument("--metrics", type=Path, default=None)
    ap.add_argument("--source", choices=["auto", "csv", "history"], default="auto")
    ap.add_argument("--data-version", default=None)
    ap.add_argument("--trigger", default="manual")
    args = ap.parse_args(argv)

    hist_file = args.state / "history.csv"
    if args.source == "history" or (args.source == "auto" and hist_file.exists()):
        df = pd.read_csv(hist_file, dtype={"date": str})
        source = str(hist_file)
        dvc = {"dvc_file": None, "dvc_md5": None}
    else:
        df = load_csv(args.data)
        source = str(args.data)
        dvc = dvc_data_rev(args.data)
    data_version = args.data_version or (f"dvc:{dvc['dvc_md5']}" if dvc.get("dvc_md5") else f"file:{Path(source).name}")

    reg = Registry(args.state)
    res = run_training(df, reg, trigger=args.trigger, data_version=data_version, tracking_uri=s.mlflow_tracking_uri)
    serving = reg.load_serving()
    manifest = {
        "roll_no": s.roll_no,
        "serving_version": serving["version"] if serving else None,
        "serving_model_sha256": serving["sha256"] if serving else None,
        "serving_model_path": serving["meta"]["artifact"] if serving else None,
        "serving_trained_through": serving["meta"]["trained_through"] if serving else None,
        "serving_mlflow_run_id": (serving["meta"].get("mlflow_run_id") if serving else None),
        "last_training": {k: res[k] for k in ("outcome", "version", "model_sha256", "trained_through",
                                              "data_sha256", "data_version", "mlflow_run_id", "n_labeled")},
        "dataset": {"source": source, "file_sha256": file_sha256(source), "rows": int(len(df)),
                    "first_date": str(df["date"].min()), "last_date": str(df["date"].max()), **dvc},
        "validation": {"quality_gate": res["gate"],
                       "walk_forward": {k: res["walk_forward"][k] for k in ("model", "baseline", "brier_skill_vs_baseline")}
                       if res["walk_forward"] else None},
        "registry_records": reg.state()["records"],
    }
    # mlflow run id of the serving model lives in the promotion record
    for rec in reversed(manifest["registry_records"]):
        if rec.get("action") == "PROMOTE" and serving and rec["version"] == serving["version"]:
            manifest["serving_mlflow_run_id"] = rec.get("mlflow_run_id")
            break
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, default=str))
    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        wf = res["walk_forward"] or {}
        args.metrics.write_text(json.dumps({
            "wf_model_brier": wf.get("model", {}).get("brier"), "wf_baseline_brier": wf.get("baseline", {}).get("brier"),
            "wf_model_accuracy": wf.get("model", {}).get("accuracy"),
            "wf_model_balanced_accuracy": wf.get("model", {}).get("balanced_accuracy"),
            "wf_brier_skill": wf.get("brier_skill_vs_baseline"),
            "gate_candidate_brier": res["gate"]["candidate"]["brier"],
            "gate_baseline_brier": res["gate"]["baseline"]["brier"],
            "gate_passed": res["gate"]["passed"]}, indent=2))
    print(json.dumps({"outcome": res["outcome"], "version": res["version"], "serving": manifest["serving_version"],
                      "gate_passed": res["gate"]["passed"], "checks": res["gate"]["checks"],
                      "wf_model_brier": (res["walk_forward"] or {}).get("model", {}).get("brier"),
                      "wf_baseline_brier": (res["walk_forward"] or {}).get("baseline", {}).get("brier"),
                      "mlflow_run_id": res["mlflow_run_id"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
