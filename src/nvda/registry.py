"""File-based model registry: versioned artifacts, serving pointer, promotion and rollback.

Layout (inside the persistent STATE volume):
    models/nvda-vN/model.joblib   immutable artifact
    models/nvda-vN/meta.json      provenance (data hash, cutoff, metrics, MLflow run id)
    registry.json                 {"serving": ..., "previous": [...], "records": [...]}

The serving pointer only moves through `promote()`. Rejected candidates stay on disk
for audit but are never served. If the serving artifact fails to load or its hash no
longer matches, `load_serving()` falls back to the most recent previously promoted model.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import model as M


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class Registry:
    def __init__(self, state_path: Path):
        self.root = Path(state_path)
        self.models_dir = self.root / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "registry.json"
        self._lock = threading.RLock()
        self._loaded: dict[str, Any] | None = None   # {"version", "sha256", "artifact", "meta"}

    # ---------------------------------------------------------------- state file
    def state(self) -> dict[str, Any]:
        if self.path.exists():
            with open(self.path, encoding="utf-8") as fh:
                return json.load(fh)
        return {"serving": None, "previous": [], "records": []}

    def _save(self, st: dict[str, Any]) -> None:
        atomic_write_json(self.path, st)

    def next_version(self) -> str:
        existing = [p.name for p in self.models_dir.iterdir() if p.is_dir() and p.name.startswith("nvda-v")]
        nums = [int(n.split("v")[-1]) for n in existing if n.split("v")[-1].isdigit()]
        return f"nvda-v{max(nums, default=0) + 1}"

    # ---------------------------------------------------------------- lifecycle
    def register(self, pipe, meta: dict[str, Any]) -> dict[str, Any]:
        """Persist a candidate artifact (not yet serving). Returns its meta incl. sha256."""
        with self._lock:
            version = self.next_version()
            d = self.models_dir / version
            d.mkdir(parents=True)
            meta = {**meta, "version": version, "registered_at": utcnow()}
            sha = M.save(pipe, d / "model.joblib", meta)
            meta["model_sha256"] = sha
            meta["artifact"] = str(d / "model.joblib")
            atomic_write_json(d / "meta.json", meta)
            return meta

    def promote(self, version: str, reason: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            st = self.state()
            old = st["serving"]
            if old and old != version:
                st["previous"] = [v for v in st["previous"] if v != old] + [old]
            st["serving"] = version
            rec = {"timestamp_utc": utcnow(), "action": "PROMOTE", "version": version,
                   "previous": old, **reason}
            st["records"].append(rec)
            self._save(st)
            self._loaded = None
            self.load_serving()   # prove the new model is actually serving
            return rec

    def reject(self, version: str, reason: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            st = self.state()
            rec = {"timestamp_utc": utcnow(), "action": "REJECT", "version": version, **reason}
            st["records"].append(rec)
            self._save(st)
            return rec

    def rollback(self, reason: str) -> str | None:
        """Make the most recent previously promoted model serve again."""
        with self._lock:
            st = self.state()
            while st["previous"]:
                cand = st["previous"].pop()
                if self._try_load(cand):
                    bad = st["serving"]
                    st["serving"] = cand
                    st["records"].append({"timestamp_utc": utcnow(), "action": "ROLLBACK",
                                          "version": cand, "previous": bad, "reason": reason})
                    self._save(st)
                    return cand
            return None

    # ---------------------------------------------------------------- serving
    def meta(self, version: str) -> dict[str, Any]:
        with open(self.models_dir / version / "meta.json", encoding="utf-8") as fh:
            return json.load(fh)

    def _try_load(self, version: str) -> dict[str, Any] | None:
        try:
            meta = self.meta(version)
            path = self.models_dir / version / "model.joblib"
            sha = M.sha256_file(path)
            if sha != meta["model_sha256"]:
                raise ValueError("artifact hash mismatch")
            art = M.load(path)
            return {"version": version, "sha256": sha, "artifact": art, "meta": meta}
        except Exception:  # noqa: BLE001 — any load failure means "unusable"
            return None

    def load_serving(self) -> dict[str, Any] | None:
        """Return the loaded serving model, falling back to previous versions on failure."""
        with self._lock:
            st = self.state()
            if self._loaded and self._loaded["version"] == st["serving"]:
                return self._loaded
            if st["serving"]:
                loaded = self._try_load(st["serving"])
                if loaded is None:
                    if self.rollback(f"serving model {st['serving']} failed to load"):
                        return self.load_serving()
                self._loaded = loaded
                return loaded
            return None

    @property
    def serving_version(self) -> str | None:
        return self.state()["serving"]
