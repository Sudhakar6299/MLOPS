"""
Structured inference logging and in-memory metrics monitoring for CropNexa MLOps.

Logs JSON-formatted inference events with:
- timestamp
- request_id
- model_version
- status (success / error)
- latency_ms
- error (if any)

Tracks:
- request_count
- success_count
- failure_count
- success_rate
- avg_latency_ms
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional


class InferenceMonitor:
    """Thread-safe inference metrics & structured JSON logger."""

    def __init__(self, log_file: Path | str = "logs/inference.jsonl"):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self.request_count = 0
        self.success_count = 0
        self.failure_count = 0
        self.total_latency_ms = 0.0

        self.logger = logging.getLogger("cropnexa.inference")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

    def record_event(
        self,
        request_id: str,
        model_version: str,
        status: str,
        latency_ms: float,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "model_version": model_version,
            "status": status,
            "latency_ms": round(latency_ms, 3),
            "error": error,
        }
        with self._lock:
            self.request_count += 1
            if status == "success":
                self.success_count += 1
            else:
                self.failure_count += 1
            self.total_latency_ms += latency_ms
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")

        self.logger.info(json.dumps(event))
        return event

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            success_rate = (self.success_count / self.request_count) if self.request_count > 0 else 0.0
            avg_latency = (self.total_latency_ms / self.request_count) if self.request_count > 0 else 0.0
            return {
                "request_count": self.request_count,
                "success_count": self.success_count,
                "failure_count": self.failure_count,
                "success_rate": round(success_rate, 4),
                "avg_latency_ms": round(avg_latency, 3),
            }
