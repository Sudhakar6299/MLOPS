"""
Model versioning registry for CropNexa MLOps.

Every trained model is stored in:
  models/registry/<model_name>/<version>/
    - model.joblib
    - label_encoder.joblib
    - manifest.json

Manifest includes:
- model_name
- version
- training_timestamp
- dataset_checksum
- configuration
- evaluation_metrics
- artifact_location
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib


class ModelRegistry:
    """File-based versioned model registry that preserves full version history."""

    def __init__(self, registry_dir: Path | str = "models/registry"):
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)

    def _next_version(self, model_name: str) -> str:
        model_dir = self.registry_dir / model_name
        if not model_dir.exists():
            return "v1"
        existing = [
            int(p.name[1:])
            for p in model_dir.iterdir()
            if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()
        ]
        next_num = max(existing, default=0) + 1
        return f"v{next_num}"

    def save_model(
        self,
        model_name: str,
        model: Any,
        label_encoder: Any,
        dataset_checksum: str,
        config: Dict[str, Any],
        metrics: Dict[str, float],
        version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save a new versioned model without overwriting previous versions."""
        ver = version or self._next_version(model_name)
        ver_dir = self.registry_dir / model_name / ver
        ver_dir.mkdir(parents=True, exist_ok=True)

        model_path = ver_dir / "model.joblib"
        le_path = ver_dir / "label_encoder.joblib"
        manifest_path = ver_dir / "manifest.json"

        joblib.dump(model, model_path)
        joblib.dump(label_encoder, le_path)

        manifest = {
            "model_name": model_name,
            "version": ver,
            "training_timestamp": datetime.now(timezone.utc).isoformat(),
            "dataset_checksum": dataset_checksum,
            "configuration": config,
            "evaluation_metrics": metrics,
            "artifact_location": str(ver_dir.as_posix()),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def list_versions(self, model_name: str) -> List[Dict[str, Any]]:
        """List all saved versions for a given model_name, sorted oldest to newest."""
        model_dir = self.registry_dir / model_name
        if not model_dir.exists():
            return []
        versions = []
        for p in model_dir.iterdir():
            manifest_path = p / "manifest.json"
            if p.is_dir() and manifest_path.exists():
                versions.append(json.loads(manifest_path.read_text(encoding="utf-8")))
        versions.sort(key=lambda m: int(m["version"][1:]) if m["version"].startswith("v") and m["version"][1:].isdigit() else 0)
        return versions

    def load_model(self, model_name: str, version: str = "latest") -> Tuple[Any, Any, Dict[str, Any]]:
        """Load a specific version (or 'latest') of a model, its label encoder, and manifest."""
        versions = self.list_versions(model_name)
        if not versions:
            raise FileNotFoundError(f"No versions found for model '{model_name}' in {self.registry_dir}")

        if version == "latest":
            manifest = versions[-1]
        else:
            matches = [v for v in versions if v["version"] == version]
            if not matches:
                raise FileNotFoundError(f"Version '{version}' not found for model '{model_name}'")
            manifest = matches[0]

        ver_dir = self.registry_dir / model_name / manifest["version"]
        model = joblib.load(ver_dir / "model.joblib")
        le = joblib.load(ver_dir / "label_encoder.joblib")
        return model, le, manifest
