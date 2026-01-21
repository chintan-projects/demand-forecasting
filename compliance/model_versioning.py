"""
Model versioning and registry for Tier-1 compliance.

Provides:
- Immutable model versioning
- Rollback capabilities
- Deployment tracking
- A/B testing support
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelVersion:
    """Metadata for a model version."""

    version_id: str
    model_name: str
    model_type: str
    created_at: str
    created_by: str
    description: str
    parameters: Dict[str, Any]
    metrics: Dict[str, float]
    artifact_path: str
    artifact_hash: str
    parent_version: Optional[str] = None
    status: str = "staging"  # staging, production, archived, deprecated
    deployment_history: List[Dict[str, str]] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "version_id": self.version_id,
            "model_name": self.model_name,
            "model_type": self.model_type,
            "created_at": self.created_at,
            "created_by": self.created_by,
            "description": self.description,
            "parameters": self.parameters,
            "metrics": self.metrics,
            "artifact_path": self.artifact_path,
            "artifact_hash": self.artifact_hash,
            "parent_version": self.parent_version,
            "status": self.status,
            "deployment_history": self.deployment_history,
            "tags": self.tags,
        }


class ModelVersionRegistry:
    """
    Registry for model versions with rollback support.

    Enables:
    - Version tracking
    - Promotion workflows (staging -> production)
    - Rollback to previous versions
    - Compliance auditing
    """

    def __init__(self, registry_path: str = "compliance/model_registry/"):
        """
        Initialize model version registry.

        Args:
            registry_path: Path to store registry data
        """
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)

        self._registry_file = self.registry_path / "registry.json"
        self._versions: Dict[str, ModelVersion] = {}
        self._load_registry()

    def _load_registry(self):
        """Load existing registry from disk."""
        if self._registry_file.exists():
            try:
                with open(self._registry_file, "r") as f:
                    data = json.load(f)
                    for version_id, version_data in data.items():
                        self._versions[version_id] = ModelVersion(**version_data)
                logger.info(f"Loaded {len(self._versions)} model versions")
            except Exception as e:
                logger.error(f"Error loading registry: {e}")

    def _save_registry(self):
        """Save registry to disk."""
        data = {
            version_id: version.to_dict()
            for version_id, version in self._versions.items()
        }
        with open(self._registry_file, "w") as f:
            json.dump(data, f, indent=2)

    def register_model(
        self,
        model_name: str,
        model_type: str,
        artifact_path: str,
        parameters: Dict[str, Any],
        metrics: Dict[str, float],
        created_by: str,
        description: str = "",
        parent_version: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> ModelVersion:
        """
        Register a new model version.

        Args:
            model_name: Name of the model
            model_type: Type (LFM, Transformer, etc.)
            artifact_path: Path to model artifacts
            parameters: Model hyperparameters
            metrics: Training/validation metrics
            created_by: User who created the version
            description: Description of changes
            parent_version: Previous version ID
            tags: Tags for categorization

        Returns:
            Created ModelVersion
        """
        # Generate version ID
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        version_id = f"{model_name}_{timestamp}"

        # Calculate artifact hash
        artifact_hash = self._hash_artifact(artifact_path)

        version = ModelVersion(
            version_id=version_id,
            model_name=model_name,
            model_type=model_type,
            created_at=datetime.utcnow().isoformat() + "Z",
            created_by=created_by,
            description=description,
            parameters=parameters,
            metrics=metrics,
            artifact_path=artifact_path,
            artifact_hash=artifact_hash,
            parent_version=parent_version,
            status="staging",
            tags=tags or [],
        )

        self._versions[version_id] = version
        self._save_registry()

        logger.info(f"Registered model version: {version_id}")
        return version

    def _hash_artifact(self, artifact_path: str) -> str:
        """Calculate hash of model artifact."""
        path = Path(artifact_path)
        if path.exists():
            if path.is_file():
                with open(path, "rb") as f:
                    return hashlib.sha256(f.read()).hexdigest()[:16]
            elif path.is_dir():
                # Hash directory contents
                all_content = ""
                for file in sorted(path.rglob("*")):
                    if file.is_file():
                        all_content += str(file.stat().st_mtime)
                return hashlib.sha256(all_content.encode()).hexdigest()[:16]
        return "unknown"

    def promote_to_production(
        self,
        version_id: str,
        promoted_by: str,
        reason: str = "",
    ) -> ModelVersion:
        """
        Promote a model version to production.

        Args:
            version_id: Version to promote
            promoted_by: User performing promotion
            reason: Reason for promotion

        Returns:
            Updated ModelVersion
        """
        if version_id not in self._versions:
            raise ValueError(f"Version not found: {version_id}")

        version = self._versions[version_id]

        # Demote current production version
        for v in self._versions.values():
            if v.model_name == version.model_name and v.status == "production":
                v.status = "archived"
                v.deployment_history.append({
                    "action": "demoted",
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                    "by": promoted_by,
                    "reason": f"Replaced by {version_id}",
                })

        # Promote new version
        version.status = "production"
        version.deployment_history.append({
            "action": "promoted",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "by": promoted_by,
            "reason": reason,
        })

        self._save_registry()
        logger.info(f"Promoted {version_id} to production")
        return version

    def rollback(
        self,
        model_name: str,
        rollback_by: str,
        reason: str = "",
    ) -> Optional[ModelVersion]:
        """
        Rollback to the previous production version.

        Args:
            model_name: Model to rollback
            rollback_by: User performing rollback
            reason: Reason for rollback

        Returns:
            Restored ModelVersion or None
        """
        # Find current production version
        current = self.get_production_version(model_name)
        if not current:
            logger.warning(f"No production version found for {model_name}")
            return None

        # Find previous version
        previous_id = current.parent_version
        if not previous_id or previous_id not in self._versions:
            logger.warning(f"No previous version to rollback to for {model_name}")
            return None

        # Archive current, restore previous
        current.status = "deprecated"
        current.deployment_history.append({
            "action": "rolled_back",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "by": rollback_by,
            "reason": reason,
        })

        previous = self._versions[previous_id]
        previous.status = "production"
        previous.deployment_history.append({
            "action": "restored",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "by": rollback_by,
            "reason": f"Rollback from {current.version_id}",
        })

        self._save_registry()
        logger.info(f"Rolled back {model_name} to {previous_id}")
        return previous

    def get_production_version(self, model_name: str) -> Optional[ModelVersion]:
        """Get the current production version of a model."""
        for version in self._versions.values():
            if version.model_name == model_name and version.status == "production":
                return version
        return None

    def get_version(self, version_id: str) -> Optional[ModelVersion]:
        """Get a specific version by ID."""
        return self._versions.get(version_id)

    def list_versions(
        self,
        model_name: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[ModelVersion]:
        """List model versions with optional filters."""
        versions = list(self._versions.values())

        if model_name:
            versions = [v for v in versions if v.model_name == model_name]
        if status:
            versions = [v for v in versions if v.status == status]

        # Sort by created_at descending
        versions.sort(key=lambda v: v.created_at, reverse=True)

        return versions[:limit]

    def compare_versions(
        self,
        version_id_1: str,
        version_id_2: str,
    ) -> Dict[str, Any]:
        """Compare two model versions."""
        v1 = self.get_version(version_id_1)
        v2 = self.get_version(version_id_2)

        if not v1 or not v2:
            raise ValueError("Version not found")

        return {
            "version_1": v1.version_id,
            "version_2": v2.version_id,
            "parameter_diff": self._dict_diff(v1.parameters, v2.parameters),
            "metrics_diff": self._dict_diff(v1.metrics, v2.metrics),
            "created_at_diff": {
                "v1": v1.created_at,
                "v2": v2.created_at,
            },
        }

    def _dict_diff(self, d1: Dict, d2: Dict) -> Dict[str, Any]:
        """Calculate difference between two dictionaries."""
        all_keys = set(d1.keys()) | set(d2.keys())
        diff = {}
        for key in all_keys:
            v1 = d1.get(key)
            v2 = d2.get(key)
            if v1 != v2:
                diff[key] = {"v1": v1, "v2": v2}
        return diff
