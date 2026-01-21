"""
Audit logging for Tier-1 compliance.

Every prediction must be traceable for:
- Model version used
- Input features
- Output predictions
- Timestamp
- User/system that requested it
"""

import hashlib
import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AuditRecord:
    """Record of a single prediction for audit trail."""

    timestamp: str
    request_id: str
    model_name: str
    model_version: str
    input_hash: str
    output_hash: str
    predictions: List[float]
    features_used: List[str]
    inference_time_ms: float
    memory_mb: float
    user_id: str
    store_id: int
    item_ids: List[int]
    status: str = "success"
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), default=str)


class AuditLogger:
    """
    Log all predictions for compliance and debugging.

    Provides:
    - Immutable audit trail
    - Cryptographic hashing of inputs/outputs
    - Query capabilities for auditors
    - Retention policy support
    """

    def __init__(
        self,
        log_path: str = "compliance/logs/",
        retention_days: int = 365,
        enable_encryption: bool = False,
    ):
        """
        Initialize audit logger.

        Args:
            log_path: Path to store audit logs
            retention_days: Days to retain logs
            enable_encryption: Whether to encrypt sensitive data
        """
        self.log_path = Path(log_path)
        self.log_path.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self.enable_encryption = enable_encryption

        # In-memory buffer for batch writes
        self._buffer: List[AuditRecord] = []
        self._buffer_size = 100

    def log_prediction(
        self,
        request_id: str,
        model_name: str,
        model_version: str,
        input_data: Dict[str, Any],
        predictions: List[float],
        inference_time_ms: float,
        memory_mb: float,
        user_id: str,
        store_id: int,
        item_ids: List[int],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AuditRecord:
        """
        Create and store audit record.

        Args:
            request_id: Unique request identifier
            model_name: Name of model used
            model_version: Version of model
            input_data: Input features dictionary
            predictions: Output predictions
            inference_time_ms: Inference time
            memory_mb: Memory used
            user_id: User or system identifier
            store_id: Store identifier
            item_ids: Item identifiers
            metadata: Additional metadata

        Returns:
            Created AuditRecord
        """
        record = AuditRecord(
            timestamp=datetime.utcnow().isoformat() + "Z",
            request_id=request_id,
            model_name=model_name,
            model_version=model_version,
            input_hash=self._hash_data(input_data),
            output_hash=self._hash_data(predictions),
            predictions=predictions,
            features_used=list(input_data.keys()) if isinstance(input_data, dict) else [],
            inference_time_ms=inference_time_ms,
            memory_mb=memory_mb,
            user_id=user_id,
            store_id=store_id,
            item_ids=item_ids,
            metadata=metadata or {},
        )

        self._write_record(record)
        return record

    def log_error(
        self,
        request_id: str,
        model_name: str,
        model_version: str,
        error_message: str,
        user_id: str,
        store_id: int,
        item_ids: List[int],
    ) -> AuditRecord:
        """Log a failed prediction attempt."""
        record = AuditRecord(
            timestamp=datetime.utcnow().isoformat() + "Z",
            request_id=request_id,
            model_name=model_name,
            model_version=model_version,
            input_hash="",
            output_hash="",
            predictions=[],
            features_used=[],
            inference_time_ms=0,
            memory_mb=0,
            user_id=user_id,
            store_id=store_id,
            item_ids=item_ids,
            status="error",
            error_message=error_message,
        )

        self._write_record(record)
        return record

    def _hash_data(self, data: Any) -> str:
        """Create deterministic hash of data."""
        try:
            data_str = json.dumps(data, sort_keys=True, default=str)
            return hashlib.sha256(data_str.encode()).hexdigest()[:16]
        except Exception:
            return hashlib.sha256(str(data).encode()).hexdigest()[:16]

    def _write_record(self, record: AuditRecord):
        """Write record to log file."""
        self._buffer.append(record)

        if len(self._buffer) >= self._buffer_size:
            self._flush_buffer()

    def _flush_buffer(self):
        """Flush buffer to disk."""
        if not self._buffer:
            return

        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        filename = self.log_path / f"audit_{date_str}.jsonl"

        with open(filename, "a") as f:
            for record in self._buffer:
                f.write(record.to_json() + "\n")

        logger.debug(f"Flushed {len(self._buffer)} records to {filename}")
        self._buffer.clear()

    def query_records(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        store_id: Optional[int] = None,
        model_name: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 1000,
    ) -> List[AuditRecord]:
        """
        Query audit records.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            store_id: Filter by store
            model_name: Filter by model
            status: Filter by status
            limit: Maximum records to return

        Returns:
            List of matching AuditRecords
        """
        # Flush buffer first
        self._flush_buffer()

        records = []
        log_files = sorted(self.log_path.glob("audit_*.jsonl"))

        for log_file in log_files:
            # Check date range
            file_date = log_file.stem.replace("audit_", "")
            if start_date and file_date < start_date:
                continue
            if end_date and file_date > end_date:
                continue

            with open(log_file, "r") as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        record = AuditRecord(**data)

                        # Apply filters
                        if store_id and record.store_id != store_id:
                            continue
                        if model_name and record.model_name != model_name:
                            continue
                        if status and record.status != status:
                            continue

                        records.append(record)

                        if len(records) >= limit:
                            return records
                    except Exception as e:
                        logger.warning(f"Error parsing record: {e}")

        return records

    def get_statistics(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get aggregate statistics for audit records."""
        records = self.query_records(start_date, end_date, limit=100000)

        if not records:
            return {"total_records": 0}

        inference_times = [r.inference_time_ms for r in records if r.status == "success"]
        memory_usages = [r.memory_mb for r in records if r.status == "success"]

        return {
            "total_records": len(records),
            "success_count": sum(1 for r in records if r.status == "success"),
            "error_count": sum(1 for r in records if r.status == "error"),
            "unique_stores": len(set(r.store_id for r in records)),
            "unique_models": len(set(r.model_name for r in records)),
            "avg_inference_time_ms": sum(inference_times) / len(inference_times) if inference_times else 0,
            "max_inference_time_ms": max(inference_times) if inference_times else 0,
            "avg_memory_mb": sum(memory_usages) / len(memory_usages) if memory_usages else 0,
        }

    def close(self):
        """Flush and close the logger."""
        self._flush_buffer()


def generate_request_id() -> str:
    """Generate a unique request ID."""
    return str(uuid.uuid4())
