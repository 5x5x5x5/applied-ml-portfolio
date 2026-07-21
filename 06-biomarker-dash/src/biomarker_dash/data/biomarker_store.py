"""Redis-backed persistence for biomarker readings, alerts, and patient context.

Key layout (all namespaced per patient):

* ``readings:{patient_id}:{biomarker_type}`` -- sorted set of reading IDs scored
  by event timestamp, enabling time-window and most-recent-N queries. The set is
  trimmed to ``MAX_READINGS_PER_SERIES`` and expires after ``READING_TTL_SECONDS``.
* ``reading_data:{patient_id}:{biomarker_type}`` -- hash of ``reading_id -> JSON``.
* ``alerts:{patient_id}`` / ``alert_data:{patient_id}`` -- the same pair for alerts.
* ``context:{patient_id}`` -- JSON string of the patient's clinical context.
* ``patients`` -- set of every patient ID ever seen.
* ``patient_biomarkers:{patient_id}`` -- set of biomarker types the patient has.

The Redis client is created with ``decode_responses=False`` (see
``api.main.lifespan``), so values come back as ``bytes`` and are decoded here;
the helpers also tolerate ``str`` so the in-memory test double works unchanged.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta

import redis.asyncio as aioredis

from biomarker_dash.schemas import (
    AlertStatus,
    BiomarkerReading,
    BiomarkerType,
    ClinicalAlert,
    PatientContext,
)

logger = logging.getLogger(__name__)

MAX_READINGS_PER_SERIES = 10_000
READING_TTL_SECONDS = 60 * 60 * 24 * 30  # 30 days


def _decode(value: bytes | str) -> str:
    """Normalize a Redis value (bytes or str) to str."""
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _bt_value(biomarker_type: BiomarkerType | str) -> str:
    return biomarker_type.value if isinstance(biomarker_type, BiomarkerType) else biomarker_type


class BiomarkerStore:
    """Async Redis persistence layer for the streaming pipeline and API."""

    def __init__(self, redis_client: aioredis.Redis) -> None:
        self._redis = redis_client

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    async def ping(self) -> bool:
        """Return True if Redis is reachable, False otherwise."""
        try:
            return bool(await self._redis.ping())
        except Exception:  # noqa: BLE001 - health check must never raise
            logger.warning("Redis ping failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Readings
    # ------------------------------------------------------------------

    @staticmethod
    def _index_key(patient_id: str, biomarker_type: BiomarkerType | str) -> str:
        return f"readings:{patient_id}:{_bt_value(biomarker_type)}"

    @staticmethod
    def _data_key(patient_id: str, biomarker_type: BiomarkerType | str) -> str:
        return f"reading_data:{patient_id}:{_bt_value(biomarker_type)}"

    async def store_reading(self, reading: BiomarkerReading) -> None:
        """Persist a reading and index it for time-series retrieval.

        A ``reading_id`` is generated when the incoming reading does not carry
        one, so callers can submit bare measurements.
        """
        if not reading.reading_id:
            reading.reading_id = uuid.uuid4().hex

        index_key = self._index_key(reading.patient_id, reading.biomarker_type)
        data_key = self._data_key(reading.patient_id, reading.biomarker_type)
        score = reading.timestamp.timestamp()

        pipe = self._redis.pipeline()
        pipe.hset(data_key, reading.reading_id, reading.model_dump_json())
        pipe.zadd(index_key, {reading.reading_id: score})
        # Keep only the most recent MAX_READINGS_PER_SERIES entries in the index.
        pipe.zremrangebyrank(index_key, 0, -(MAX_READINGS_PER_SERIES + 1))
        pipe.expire(index_key, READING_TTL_SECONDS)
        pipe.expire(data_key, READING_TTL_SECONDS)
        pipe.sadd("patients", reading.patient_id)
        pipe.sadd(f"patient_biomarkers:{reading.patient_id}", reading.biomarker_type.value)
        await pipe.execute()

    async def get_readings(
        self,
        patient_id: str,
        biomarker_type: BiomarkerType | str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> list[BiomarkerReading]:
        """Return readings for a patient/biomarker in chronological order.

        ``start``/``end`` bound the time window. When ``limit`` is given only the
        most recent ``limit`` readings within the window are returned (still
        ordered oldest-to-newest, which is what the trend analyzer expects).
        """
        index_key = self._index_key(patient_id, biomarker_type)
        min_score = start.timestamp() if start else "-inf"
        max_score = end.timestamp() if end else "+inf"

        ids = [_decode(i) for i in await self._redis.zrangebyscore(index_key, min_score, max_score)]
        if limit is not None and len(ids) > limit:
            ids = ids[-limit:]  # most recent N, preserving chronological order
        if not ids:
            return []

        raw = await self._redis.hgetall(self._data_key(patient_id, biomarker_type))
        payloads = {_decode(k): _decode(v) for k, v in raw.items()}

        readings: list[BiomarkerReading] = []
        for rid in ids:
            payload = payloads.get(rid)
            if payload is not None:
                readings.append(BiomarkerReading.model_validate_json(payload))
        return readings

    async def get_patient_history(
        self, patient_id: str, *, hours: int = 24
    ) -> dict[str, list[BiomarkerReading]]:
        """Return recent readings for every biomarker the patient has, keyed by type."""
        start = datetime.utcnow() - timedelta(hours=hours)
        bt_values = await self._redis.smembers(f"patient_biomarkers:{patient_id}")

        history: dict[str, list[BiomarkerReading]] = {}
        for raw_bt in bt_values:
            bt_value = _decode(raw_bt)
            readings = await self.get_readings(patient_id, bt_value, start=start)
            if readings:
                history[bt_value] = readings
        return history

    # ------------------------------------------------------------------
    # Alerts
    # ------------------------------------------------------------------

    async def store_alert(self, alert: ClinicalAlert) -> None:
        """Persist an alert and index it by creation time for the owning patient."""
        pipe = self._redis.pipeline()
        pipe.hset(f"alert_data:{alert.patient_id}", alert.alert_id, alert.model_dump_json())
        pipe.zadd(f"alerts:{alert.patient_id}", {alert.alert_id: alert.created_at.timestamp()})
        await pipe.execute()

    async def get_patient_alerts(
        self, patient_id: str, *, hours: int = 24
    ) -> list[ClinicalAlert]:
        """Return the patient's alerts created within the last ``hours``."""
        min_score = (datetime.utcnow() - timedelta(hours=hours)).timestamp()
        ids = [
            _decode(i)
            for i in await self._redis.zrangebyscore(f"alerts:{patient_id}", min_score, "+inf")
        ]
        if not ids:
            return []

        raw = await self._redis.hgetall(f"alert_data:{patient_id}")
        payloads = {_decode(k): _decode(v) for k, v in raw.items()}

        alerts: list[ClinicalAlert] = []
        for aid in ids:
            payload = payloads.get(aid)
            if payload is not None:
                alerts.append(ClinicalAlert.model_validate_json(payload))
        return alerts

    async def _update_alert(self, patient_id: str, alert_id: str, **changes: object) -> None:
        raw = await self._redis.hget(f"alert_data:{patient_id}", alert_id)
        if raw is None:
            logger.warning("Cannot update unknown alert %s for patient %s", alert_id, patient_id)
            return
        alert = ClinicalAlert.model_validate_json(_decode(raw))
        updated = alert.model_copy(update=changes)
        await self._redis.hset(f"alert_data:{patient_id}", alert_id, updated.model_dump_json())

    async def _find_alert_patient(self, alert_id: str) -> str | None:
        """Locate which patient owns an alert (API ack/resolve pass only the ID)."""
        for raw_pid in await self._redis.smembers("patients"):
            pid = _decode(raw_pid)
            if await self._redis.hget(f"alert_data:{pid}", alert_id) is not None:
                return pid
        return None

    async def acknowledge_alert(self, alert_id: str, user: str) -> None:
        """Mark a stored alert acknowledged by ``user``."""
        patient_id = await self._find_alert_patient(alert_id)
        if patient_id is None:
            logger.warning("Cannot acknowledge unknown alert %s", alert_id)
            return
        await self._update_alert(
            patient_id,
            alert_id,
            status=AlertStatus.ACKNOWLEDGED,
            acknowledged_at=datetime.utcnow(),
            acknowledged_by=user,
        )

    async def resolve_alert(self, alert_id: str) -> None:
        """Mark a stored alert resolved."""
        patient_id = await self._find_alert_patient(alert_id)
        if patient_id is None:
            logger.warning("Cannot resolve unknown alert %s", alert_id)
            return
        await self._update_alert(patient_id, alert_id, status=AlertStatus.RESOLVED)

    # ------------------------------------------------------------------
    # Patient context
    # ------------------------------------------------------------------

    async def save_patient_context(self, context: PatientContext) -> None:
        """Persist a patient's clinical context and register the patient."""
        await self._redis.set(f"context:{context.patient_id}", context.model_dump_json())
        await self._redis.sadd("patients", context.patient_id)

    async def get_patient_context(self, patient_id: str) -> PatientContext | None:
        """Return a patient's stored context, or None if unknown."""
        raw = await self._redis.get(f"context:{patient_id}")
        if raw is None:
            return None
        return PatientContext.model_validate_json(_decode(raw))

    async def list_patient_ids(self) -> list[str]:
        """Return all known patient IDs, sorted for stable output."""
        members = await self._redis.smembers("patients")
        return sorted(_decode(m) for m in members)
