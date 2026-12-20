"""Last successful Studio proxy running-model observation.

A failed lookup must not be reported as a verified empty process list. Callers
keep the previous snapshot and mark it stale until a new lookup succeeds.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional

_lock = threading.Lock()
_snapshot: Dict[str, Any] = {
    "states": {},
    "failure_reasons": {},
    "observed_at": None,
    "quality": "unreachable",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _view(
    states: Dict[str, str],
    observed_at: Optional[str],
    quality: str,
    failure_reasons: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    return {
        "quality": quality,
        "observed_at": observed_at,
        "states": states,
        "failure_reasons": dict(failure_reasons or {}),
    }


def remember_running_models(payload: Any) -> Dict[str, Any]:
    """Record a successful /running payload and return a verified observation."""
    items = payload if isinstance(payload, list) else (payload or {}).get("running") or []
    states: Dict[str, str] = {}
    failure_reasons: Dict[str, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("model")
        if not name:
            continue
        states[str(name)] = str(item.get("state") or "").lower()
        reason = item.get("failure_reason") or item.get("last_error")
        if reason:
            failure_reasons[str(name)] = str(reason)[:2048]
    observed_at = _now()
    with _lock:
        _snapshot["states"] = states
        _snapshot["failure_reasons"] = failure_reasons
        _snapshot["observed_at"] = observed_at
        _snapshot["quality"] = "verified"
    return _view(dict(states), observed_at, "verified", failure_reasons)


def stale_or_unreachable() -> Dict[str, Any]:
    """Return the last observation as stale, or unreachable when none exists."""
    with _lock:
        observed_at = _snapshot["observed_at"]
        if not observed_at:
            _snapshot["quality"] = "unreachable"
            return _view({}, None, "unreachable")
        _snapshot["quality"] = "stale"
        return _view(
            dict(_snapshot["states"]),
            observed_at,
            "stale",
            _snapshot.get("failure_reasons"),
        )


def clear_runtime_observation() -> None:
    """Drop the in-process snapshot. Tests use this so lookups do not leak."""
    with _lock:
        _snapshot["states"] = {}
        _snapshot["failure_reasons"] = {}
        _snapshot["observed_at"] = None
        _snapshot["quality"] = "unreachable"


def forget_runtime_model(name: str) -> None:
    """Clear one model's remembered state after its failed instance is removed."""
    if not name:
        return
    with _lock:
        _snapshot["states"].pop(str(name), None)
        _snapshot.get("failure_reasons", {}).pop(str(name), None)


def runtime_observation_report(now: Optional[datetime] = None) -> Dict[str, Any]:
    """Quality, timestamp, and age of the running-model snapshot.

    This is independent of a proxy health check. Unreachable and unknown
    reports do not invent a successful observation.
    """
    moment = now or datetime.now(timezone.utc)
    with _lock:
        observed_at = _snapshot["observed_at"]
        quality = _snapshot.get("quality") or "unreachable"
        states = dict(_snapshot["states"])
    age_seconds = None
    if observed_at:
        parsed = datetime.fromisoformat(observed_at)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        age_seconds = max(0, int((moment - parsed).total_seconds()))
    detail = None
    if quality in {"unreachable", "unknown"} or not observed_at:
        detail = "No successful running-model observation yet."
    return {
        "quality": quality,
        "observed_at": observed_at,
        "age_seconds": age_seconds,
        "detail": detail,
        "model_count": len(states),
    }


def runtime_fields_for(observation: Dict[str, Any], proxy_name: str) -> Dict[str, Any]:
    """Map an observation to the catalog fields for one model."""
    quality = observation.get("quality") or "unreachable"
    observed_at = observation.get("observed_at")
    if quality == "unreachable":
        return {
            "is_active": False,
            "status": None,
            "run_state": None,
            "last_error": None,
            "runtime_quality": "unreachable",
            "runtime_observed_at": None,
        }
    raw_state = (observation.get("states") or {}).get(proxy_name) or None
    failure_reason = (observation.get("failure_reasons") or {}).get(proxy_name) or None
    if raw_state == "loading":
        run_state = "loading"
    elif raw_state in ("running", "ready"):
        run_state = "running"
    elif raw_state in ("failed", "error"):
        raw_state = "failed"
        run_state = None
    else:
        run_state = None
        raw_state = None
    return {
        "is_active": run_state is not None,
        "status": raw_state,
        "run_state": run_state,
        "last_error": failure_reason if raw_state == "failed" else None,
        "runtime_quality": quality,
        "runtime_observed_at": observed_at,
    }
