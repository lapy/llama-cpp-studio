"""audio.cpp engine-version compatibility floor and ceiling.

Studio requires every audio.cpp version it runs to publish an OpenAPI 3.1
contract with a usable ``POST /v1/tasks/run``. The first release line that ships
that document is ``0.9.8``, so it is both the advertised minimum and the
currently validated release: earlier engines cannot scan or activate at all, and
newer releases remain outside the validated set until they are exercised.

This module maps a Studio version label (``v0.9.8``, ``release-0.9.8``,
``0.9.8``, a source build of a branch or commit, ...) to one of three states:

* ``supported`` - a release within the validated range (``0.9.8``);
* ``unsupported`` - a release outside it (newer than the ceiling, or older than
  the OpenAPI-capable minimum);
* ``unknown`` - not a release spelling (branch, commit, local build), so Studio
  makes no claim either way.

The classification is advisory. It never re-enables a version the OpenAPI
contract seam rejects; the durable matrix lives in
``docs/audio-cpp-compatibility.md``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

# The first upstream release line that ships the OpenAPI 3.1 document
# (``app/server/server_contract.json``) with ``POST /v1/tasks/run``. It is both
# the minimum build Studio can activate and the currently validated release.
VALIDATED_ENGINE_VERSION = "0.9.8"

# Earlier releases cannot scan or activate: they publish no OpenAPI contract and
# there is no v0/custom fallback.
MINIMUM_ENGINE_VERSION = "0.9.8"

# Release spellings upstream/Studio use: ``v0.9.5``, ``release-0.9.4``,
# ``0.9.3``, with an optional ``-cuda``/``+local`` build suffix. A bare
# commit, branch, or local build name does not match and stays unknown.
_RELEASE_VERSION_RE = re.compile(
    r"^(?:release[-_])?v?(?P<number>\d+\.\d+(?:\.\d+)?)(?P<suffix>[-+].*)?$",
    re.IGNORECASE,
)


def parse_engine_version(value: Any) -> Optional[str]:
    """Return the canonical ``major.minor.patch`` release for *value*.

    ``v0.9.8``, ``release-0.9.8``, ``0.9.8``, ``v0.9.8-cuda`` and
    ``release-0.9.8+local`` all parse. A bare commit, a branch, a source-build
    label (``source-main-...``), or anything else returns ``None`` - the caller
    must not infer compatibility from it.
    """
    text = _clean(value)
    if not text:
        return None
    match = _RELEASE_VERSION_RE.fullmatch(text)
    if match is None:
        return None
    parts = [int(part) for part in match.group("number").split(".")]
    while len(parts) < 3:
        parts.append(0)
    return ".".join(str(part) for part in parts)


def engine_compatibility(version: Any) -> Dict[str, Any]:
    """Classify an installed/source engine version against the ceiling.

    Returns ``engine_version`` (the parsed canonical release, or the raw label
    when it is not a release), ``validated_through``, ``supported``
    (``True``/``False``/``None``), ``status`` (``supported``/``unsupported``/
    ``unknown``), and a short human-readable ``note``. An unknown version is
    never reported as supported and never reported as unsupported: it stays
    unknown.
    """
    label = _clean(version)
    parsed = parse_engine_version(label)
    validated = VALIDATED_ENGINE_VERSION

    if parsed is None:
        note = (
            "No audio.cpp engine version was supplied; compatibility is unknown."
            if not label
            else f"'{label}' is not an audio.cpp release version; compatibility is unknown, "
            "not assumed."
        )
        return _result(label, validated, None, "unknown", note)

    number = _version_tuple(parsed)
    if number > _version_tuple(validated):
        return _result(
            parsed,
            validated,
            False,
            "unsupported",
            f"audio.cpp {parsed} is newer than the newest validated release ({validated}); "
            "it must still publish the OpenAPI 3.1 contract, but its surface has not "
            "been validated by Studio.",
        )
    if number < _version_tuple(MINIMUM_ENGINE_VERSION):
        return _result(
            parsed,
            validated,
            False,
            "unsupported",
            f"audio.cpp {parsed} predates the minimum OpenAPI-capable release Studio "
            f"can activate ({MINIMUM_ENGINE_VERSION}, OpenAPI 3.1 POST /v1/tasks/run).",
        )
    note = (
        f"audio.cpp {parsed} is the validated OpenAPI-capable release ({MINIMUM_ENGINE_VERSION})."
        if MINIMUM_ENGINE_VERSION == validated
        else f"audio.cpp {parsed} is within the validated range "
        f"({MINIMUM_ENGINE_VERSION}-{validated})."
    )
    return _result(parsed, validated, True, "supported", note)


def compatibility_fields(version: Any) -> Dict[str, Any]:
    """API-shaped compatibility fields shared by status, contract, and rows."""
    compat = engine_compatibility(version)
    return {
        "validated_through": compat["validated_through"],
        "engine_supported": compat["supported"],
        "engine_compat_note": compat["note"],
    }


def _result(
    engine_version: str,
    validated_through: str,
    supported: Optional[bool],
    status: str,
    note: str,
) -> Dict[str, Any]:
    return {
        "engine_version": engine_version,
        "validated_through": validated_through,
        "supported": supported,
        "status": status,
        "note": note,
    }


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _version_tuple(value: str) -> Tuple[int, ...]:
    return tuple(int(part) for part in value.split("."))


__all__ = [
    "MINIMUM_ENGINE_VERSION",
    "VALIDATED_ENGINE_VERSION",
    "compatibility_fields",
    "engine_compatibility",
    "parse_engine_version",
]
