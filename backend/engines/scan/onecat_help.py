"""Parse 1CatRT's clap-generated ``onecat serve --help`` catalogue.

The Rust CLI is built with clap, whose long help is a flat ``Options:`` list:
six-space-indented ``--flag <METAVAR>`` rows, each followed by an
eight-space-indented description block. Clap prints literal defaults as a
trailing ``[default: ...]``; prose such as ``(default: auto-detected ...)`` is
documentation, not a fixed value, so only the bracketed form becomes a catalog
default.
"""

from __future__ import annotations

import re
from typing import List

from backend.engines.scan.help_parsers import (
    LONG_FLAG_RE,
    _build_param_row,
    _coerce_scalar_default,
    _extract_value_spec,
    _merge_param_rows,
    _split_spec_and_description,
    group_params_into_sections,
)

# Flags the onecat runtime profile owns (definitions/1catrt.yaml): the bound
# model, the Studio alias, the loopback host and port, and the gateway API key
# (Studio's proxy does not send one). A saved setting or custom argument must
# not collide with the launch the profile composes.
STUDIO_OWNED_KEYS = frozenset({"model", "served_name", "host", "port", "api_key"})

# Metavars whose values are naturally numeric but whose help has no
# ``[default: ...]`` for the shared type heuristic to learn from.
_INT_METAVARS = frozenset(
    {
        "TP",
        "PP",
        "PP_STAGE",
        "MAX_CONTEXT",
        "MAX_CONCURRENCY",
        "PREFILL_CHUNK",
        "MIN_SM_CLOCK",
        "MTP_STEPS",
        "DEFAULT_MAX_TOKENS",
        "MAX_BODY_MB",
        "MAX_QUEUE_DEPTH",
        "REQUEST_TIMEOUT_S",
        "PD_MIN_PROMPT",
        "PORT",
    }
)
_FLOAT_METAVARS = frozenset(
    {
        "GPU_MEMORY_UTIL",
        "HICACHE_GB",
        "SCHEDULE_CONSERVATIVENESS",
        "PREFIX_STATE_VRAM_RATIO",
    }
)
_CLAP_DEFAULT_RE = re.compile(r"\[default:\s*([^\]]*)\]")


def _is_option_line(line: str) -> bool:
    stripped = str(line or "").strip()
    if not stripped.startswith("-") or "--" not in stripped:
        return False
    indent = len(line) - len(line.lstrip(" "))
    return 1 <= indent <= 8


def _metavar(value_spec: str) -> str:
    token = (value_spec or "").strip().split()[0] if (value_spec or "").strip() else ""
    return token.strip("<>[]{}")


def _clap_default(description: str, scalar_type: str):
    match = _CLAP_DEFAULT_RE.search(description or "")
    if not match:
        return None
    raw = match.group(1).strip().strip("`'\"")
    return _coerce_scalar_default(raw, scalar_type)


def parse_onecat_serve_help_to_sections(text: str, engine: str = "") -> List[dict]:
    """Turn ``onecat serve --help`` text into the shared section/parameter shape."""
    del engine
    lines = str(text or "").splitlines()
    rows: List[dict] = []
    section_label = "Options"
    section_id = "options"
    index = 0
    while index < len(lines):
        line = lines[index]
        if not _is_option_line(line):
            index += 1
            continue
        block = [line]
        index += 1
        while index < len(lines):
            nxt = lines[index]
            if not nxt.strip():
                block.append(nxt)
                index += 1
                continue
            if _is_option_line(nxt):
                break
            indent = len(nxt) - len(nxt.lstrip(" "))
            if indent == 0:
                break
            block.append(nxt)
            index += 1
        spec, first_description = _split_spec_and_description(block[0])
        flags = LONG_FLAG_RE.findall(spec)
        description = " ".join(
            part for part in [first_description, *[entry.strip() for entry in block[1:]]] if part
        ).strip()
        description = re.sub(r"\s+", " ", description)
        value_spec = _extract_value_spec(spec, flags)
        row = _build_param_row(
            flags=flags,
            spec=spec,
            value_spec=value_spec,
            description=description,
            section_id=section_id,
            section_label=section_label,
        )
        if not row:
            continue
        metavar = _metavar(value_spec)
        if metavar in _FLOAT_METAVARS:
            row["scalar_type"] = "float"
        elif metavar in _INT_METAVARS:
            row["scalar_type"] = "int"
        if row["value_kind"] == "scalar":
            row["type"] = row["scalar_type"]
        if row["value_kind"] != "flag":
            row["default"] = _clap_default(description, row["scalar_type"])
        rows.append(row)
    sections = group_params_into_sections(_merge_param_rows(rows))
    for section in sections:
        for param in section.get("params") or ():
            if param.get("key") in STUDIO_OWNED_KEYS:
                param["reserved"] = True
    return sections
