"""Parse NInfer-All's generated ``ninfer-serve --help`` catalogue.

The help layout is a fixed-width, hand-written catalogue: section headings sit
at column zero, option rows are indented two spaces, and wrapped descriptions
are padded to roughly column 32.  It is close to the llama-server layout but
uses plain headings (``MODEL & CONTEXT``) rather than dashed banners, so it
gets its own small parse-only adapter built from the shared row builders.
"""

from __future__ import annotations

import re
from typing import List

from backend.engines.scan.help_parsers import (
    LONG_FLAG_RE,
    _build_param_row,
    _extract_value_spec,
    _merge_param_rows,
    group_params_into_sections,
)


def _is_section_heading(line: str) -> bool:
    stripped = str(line or "").strip()
    if not stripped or line[:1].isspace():
        return False
    if stripped.startswith(("usage:", "-", "http://", "https://")):
        return False
    if stripped.endswith(".") or "=" in stripped:
        return False
    return bool(re.search(r"[A-Za-z]", stripped))


# Flags the ninfer runtime profile owns (``backend/engines/definitions/ninfer_all.yaml``):
# the bound model id, artifact-derived companions, the Studio port/host surface,
# and Studio-managed logging / request-metadata / device arguments. Keeping them
# out of the editable catalog stops a saved setting colliding with the launch
# the profile composes.
STUDIO_OWNED_KEYS = frozenset(
    {
        "model_id",
        "config",
        "host",
        "ngram_table",
        "loop_adapter",
        "draft_model",
        "log_level",
        "request_log_jsonl",
        "request_log_max_mib",
        "request_log_keep",
    }
)


def _is_option_line(line: str) -> bool:
    stripped = str(line or "").strip()
    if not stripped.startswith("-") or "--" not in stripped:
        return False
    indent = len(line) - len(line.lstrip(" "))
    return 1 <= indent <= 8


def _section_id(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:64] or "general"


def _split_spec_and_description(line: str) -> tuple[str, str]:
    """Split the fixed-width ninfer catalogue at the first 2+ space gap.

    Descriptions may start with another flag (``--vision-cpu   --vision with
    ...``). The shared argparse heuristic would treat that prose as an alias
    and lose the option, so the catalogue's column gap is the only delimiter.
    """
    stripped = str(line or "").strip()
    if not stripped:
        return "", ""
    parts = re.split(r"\s{2,}", stripped, maxsplit=1)
    if len(parts) == 1:
        return parts[0].strip(), ""
    return parts[0].strip(), parts[1].strip()


def parse_ninfer_serve_help_to_sections(text: str, engine: str = "") -> List[dict]:
    """Turn ``ninfer-serve --help`` text into the shared section/parameter shape."""
    del engine
    lines = str(text or "").splitlines()
    rows: List[dict] = []
    section_label = "General"
    section_id = "general"
    index = 0
    while index < len(lines):
        line = lines[index]
        if _is_section_heading(line):
            section_label = line.strip()
            if section_label.isupper():
                section_label = section_label.title()
            section_id = _section_id(section_label)
            index += 1
            continue
        if not _is_option_line(line):
            index += 1
            continue
        block = [line]
        index += 1
        while index < len(lines):
            nxt = lines[index]
            if not nxt.strip():
                index += 1
                continue
            indent = len(nxt) - len(nxt.lstrip(" "))
            if indent <= 8:
                break
            block.append(nxt)
            index += 1
        spec, first_description = _split_spec_and_description(block[0])
        flags = LONG_FLAG_RE.findall(spec)
        description = " ".join(
            part for part in [first_description, *[entry.strip() for entry in block[1:]]] if part
        ).strip()
        row = _build_param_row(
            flags=flags,
            spec=spec,
            value_spec=_extract_value_spec(spec, flags),
            description=description,
            section_id=section_id,
            section_label=section_label,
        )
        if row:
            rows.append(row)
    sections = group_params_into_sections(_merge_param_rows(rows))
    for section in sections:
        for param in section.get("params") or ():
            if param.get("key") in STUDIO_OWNED_KEYS:
                param["reserved"] = True
    return sections
