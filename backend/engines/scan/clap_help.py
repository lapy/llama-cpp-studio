"""Generic parser for clap long-help (``<command> --help``) text.

Clap renders each option as an indented ``--flag <METAVAR>`` row (with an
optional short alias such as ``-h, --help``), followed either by a next-line
indented description block or by a same-line description separated by two or
more spaces.  ``Usage:`` blocks are ignored, including wrapped continuation
lines that begin with a flag.  Literal clap defaults (``[default: ...]``) and
possible values (``[possible values: ...]``) become the shared parameter-row
default/options fields; bare boolean flags default to ``False``.

The returned section/parameter shape is the one produced by
:mod:`backend.engines.scan.help_parsers`, so definition scanners and media-job
capability probes consume the same catalogue.  Nothing here is engine-specific.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from backend.engines.scan.help_parsers import (
    LONG_FLAG_RE,
    _build_param_row,
    _clean_description,
    _coerce_flag_default,
    _coerce_scalar_default,
    _extract_options,
    _extract_value_spec,
    _flags_from_help_spec,
    _infer_scalar_type,
    _merge_param_rows,
    _split_spec_and_description,
    group_params_into_sections,
)

_CLAP_DEFAULT_RE = re.compile(r"\[default:\s*([^\]]*)\]")
_CLAP_POSSIBLE_VALUES_RE = re.compile(
    r"\[(?:possible|allowed)\s+values?:\s*([^\]]+)\]", re.IGNORECASE
)
_OPTION_MAX_INDENT = 8
_HEADING_RE = re.compile(r"^([A-Za-z][A-Za-z0-9 /_&()-]*):\s*$")
_USAGE_RE = re.compile(r"^Usage\s*:", re.IGNORECASE)
_SKIP_SECTION_SLUGS = frozenset(
    {
        "usage",
        "arguments",
        "commands",
        "subcommands",
        "examples",
        "notes",
        "environment",
        "environment_variables",
    }
)
_LONG_OPTION_TOKEN_RE = re.compile(r"^--[A-Za-z0-9][A-Za-z0-9_.-]*(?:=.*)?$")
_SHORT_OPTION_TOKEN_RE = re.compile(r"^-[A-Za-z0-9]$")
_CLAP_REPEAT_RE = re.compile(
    r"\b(?:repeat(?:ed)? (?:this|the) flag|(?:may|can) be repeated|more than once|"
    r"multiple occurrences)\b",
    re.IGNORECASE,
)


def _section_slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "options"


def _looks_like_option_spec(spec: str) -> bool:
    """True when the leading column is a clap option definition, not prose."""
    spec = (spec or "").strip()
    if not spec.startswith("-"):
        return False
    tokens = spec.replace(",", " ").split()
    if not tokens:
        return False
    saw_flag = False
    for token in tokens:
        if token.startswith("--"):
            if not _LONG_OPTION_TOKEN_RE.match(token):
                return False
            saw_flag = True
        elif token.startswith("-") and len(token) >= 2:
            if not _SHORT_OPTION_TOKEN_RE.match(token):
                return False
            saw_flag = True
        elif token.startswith(("<", "[", "{")) or token == "...":
            # Clap metavars (<VALUE>), optional values ([VALUE]) and alternates.
            continue
        elif re.fullmatch(r"[A-Z][A-Z0-9_]*", token):
            # Some clap versions render a bare uppercase value name.
            continue
        else:
            return False
    return saw_flag


def _is_option_line(line: str) -> bool:
    if not line or not line.strip():
        return False
    indent = len(line) - len(line.lstrip(" "))
    if indent < 1 or indent > _OPTION_MAX_INDENT:
        return False
    if not line.lstrip().startswith("-"):
        return False
    spec, _description = _split_spec_and_description(line)
    return _looks_like_option_spec(spec)


def _is_heading_line(stripped: str) -> bool:
    return bool(_USAGE_RE.match(stripped) or _HEADING_RE.match(stripped))


def _extract_clap_default(description: str) -> Optional[str]:
    match = _CLAP_DEFAULT_RE.search(description or "")
    if not match:
        return None
    raw = match.group(1).strip().strip("`'\"")
    return raw or None


def _extract_clap_possible_values(description: str) -> Optional[List[str]]:
    match = _CLAP_POSSIBLE_VALUES_RE.search(description or "")
    if not match:
        return None
    values: List[str] = []
    for raw in match.group(1).split(","):
        value = raw.strip().strip("`'\"")
        if value and value not in values:
            values.append(value)
    return values or None


def _clean_clap_description(description: str) -> str:
    """Remove the clap value annotations before handing text to shared heuristics."""
    cleaned = _CLAP_DEFAULT_RE.sub("", description or "")
    cleaned = _CLAP_POSSIBLE_VALUES_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_option_block(
    block: Sequence[str], section_id: str, section_label: str
) -> Optional[dict]:
    first = block[0]
    spec, first_description = _split_spec_and_description(first)
    flags = _flags_from_help_spec(spec) or LONG_FLAG_RE.findall(spec)
    value_spec = _extract_value_spec(spec, flags)
    description = " ".join(
        part for part in [first_description, *[entry.strip() for entry in block[1:]]] if part
    ).strip()
    description = re.sub(r"\s+", " ", description)

    clap_default = _extract_clap_default(description)
    possible_values = _extract_clap_possible_values(description)
    cleaned_description = _clean_clap_description(description)
    possible_options = (
        [{"value": value, "label": value} for value in possible_values] if possible_values else None
    )

    row = _build_param_row(
        flags=flags,
        spec=spec,
        value_spec=value_spec,
        description=cleaned_description,
        section_id=section_id,
        section_label=section_label,
    )
    if not row:
        return None
    row["description"] = _clean_description(description) or row["label"]

    if possible_options:
        row["options"] = possible_options
        row["value_kind"] = "enum"
        row["type"] = "select"
        row["multiple"] = False
        row["scalar_type"] = _infer_scalar_type(
            value_spec, cleaned_description, clap_default, possible_options
        )
    elif clap_default is not None and row["value_kind"] != "flag":
        row["scalar_type"] = _infer_scalar_type(
            value_spec, cleaned_description, clap_default, row.get("options")
        )
        if row["value_kind"] == "scalar":
            row["type"] = row["scalar_type"]
    if row["value_kind"] == "scalar" and _CLAP_REPEAT_RE.search(cleaned_description):
        # Clap does not print an ellipsis for Vec<T> arguments; its doc comment
        # ("Repeat this flag ...", "may be repeated", ...) is the only hint.
        row["value_kind"] = "repeatable"
        row["type"] = "list"
        row["multiple"] = True

    if row["value_kind"] == "flag":
        if clap_default is not None:
            coerced = _coerce_flag_default(clap_default)
            row["default"] = coerced if coerced is not None else False
        else:
            row["default"] = False
    elif clap_default is not None:
        if row.get("multiple"):
            if "," in clap_default:
                row["default"] = [part.strip() for part in clap_default.split(",") if part.strip()]
            else:
                coerced = _coerce_scalar_default(clap_default, row["scalar_type"])
                row["default"] = coerced if isinstance(coerced, list) else [coerced]
        else:
            row["default"] = _coerce_scalar_default(clap_default, row["scalar_type"])
    return row


def parse_clap_help_to_sections(text: str, engine: str = "") -> List[dict]:
    """Turn clap long-help text into the shared section/parameter shape."""
    del engine
    lines = str(text or "").splitlines()
    rows: List[dict] = []
    section_id, section_label = "options", "Options"
    active = True
    in_usage = False
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))
        if in_usage:
            if not stripped:
                in_usage = False
                index += 1
                continue
            if indent == 0 and _is_heading_line(stripped):
                in_usage = False
            else:
                index += 1
                continue
        if indent == 0 and stripped:
            if _USAGE_RE.match(stripped):
                active = False
                in_usage = True
                index += 1
                continue
            heading = _HEADING_RE.match(stripped)
            if heading:
                label = heading.group(1).strip()
                slug = _section_slug(label)
                if slug in _SKIP_SECTION_SLUGS:
                    active = False
                else:
                    section_label = label
                    section_id = slug
                    active = True
                index += 1
                continue
        if not active or not _is_option_line(line):
            index += 1
            continue
        block = [line]
        index += 1
        while index < len(lines):
            nxt = lines[index]
            nxt_stripped = nxt.strip()
            nxt_indent = len(nxt) - len(nxt.lstrip(" "))
            if nxt_stripped and nxt_indent == 0:
                break
            if _is_option_line(nxt):
                break
            block.append(nxt)
            index += 1
        row = _parse_option_block(block, section_id, section_label)
        if row:
            rows.append(row)
    return group_params_into_sections(_merge_param_rows(rows))


def clap_help_flags(sections: Iterable[Mapping[str, Any]]) -> Tuple[str, ...]:
    """All flags advertised by parsed clap sections, long and short, in order."""
    flags: List[str] = []
    for section in sections or ():
        for param in section.get("params") or ():
            for flag in param.get("flags") or ():
                if isinstance(flag, str) and flag.startswith("-") and flag not in flags:
                    flags.append(flag)
            primary = param.get("primary_flag")
            if isinstance(primary, str) and primary.startswith("-") and primary not in flags:
                flags.append(primary)
    return tuple(flags)


def missing_advertised_flags(
    required_flags: Iterable[str], sections: Iterable[Mapping[str, Any]]
) -> Tuple[str, ...]:
    """Required manifest flags absent from the scanned help, sorted for stable reporting."""
    advertised = set(clap_help_flags(sections))
    missing = {
        flag for flag in required_flags if isinstance(flag, str) and flag and flag not in advertised
    }
    return tuple(sorted(missing))
