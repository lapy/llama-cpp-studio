"""Project Maya `serve/server.py --help` scan adapter.

Maya uses argparse, but its help does not print action types or argparse
defaults for several options. The generic argparse parser therefore sees
`--idle-unload SECONDS` as an integer and `--script` as a scalar. The upstream
server declares ``type=float``, ``action="append"``, and defaults ``port=8095``
and ``engine="mock"``; this adapter applies those known contract details and
reserves flags Studio owns or that do not apply to the managed server launch.
"""

from __future__ import annotations

from typing import List

from backend.engines.scan.help_parsers import (
    lmdeploy_params_to_sections,
    parse_lmdeploy_api_server_help,
)

_MAYA_RESERVED_KEYS = frozenset(
    {
        "engine",  # Studio composes --engine maya
        "config",  # model_binding flag
        "host",  # Studio composes loopback --host
        "port",  # port_binding
        "api_key",  # Studio's proxy owns client authorization
        "open",  # managed server must not launch a browser
        "parent_pipe",  # Studio launches the server directly, not via maya.py
        "script",  # mock-engine only; --engine is always maya here
        "tokenizer",  # generated JSON config owns the tokenizer path
    }
)


def parse_maya_serve_help_to_sections(text: str, engine: str = "") -> List[dict]:
    sections = lmdeploy_params_to_sections(parse_lmdeploy_api_server_help(text))
    for section in sections:
        for param in section.get("params") or []:
            key = str(param.get("key") or "")
            if key == "idle_unload":
                param["scalar_type"] = "float"
                param["type"] = "float"
            elif key == "script":
                param["value_kind"] = "repeatable"
                param["type"] = "list"
                param["multiple"] = True
                param["default"] = None
            elif key == "port":
                param["default"] = 8095
            elif key == "engine":
                param["default"] = "mock"
            if key in _MAYA_RESERVED_KEYS:
                param["reserved"] = True
    return sections
