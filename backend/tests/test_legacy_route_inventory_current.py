"""R102 pin: the legacy per-engine compatibility surface is empty.

Removing the legacy per-engine compatibility routers is an API-surface cutover;
the generated inventory is the blast-radius record. It is derived from the route
tree on every run, so with every compatibility module deleted it must contain no
mount rows and must not name the retired modules. The suite pins that GENERATED
content; the checked-in ``docs/legacy-route-inventory.md`` and its ``--check``
gate are refreshed by the artifact owner.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _generated_inventory() -> str:
    path = ROOT / "scripts" / "legacy-route-inventory.py"
    spec = importlib.util.spec_from_file_location("legacy_route_inventory", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build()


def test_generated_inventory_has_no_legacy_mounts():
    document = _generated_inventory()
    rows = [line for line in document.splitlines() if line.startswith("| `")]
    assert rows == [], rows
    assert "_0 legacy mounts across 0 modules._" in document
    assert "unsloth_llama_versions.py" not in document


def test_generic_router_is_not_listed_as_a_legacy_mount():
    """The generic router, the shared factory and llama/audio own surfaces are
    not compatibility delegates and must not be listed."""
    document = _generated_inventory()
    for generic in ("engine_versions.py", "llama_versions.py", "audio_cpp_versions.py"):
        assert f"`{generic}`" not in document, generic
