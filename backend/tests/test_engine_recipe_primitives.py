"""Every definition recipe must have a handler in the executor that runs it."""

from __future__ import annotations

import pytest

from backend.engines.adapters import get_engine_installer, get_native_installer
from backend.engines.definitions import load_default_engine_definitions, materialize_plan
from backend.engines.definitions.primitives import SHARED_PRIMITIVES


def _definitions():
    return load_default_engine_definitions().definitions


def test_sync_checkout_recipes_use_the_sync_executor_primitive():
    for engine_id, definition in sorted(_definitions().items()):
        recipes = dict(definition.recipes)
        if "sync" not in recipes:
            continue
        used = {step.primitive for step in materialize_plan(definition, "sync").steps}
        assert "vcs.sync" in used, engine_id
        assert "vcs.workspace_checkout" not in used, engine_id


@pytest.mark.parametrize(
    "engine_id",
    sorted(
        engine_id
        for engine_id, definition in load_default_engine_definitions().definitions.items()
        if str(getattr(definition, "native_host", "") or "").strip()
    ),
)
def test_native_recipes_have_handlers_for_every_primitive(engine_id):
    definition = _definitions()[engine_id]
    installer = get_native_installer(engine_id)
    assert installer is not None
    handlers = set(installer._plan_handler_map()) | set(SHARED_PRIMITIVES)
    for recipe_name, _steps in definition.recipes:
        plan = materialize_plan(definition, recipe_name)
        used = {step.primitive for step in plan.steps}
        missing = sorted(used - handlers)
        assert not missing, f"{engine_id}/{recipe_name}: {missing}"


@pytest.mark.parametrize(
    "engine_id",
    sorted(
        engine_id
        for engine_id, definition in load_default_engine_definitions().definitions.items()
        if str(getattr(definition, "native_host", "") or "").strip()
        and bool(getattr(definition, "lifecycle", ()))
        and any(str(name) == "sync" for name, _steps in definition.recipes)
    ),
)
def test_native_sync_route_installer_covers_every_sync_primitive(engine_id):
    """`get_engine_installer` (used by the shared sync route) must select the
    declared native host, not the generic venv installer."""
    definition = _definitions()[engine_id]
    installer = get_engine_installer(engine_id)
    native = get_native_installer(engine_id)
    assert installer is native or type(installer) is type(native)
    handlers = set(installer._plan_handler_map()) | set(SHARED_PRIMITIVES)
    plan = materialize_plan(definition, "sync")
    missing = sorted({step.primitive for step in plan.steps} - handlers)
    assert not missing, f"{engine_id}/sync: {missing}"
