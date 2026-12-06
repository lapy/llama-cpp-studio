"""Architecture audit for the converted engine tree (no dead compatibility logic)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_no_runtime_branch_reads_the_exporter_tier():
    import backend.engines.registry as registry

    assert not hasattr(registry, "GENERATED_ENGINE_IDS")
    for relative in ("backend/routes/engines.py", "backend/routes/engine_versions.py"):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert "GENERATED_ENGINE_IDS" not in source, relative


def test_venv_engine_modules_and_installer_map_are_gone():
    for relative in (
        "backend/engines/lmdeploy",
        "backend/engines/vllm",
        "backend/engines/sglang",
    ):
        assert not list((ROOT / relative).glob("*.py")), relative
    assert not (ROOT / "backend/engines/unsloth_llama/installer.py").exists()
    manager_source = (ROOT / "backend/engines/llama_cpp/manager.py").read_text(encoding="utf-8")
    assert "class LlamaManager" not in manager_source
    assert "backend.engines.llama_cpp.manager" not in (
        ROOT / "backend/engines/python/cmake_source.py"
    ).read_text(encoding="utf-8")
    import backend.engines.adapters as adapters

    assert not hasattr(adapters, "_INSTALLERS")
    assert not hasattr(adapters, "_NATIVE_HOSTS")


def test_compatibility_route_modules_are_gone():
    """Every converted engine is generic-only: its legacy prefix module is deleted.

    The generic ``/api/engines/{engine_id}`` lifecycle router is the only
    per-engine lifecycle surface (Unsloth's release verbs come from its declared
    ``release_assets`` host); the definition-derived compatibility factory has
    no remaining caller in the route tree.
    """
    for relative in (
        "backend/routes/lmdeploy_versions.py",
        "backend/routes/vllm_versions.py",
        "backend/routes/onecat_vllm_versions.py",
        "backend/routes/sglang_versions.py",
        "backend/routes/unsloth_llama_versions.py",
    ):
        assert not (ROOT / relative).exists(), relative

    routes = ROOT / "backend/routes"
    for path in sorted(routes.glob("*.py")):
        if path.name == "engine_versions.py":  # defines the factory
            continue
        source = path.read_text(encoding="utf-8")
        assert "definition_compat_router" not in source, path.name


def test_legacy_scan_adapters_are_gone():
    import backend.engines.scan.scanner as scanner

    for name in (
        "scan_sglang_version",
        "scan_onecat_vllm_version",
        "_scan_sglang_runtime",
    ):
        assert not hasattr(scanner, name), name
