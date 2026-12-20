"""Definition-driven source build environment for native and venv hosts.

Both the Python-venv installer and the native installers run source recipes
through shared primitives. They must compose the same declared build
environment: the active Studio CUDA toolkit, the build variables, the managed
per-install caches, and the shared Rust toolchain. This module keeps that
composition in one place so a native source build and a wheel build see the
same variables.
"""

from __future__ import annotations

import os
from typing import Any, Dict


async def compose_definition_build_env(
    host: Any,
    definition: Any,
    *,
    install_dir: str,
    venv_path: str = "",
    venv_python: str = "",
    pin_cuda_host_compiler: bool = False,
) -> Dict[str, str]:
    """Compose the environment a definition's source build runs under.

    ``host`` supplies the shared path/Rust hooks (``_prepend_path`` and
    ``_managed_tools_dir``); the remaining inputs are explicit so the same
    helper serves both installer families and test doubles.
    """
    lifecycle = dict(getattr(definition, "lifecycle", {}) or {})
    if not lifecycle:
        # Test doubles (and any legacy host without a definition) expose the
        # lifecycle through the same accessor the venv installer used.
        lifecycle = dict(host._lifecycle() or {})
    env = dict(os.environ)
    if str(lifecycle.get("build_env") or "") == "cuda":
        from backend.cuda_installer import get_cuda_installer

        env.update(get_cuda_installer().get_cuda_env())
        fallback = str(lifecycle.get("cuda_home_fallback") or "")
        if fallback and not env.get("CUDA_HOME"):
            env["CUDA_HOME"] = fallback
            host._prepend_path(env, os.path.join(fallback, "bin"))
            env["LD_LIBRARY_PATH"] = (
                f"{os.path.join(fallback, 'lib64')}:{env.get('LD_LIBRARY_PATH', '')}"
            )
        if pin_cuda_host_compiler:
            cuda_root = str(env.get("CUDA_HOME") or env.get("CUDA_PATH") or "")
            if cuda_root:
                from backend.cuda_host_compiler import cuda12_runtime_host_compiler_env

                for name, value in cuda12_runtime_host_compiler_env(cuda_root).items():
                    env.setdefault(name, value)
    if venv_path:
        env["VIRTUAL_ENV"] = venv_path
    # A source build compiles the same kernels the server will JIT. Point the
    # profile's managed caches at the install dir now, so the build's
    # artifacts are already there when the first start reads them.
    from backend.engines.caches import resolve_profile_caches
    from backend.engines.definitions.schema import DefinitionError

    profile_env: Dict[str, Any] = {}
    if definition is not None:
        try:
            profile_env = dict(definition.profile("").get("env") or {})
        except DefinitionError:
            profile_env = {}
    managed_caches = resolve_profile_caches(profile_env, {"install_dir": install_dir})
    env.update(managed_caches)
    if "XDG_CACHE_HOME" in managed_caches and "HF_HOME" not in env:
        # A build that downloads model assets must not fill the version's
        # cache tree; keep them in Studio's shared model cache.
        from backend.paths import studio_data_dir

        model_cache_root = os.path.join(studio_data_dir(), "hf-cache")
        env.setdefault("HF_HOME", model_cache_root)
        env.setdefault("TORCH_HOME", os.path.join(model_cache_root, "torch"))
    declared = dict(lifecycle.get("build_env_vars") or {})
    # Host-derived nvcc parallelism for every engine whose build reads
    # NVCC_THREADS (SGLang's kernel builds, torch extensions, 1Cat): the
    # service environment must not decide it, and a definition that wants a
    # fixed value still pins it through build_env_vars.
    if "NVCC_THREADS" not in declared:
        from backend.engines.python.fork_build import host_nvcc_threads

        env["NVCC_THREADS"] = str(
            host_nvcc_threads(
                declared.get("TORCH_CUDA_ARCH_LIST") or env.get("TORCH_CUDA_ARCH_LIST")
            )
        )
    for name, value in declared.items():
        env.setdefault(str(name), str(value))
    if lifecycle.get("build_rust"):
        from backend.engines.python.rust_toolchain import compose_rust_env

        await compose_rust_env(host, env, host._managed_tools_dir("rust"))
    if venv_python:
        # The venv must stay ahead of cargo/rustup shims in PATH.
        host._prepend_path(env, os.path.dirname(venv_python))
    return env


__all__ = ["compose_definition_build_env"]
