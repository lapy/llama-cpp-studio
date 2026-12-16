"""Pick a CUDA host compiler the installed toolkit actually supports."""

from __future__ import annotations

import os
import re
import shutil
from typing import Dict, Optional, Tuple

# nvcc rejects host compilers newer than the toolkit's supported ceiling. The
# image can carry several GCC versions (26.04 ships GCC 12/15 and adds 14 for
# CUDA), so Studio must choose one per toolkit instead of using unversioned
# ``g++`` (which is the distro default and may be too new).
_VERSION_RE = re.compile(r"cuda-(\d+)\.(\d+)(?:\.(\d+))?")


def cuda_toolkit_version(cuda_root: str) -> Optional[Tuple[int, int]]:
    """Return ``(major, minor)`` from a managed ``.../cuda-12.8.2`` path."""
    match = _VERSION_RE.search(os.path.basename(str(cuda_root or "")))
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def max_supported_gcc(cuda_version: Optional[Tuple[int, int]]) -> int:
    """Newest GCC major nvcc accepts for this CUDA version.

    Mirrors NVIDIA's host-compiler tables: CUDA 12.0-12.3 supports GCC 12,
    12.4-12.6 supports GCC 13, 12.8-12.9 supports GCC 14, and 13.x supports
    GCC 15. Unknown versions stay conservative (GCC 12).
    """
    if cuda_version is None:
        return 12
    if cuda_version >= (13, 0):
        return 15
    if cuda_version >= (12, 8):
        return 14
    if cuda_version >= (12, 4):
        return 13
    return 12


def _select_host_compiler_for(cuda_version: Optional[Tuple[int, int]]) -> Optional[str]:
    ceiling = max_supported_gcc(cuda_version)
    for major in range(ceiling, 11, -1):
        path = shutil.which(f"g++-{major}")
        if path:
            return path
    if ceiling >= 15:
        return shutil.which("g++")
    return None


def select_cuda_host_compiler(cuda_root: str) -> Optional[str]:
    """Absolute path of a supported ``g++`` for this toolkit, or ``None``.

    Versioned compilers are preferred so a distro's unversioned ``g++`` cannot
    silently be newer than nvcc accepts. Only CUDA 13 (max GCC 15) may fall
    back to the unversioned binary.
    """
    return _select_host_compiler_for(cuda_toolkit_version(cuda_root))


def _parse_cuda_version(value: Optional[str]) -> Optional[Tuple[int, int]]:
    match = re.match(r"^\s*(\d+)\.(\d+)", str(value or ""))
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _matching_gcc(gxx_path: str) -> Optional[str]:
    directory, name = os.path.split(gxx_path)
    if "g++" not in name:
        return None
    cc_name = name.replace("g++", "gcc", 1)
    return os.path.join(directory, cc_name) if directory else cc_name


def cuda12_runtime_host_compiler_env(
    cuda_root: str, cuda_version: Optional[str] = None
) -> Dict[str, str]:
    """Environment pinning nvcc's host compiler for an active CUDA 12 toolkit.

    Runtime JIT compilers (TileLang, Triton, torch extensions) invoke bare
    ``nvcc``, which ignores the C++ compiler chosen by a build system and uses
    the distro's unversioned ``g++``. On Ubuntu 26.04 that is GCC 15, which
    CUDA 12 rejects. ``NVCC_PREPEND_FLAGS`` reaches direct nvcc invocations
    (``-ccbin`` and the glibc C23 math shim when needed), while
    ``CUDAHOSTCXX``/``CC``/``CXX`` cover host compilers invoked by framework
    extension builders. CUDA 13 supports the distro compiler and is left
    alone.
    """
    version = _parse_cuda_version(cuda_version) if cuda_version else None
    if version is None:
        version = cuda_toolkit_version(cuda_root)
    if version is None or version[0] != 12:
        return {}
    gxx_path = _select_host_compiler_for(version)
    if not gxx_path:
        return {}
    flags = f"-ccbin {gxx_path}"
    from backend.cuda_glibc_compat import cuda_c23_shim_flag, needs_cuda_c23_shim

    if needs_cuda_c23_shim(cuda_version=version):
        flags = f"{flags} {cuda_c23_shim_flag(cuda_root)}"
    env = {
        "CUDAHOSTCXX": gxx_path,
        "CXX": gxx_path,
        "NVCC_PREPEND_FLAGS": flags,
    }
    gcc_path = _matching_gcc(gxx_path)
    if gcc_path:
        env["CC"] = gcc_path
    return env


__all__ = [
    "cuda12_runtime_host_compiler_env",
    "cuda_toolkit_version",
    "max_supported_gcc",
    "select_cuda_host_compiler",
]
