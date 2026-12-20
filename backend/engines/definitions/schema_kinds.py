"""Shared vocabularies for engine-definition kind validation."""

from __future__ import annotations

from typing import FrozenSet

UI_KINDS = frozenset({"audio", "sglang", "native", "venv", "ninfer", "rust_native", "maya"})
RUNTIME_KINDS: FrozenSet[str] = frozenset(
    {
        "llama_server",
        "lmdeploy",
        "onecat_vllm",
        "onecat_rt",
        "vllm",
        "sglang",
        "audio_cpp",
        "ninfer",
        "maya",
    }
)
SCANNER_KINDS: FrozenSet[str] = frozenset(
    {
        "llama_help",
        "lmdeploy_help",
        "vllm_help",
        "sglang_help",
        "sglang_diffusion_help",
        "audio_cpp",
        "ninfer_help",
        "onecat_help",
        "maya_help",
        "python_argparse_help",
    }
)
