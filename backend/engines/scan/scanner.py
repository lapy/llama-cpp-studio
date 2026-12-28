"""Run engine binaries --help and persist parsed params into the catalog."""

from __future__ import annotations

import os
import hashlib
import json
import subprocess
from typing import Any, List, Optional, Tuple

from backend.engines.registry import llama_server_engine_ids

from backend.engines.scan.help_parsers import (
    lmdeploy_params_to_sections,
    parse_audio_cpp_help_to_sections,
    parse_audio_cpp_inspection,
    parse_audio_cpp_loaders_json,
    parse_llama_help_to_sections,
    parse_lmdeploy_api_server_help,
    parse_sglang_diffusion_help,
    parse_sglang_launch_server_help,
    parse_vllm_serve_help,
    try_parse_json_payload,
    vllm_params_to_sections,
    sglang_params_to_sections,
)
from backend.engines.scan.maya_help import parse_maya_serve_help_to_sections
from backend.engines.scan.ninfer_help import parse_ninfer_serve_help_to_sections
from backend.engines.scan.onecat_help import parse_onecat_serve_help_to_sections
from backend.engines.params import (
    get_model_profile_entry,
    get_version_entry,
    iso_now,
    upsert_model_profile_entry,
    upsert_version_entry,
)
from backend.logging_config import get_logger
from backend.param_scan_progress import get_param_scan_session, start_param_scan

logger = get_logger(__name__)


def _clear_llama_flags_cache() -> None:
    try:
        from backend.proxy.commands import clear_supported_flags_cache

        clear_supported_flags_cache()
    except Exception:
        pass


HELP_TIMEOUT = 90


def _help_subprocess_failure_message(
    returncode: int,
    argv0: str,
    *,
    empty_stdout: bool,
    scan_engine: Optional[str] = None,
) -> str:
    """Human-readable scan failure (126/127 often mean exec/loader/shebang issues)."""
    exe = argv0 or "(unknown)"
    tail = (
        " (no stdout from --help; output may be missing or only on stderr)" if empty_stdout else ""
    )
    if returncode == 127:
        head = (
            f"process exited with code 127{tail}: the program could not be run (POSIX 127 — often "
            f"“not found” at exec or in a wrapper). Executable: {exe}. "
        )
        if scan_engine == "lmdeploy":
            return head + (
                "For LMDeploy: `lmdeploy` is usually a script; fix the venv shebang Python or a stale `venv_path`."
            )
        if scan_engine in llama_server_engine_ids():
            return head + (
                "For llama.cpp / ik_llama / Unsloth llama.cpp: wrong arch or libc (e.g. glibc binary on musl), missing shared "
                "libraries (CUDA/GGML — `.so` search path), bad `binary_path`, or a wrapper with a broken "
                "shebang. Run `file` on the binary and the same `--help` in the API container; ensure "
                "`LD_LIBRARY_PATH` includes the directory with ggml/llama shared libs (often `build/bin` next to the build)."
            )
        return head + "Check shebang, dynamic linker, and PATH/LD_LIBRARY_PATH."
    if returncode == 126:
        return (
            f"process exited with code 126{tail}: cannot execute (permission denied or not a valid executable). "
            f"Executable: {exe}"
        )
    return f"process exited with code {returncode}{tail}"


def _abs_path(p: str) -> str:
    if not p:
        return p
    if os.path.isabs(p):
        return p
    return os.path.join("/app", p.lstrip("/"))


def _abs_audio_path(path: str) -> str:
    if not path or os.path.isabs(path):
        return path
    if os.path.isdir("/app/data"):
        return os.path.normpath(os.path.join("/app", path))
    return os.path.abspath(path)


def _scan_stage(stage: str, progress: float, message: str) -> None:
    session = get_param_scan_session()
    if session is not None:
        session.set_stage(stage, progress, message)


def _scan_after_parse(text: str, sections: list, *, parser: str) -> None:
    session = get_param_scan_session()
    if session is None:
        return
    n_params = sum(len(section.get("params") or []) for section in sections or [])
    session.log(f"parser: {parser}")
    session.log_flag_coverage(text, sections or [])
    session.set_stage("parse", 78, f"Extracted {n_params} options via {parser}")


def _probe_label(argv: list) -> str:
    """Short stable label for probe timing lines."""
    from backend.param_scan_progress import _quote_argv

    return _quote_argv(argv)


def _run_help_argv(
    argv: list,
    *,
    cwd: Optional[str] = None,
    extra_env: Optional[dict] = None,
    scan_engine: Optional[str] = None,
    label: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    session = get_param_scan_session()
    if session is not None:
        session.log_command(argv, cwd=cwd, extra_env=extra_env, scan_engine=scan_engine)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    import time

    started = time.monotonic()
    try:
        r = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=HELP_TIMEOUT,
            cwd=cwd or None,
            env=env,
        )
        text = r.stdout or ""
        argv0 = argv[0] if argv else ""
        elapsed = time.monotonic() - started
        if session is not None:
            session.log(
                f"probe_time: {label or _probe_label(argv)} {elapsed:.2f}s rc={r.returncode}"
            )
        if not text.strip():
            if r.returncode != 0:
                err = _help_subprocess_failure_message(
                    r.returncode, argv0, empty_stdout=True, scan_engine=scan_engine
                )
            else:
                err = "empty help output"
            if session is not None:
                session.log_capture(argv, text, err, label=label)
            return "", err
        if r.returncode != 0:
            # Caller may still parse stdout when --help printed despite non-zero exit.
            err = _help_subprocess_failure_message(
                r.returncode, argv0, empty_stdout=False, scan_engine=scan_engine
            )
            if session is not None:
                session.log_capture(argv, text, err, label=label)
            return text, err
        if session is not None:
            session.log_capture(argv, text, None, label=label)
        return text, None
    except subprocess.TimeoutExpired:
        err = "timeout"
        if session is not None:
            session.log(
                f"probe_time: {label or _probe_label(argv)}"
                f" {time.monotonic() - started:.2f}s timeout"
            )
            session.log_capture(argv, "", err, label=label)
        return "", err
    except FileNotFoundError:
        err = "binary not found"
        if session is not None:
            session.log_capture(argv, "", err, label=label)
        return "", err
    except Exception as e:
        err = str(e)
        if session is not None:
            session.log_capture(argv, "", err, label=label)
        return "", err


def scan_llama_engine_version(engine: str, version_row: dict) -> dict:
    """engine: llama_cpp | ik_llama | unsloth_llama"""
    from backend.engines.llama_cpp.server_exec import (
        llama_help_ld_library_path,
        resolve_llama_server_invocation_paths,
    )

    binary_path = version_row.get("binary_path")
    if not binary_path:
        return _error_entry("", "missing binary_path")
    path = _abs_path(binary_path)
    exec_path, work_cwd = resolve_llama_server_invocation_paths(path)
    if not os.path.isfile(exec_path):
        return _error_entry(exec_path, f"binary not found: {exec_path}")

    ld_path = llama_help_ld_library_path(work_cwd)

    _scan_stage("help", 22, f"Running {engine} --help")
    text, run_err = _run_help_argv(
        [exec_path, "--help"],
        cwd=work_cwd if os.path.isdir(work_cwd) else None,
        extra_env={"LD_LIBRARY_PATH": ld_path},
        scan_engine=engine,
    )
    if not text.strip():
        return _error_entry(exec_path, run_err or "empty help output")
    try:
        _scan_stage("parse", 55, f"Extracting {engine} flags from --help")
        sections = parse_llama_help_to_sections(text, engine)
    except Exception as e:
        logger.exception("llama help parse failed")
        return _error_entry(exec_path, f"parse error: {e}")

    n_params = sum(len(s.get("params") or []) for s in sections)
    if n_params == 0:
        msg = run_err or (
            "No CLI flags parsed from --help. If you only see GPU/CUDA lines, the binary may have exited "
            "before usage text was printed; try running it with --help in a shell."
        )
        return _error_entry(exec_path, msg)

    _scan_after_parse(text, sections, parser="parse_llama_help_to_sections")
    return {
        "binary_path": exec_path,
        "scanned_at": iso_now(),
        "scan_error": None,
        "sections": sections,
    }


def _prefix_sections(sections: list, prefix: str) -> list:
    out = []
    for section in sections:
        row = dict(section)
        row["id"] = f"{prefix}_{section.get('id') or 'options'}"
        out.append(row)
    return out


def _audio_env(binary_path: str, *, source_path: str = "") -> dict:
    from backend.engines.audio_cpp.inspect import audio_cpp_inspect_env

    return audio_cpp_inspect_env(binary_path, source_path=source_path)


def _audio_cpp_source_root(version_row: Optional[dict], cli_path: str) -> Optional[str]:
    """Locate the audio.cpp checkout that contains ``model_specs/``.

    Non-deployment builds resolve package specs relative to the source tree, not
    the binary directory. Studio records ``source_path`` on version rows; when
    missing we walk parents of the CLI path.
    """
    candidates: List[str] = []
    if isinstance(version_row, dict):
        source = str(version_row.get("source_path") or "").strip()
        if source:
            candidates.append(os.path.abspath(source))
    cur = os.path.dirname(os.path.abspath(cli_path or ""))
    for _ in range(8):
        if not cur:
            break
        candidates.append(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        if os.path.isdir(os.path.join(candidate, "model_specs")):
            return candidate
    return None


def _audio_cpp_workdir(version_row: Optional[dict], cli_path: str) -> str:
    root = _audio_cpp_source_root(version_row, cli_path)
    if root:
        return root
    return os.path.dirname(os.path.abspath(cli_path or "")) or "."


def _audio_cpp_model_spec_override(version_row: Optional[dict], cli_path: str) -> Optional[str]:
    root = _audio_cpp_source_root(version_row, cli_path)
    if not root:
        return None
    return os.path.join(root, "model_specs")


def _resolve_model_manager_path(version_row: dict) -> str:
    """Return tools/model_manager_v2.py for the active audio.cpp tree."""
    from backend.engines.audio_cpp.model_managers import resolve_model_manager_path

    return resolve_model_manager_path(version_row=version_row)


def _probe_catalog_contract(version_row: dict) -> dict:
    """Best-effort ``model_manager_v2.py list --json`` identity probe."""
    from backend.engines.audio_cpp.model_managers import catalog_json_has_identity

    manager_path = _resolve_model_manager_path(version_row)
    if not manager_path:
        return {
            "catalog_source": "missing",
            "catalog_identity": False,
            "catalog_package_count": 0,
            "warning": None,
        }
    helper_venv = str(version_row.get("helper_venv_path") or "").strip()
    python_name = "python.exe" if os.name == "nt" else "python"
    python_subdir = "Scripts" if os.name == "nt" else "bin"
    python_bin = None
    if helper_venv:
        candidate = os.path.join(helper_venv, python_subdir, python_name)
        if os.path.isfile(candidate):
            python_bin = candidate
    if not python_bin:
        from backend.engines.audio_cpp.manager import _data_root

        default_venv = os.path.join(_data_root(), "audio-cpp", "tools", "model-manager-venv")
        candidate = os.path.join(default_venv, python_subdir, python_name)
        if os.path.isfile(candidate):
            python_bin = candidate
    if not python_bin:
        import sys

        python_bin = sys.executable
    try:
        process = subprocess.run(
            [python_bin, manager_path, "list", "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
            cwd=os.path.dirname(manager_path),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "catalog_source": "missing",
            "catalog_identity": False,
            "catalog_package_count": 0,
            "warning": f"catalog probe failed: {exc}",
        }
    if process.returncode != 0:
        return {
            "catalog_source": "ast_fallback_needed",
            "catalog_identity": False,
            "catalog_package_count": 0,
            "warning": (process.stderr or "").strip()[-400:] or "model manager list --json failed",
        }
    try:
        payload = json.loads(process.stdout)
    except json.JSONDecodeError:
        return {
            "catalog_source": "ast_fallback_needed",
            "catalog_identity": False,
            "catalog_package_count": 0,
            "warning": "model manager list --json returned non-JSON",
        }
    if not isinstance(payload, list) or not payload:
        return {
            "catalog_source": "json",
            "catalog_identity": False,
            "catalog_package_count": 0,
            "warning": "model manager catalog JSON was empty",
        }
    sample = next((row for row in payload if isinstance(row, dict)), {})
    identity = catalog_json_has_identity(sample)
    return {
        "catalog_source": "json",
        "catalog_identity": identity,
        "catalog_package_count": len(payload),
        "warning": (
            None
            if identity
            else "model_manager JSON lacks family/standalone/tasks/gated identity fields"
        ),
    }


def compute_audio_cpp_capability_delta(previous: Optional[dict], current: Optional[dict]) -> dict:
    prev_caps = (previous or {}).get("capabilities") or {}
    curr_caps = (current or {}).get("capabilities") or {}
    prev_families = set(prev_caps.get("families") or [])
    curr_families = set(curr_caps.get("families") or [])
    prev_tasks = set(prev_caps.get("tasks") or [])
    curr_tasks = set(curr_caps.get("tasks") or [])
    curr_family_tasks = (
        curr_caps.get("family_tasks") if isinstance(curr_caps.get("family_tasks"), dict) else {}
    )
    empty_task_families = sorted(
        family
        for family in curr_families
        if not (curr_family_tasks.get(family) or curr_family_tasks.get(str(family).lower()))
    )
    return {
        "added_families": sorted(curr_families - prev_families),
        "removed_families": sorted(prev_families - curr_families),
        "added_tasks": sorted(curr_tasks - prev_tasks),
        "removed_tasks": sorted(prev_tasks - curr_tasks),
        "contract_changed": bool((current or {}).get("contract_changed")),
        "catalog_source": curr_caps.get("catalog_source"),
        "discovery_source": curr_caps.get("discovery_source"),
        "families_without_tasks": empty_task_families,
        "warnings": list((current or {}).get("warnings") or []),
    }


def _audio_inspect_output_usable(text: str) -> bool:
    """True when one probe already produced parseable inspect data.

    Current audio.cpp prints ``key=value`` for ``--inspect`` even with
    ``--json``, so the combined parser handles both shapes; re-probing with the
    text variant only doubles the subprocess cost.
    """
    if not str(text or "").strip():
        return False
    try:
        parsed = parse_audio_cpp_inspection(text)
    except Exception:
        return False
    return bool(parsed.get("family") or parsed.get("task_names") or parsed.get("tasks"))


def _run_audio_cpp_loaders(
    cli_path: str, *, cwd: Optional[str] = None
) -> Tuple[Optional[dict], Optional[str]]:
    """Run ``--list-loaders --json`` once; modern builds are hard-required.

    A failure keeps a short excerpt of the captured output: a binary needing a
    newer glibc dies in the loader ("GLIBC_2.43 not found"), and activation must
    be able to tell that apart from an old build that merely lacks the flag.
    """
    from backend.engines.audio_cpp.prebuilt import first_failure_line

    workdir = cwd or os.path.dirname(cli_path)
    env = _audio_env(cli_path)
    json_text, json_error = _run_help_argv(
        [cli_path, "--list-loaders", "--json"],
        cwd=workdir,
        extra_env=env,
        scan_engine="audio_cpp",
        label="list-loaders --json",
    )
    payload = try_parse_json_payload(json_text)
    if payload is None:
        detail = json_error or "audio.cpp --list-loaders --json produced no JSON"
        excerpt = first_failure_line(json_text)
        if excerpt and excerpt not in detail:
            detail = f"{detail}: {excerpt}"
        return None, detail
    return payload, None


#: The dynamic loader's own words when a binary cannot start on this host.
_AUDIO_CPP_EXEC_FAILURE_HINTS = (
    "glibc",
    "error while loading",
    "cannot execute",
    "exec format error",
    "shared libraries",
    "no such file or directory",
)


def audio_cpp_probe_failure_is_execution(error: Optional[str]) -> bool:
    """True when a failed probe says the binary itself could not start.

    A prebuilt linked against a newer glibc dies before ``main``, so the output
    carries the loader's diagnostic; an old build that lacks ``--list-loaders
    --json`` prints usage prose instead. The probe reports text rather than an
    errno, so the loader's markers are the signal available here.
    """
    text = str(error or "").lower()
    return any(hint in text for hint in _AUDIO_CPP_EXEC_FAILURE_HINTS)


def _run_audio_cpp_inspect(
    base_argv: list,
    cli_path: str,
    *,
    cwd: Optional[str] = None,
    source_path: str = "",
) -> Tuple[str, Optional[str]]:
    """Run one ``--inspect`` probe; only re-probe when it yields nothing usable."""
    from backend.engines.audio_cpp.inspect import inspect_command_variants

    workdir = cwd or os.path.dirname(cli_path)
    env = _audio_env(cli_path, source_path=source_path)
    json_argv, text_argv = inspect_command_variants(base_argv)
    json_text, json_error = _run_help_argv(
        json_argv,
        cwd=workdir,
        extra_env=env,
        scan_engine="audio_cpp",
        label="inspect --json",
    )
    if _audio_inspect_output_usable(json_text):
        return json_text, json_error
    text, error = _run_help_argv(
        text_argv,
        cwd=workdir,
        extra_env=env,
        scan_engine="audio_cpp",
        label="inspect",
    )
    return text, error or json_error


def scan_audio_cpp_version(version_row: dict) -> dict:
    server_path = _abs_audio_path(str(version_row.get("server_binary_path") or ""))
    cli_path = _abs_audio_path(str(version_row.get("cli_binary_path") or ""))
    for name, path in (("server", server_path), ("CLI", cli_path)):
        if not path:
            return _error_entry("", f"missing audio.cpp {name} binary path")
        if not os.path.isfile(path) or not os.access(path, os.X_OK):
            return _error_entry(path, f"audio.cpp {name} binary missing or not executable")

    workdir = _audio_cpp_workdir(version_row, cli_path)
    _scan_stage("help", 18, "Running audio.cpp --help and loader listing")
    server_text, server_error = _run_help_argv(
        [server_path, "--help"],
        cwd=workdir,
        extra_env=_audio_env(server_path),
        scan_engine="audio_cpp",
    )
    cli_text, cli_error = _run_help_argv(
        [cli_path, "--help"],
        cwd=workdir,
        extra_env=_audio_env(cli_path),
        scan_engine="audio_cpp",
    )
    loaders_payload, loaders_error = _run_audio_cpp_loaders(cli_path, cwd=workdir)
    if not server_text.strip():
        return _error_entry(server_path, server_error or "empty audiocpp_server help")
    if not cli_text.strip():
        return _error_entry(cli_path, cli_error or "empty audiocpp_cli help")
    if loaders_payload is None:
        return _error_entry(
            cli_path,
            loaders_error or "audio.cpp does not provide --list-loaders --json; update audio.cpp",
        )

    try:
        _scan_stage("parse", 55, "Extracting audio.cpp server/CLI options")
        server_sections = parse_audio_cpp_help_to_sections(server_text, source="server")
        cli_sections = parse_audio_cpp_help_to_sections(cli_text, source="cli")
        loaders_meta = parse_audio_cpp_loaders_json(loaders_payload)
        families = loaders_meta["families"]
    except Exception as exc:
        logger.exception("audio.cpp help parse failed")
        return _error_entry(cli_path, f"parse error: {exc}")

    sections = [
        *_prefix_sections(server_sections, "server"),
        *_prefix_sections(cli_sections, "cli"),
    ]
    from backend.engines.audio_cpp.build_capabilities import constrain_ui_params

    sections = constrain_ui_params(sections, version_row)
    param_count = sum(len(section.get("params") or []) for section in sections)
    if param_count == 0:
        return _error_entry(cli_path, "No audio.cpp options were parsed")
    _scan_after_parse(
        "\n".join([server_text or "", cli_text or ""]),
        sections,
        parser="parse_audio_cpp_help_to_sections",
    )
    if not families:
        return _error_entry(
            cli_path,
            "No audio.cpp loader families were parsed; refusing an unverified capability scan",
        )

    task_param = next(
        (
            param
            for section in cli_sections
            for param in section.get("params") or []
            if param.get("key") == "task"
        ),
        {},
    )
    tasks = [
        str(option.get("value"))
        for option in (task_param.get("options") or [])
        if option.get("value")
    ]
    if not tasks:
        tasks = loaders_meta["tasks"]
    family_task_map = dict(loaders_meta["family_tasks"])

    from backend.engines.audio_cpp.contracts import (
        contracts_fingerprint,
        family_dependencies_map,
        load_family_contracts,
    )

    source_root = _audio_cpp_source_root(version_row, cli_path)
    family_contracts = load_family_contracts(source_root, families=families) if source_root else {}
    family_dependencies = family_dependencies_map(family_contracts)
    family_contract_tasks = {
        family: list(contract.get("tasks") or [])
        for family, contract in family_contracts.items()
        if contract.get("tasks")
    }
    for family, tasks_for_family in family_contract_tasks.items():
        if family not in family_task_map or not family_task_map.get(family):
            family_task_map[family] = list(tasks_for_family)
    family_contract_modes = {
        family: list(contract.get("modes") or [])
        for family, contract in family_contracts.items()
        if contract.get("modes")
    }

    catalog_probe = _probe_catalog_contract(version_row)
    contract_warnings = [message for message in (catalog_probe.get("warning"),) if message]
    fingerprint = hashlib.sha256(
        (
            server_text
            + "\n"
            + cli_text
            + "\n"
            + json.dumps(loaders_payload, sort_keys=True, separators=(",", ":"))
        ).encode("utf-8")
    ).hexdigest()
    previous_fp = str(version_row.get("contract_fingerprint") or "").strip()
    contract_fp = contracts_fingerprint(family_contracts) if family_contracts else ""
    if contract_fp:
        fingerprint = hashlib.sha256((fingerprint + "\n" + contract_fp).encode("utf-8")).hexdigest()
    contract_changed = bool(previous_fp and previous_fp != fingerprint)
    capabilities = {
        "families": families,
        "tasks": tasks,
        "family_tasks": family_task_map,
        "discovery_source": "json",
        "catalog_source": catalog_probe.get("catalog_source"),
        "catalog_identity": bool(catalog_probe.get("catalog_identity")),
        "catalog_package_count": int(catalog_probe.get("catalog_package_count") or 0),
        "input_modalities": ["audio", "text"],
        "output_modalities": ["audio", "text", "segments", "events"],
    }
    modes = {**family_contract_modes, **(loaders_meta.get("family_modes") or {})}
    if modes:
        capabilities["family_modes"] = modes
    if loaders_meta.get("family_policies"):
        capabilities["family_policies"] = loaders_meta["family_policies"]
    if loaders_meta.get("family_endpoints"):
        capabilities["family_endpoints"] = loaders_meta["family_endpoints"]
    if family_dependencies:
        capabilities["family_dependencies"] = family_dependencies
    if family_contracts:
        capabilities["family_contract_sources"] = {
            family: str(contract.get("source") or "")
            for family, contract in family_contracts.items()
        }
    if family_contract_tasks:
        capabilities["family_contract_tasks"] = family_contract_tasks

    from backend.engines.audio_cpp.integration import (
        AudioContractUnavailable,
        compose_version_contract,
        fetch_upstream_contract,
    )

    # OpenAPI 3.1 is mandatory: the version's checkout/install must publish a
    # usable POST /v1/tasks/run. A missing or unusable document fails the scan
    # explicitly; there is no registry/v0 fallback and no opt-in flag.
    upstream_document = fetch_upstream_contract(
        {
            "source_path": source_root,
            "server_binary_path": server_path,
            "install_dir": str(version_row.get("install_dir") or "").strip()
            or os.path.dirname(server_path),
        }
    )
    try:
        descriptor = compose_version_contract(
            capabilities,
            source_path=source_root,
            upstream=upstream_document,
            version=str(version_row.get("version") or ""),
        )
    except AudioContractUnavailable as exc:
        failure = _error_entry(server_path, str(exc))
        # Clearing both blocks prevents a previous v0 scan's capabilities from
        # surviving the merge in upsert_version_entry: a version without the
        # OpenAPI contract has no usable capability/contract claim.
        failure["capabilities"] = {}
        failure["contract"] = {}
        return failure
    capabilities["endpoints"] = sorted(
        {operation["native_path"] for operation in descriptor["operations"]}
    )
    capabilities["contract_schema"] = descriptor["schema"]
    contract_warnings = [
        *contract_warnings,
        *descriptor["drift_warnings"],
    ]

    return {
        "binary_path": server_path,
        "server_binary_path": server_path,
        "cli_binary_path": cli_path,
        "scanned_at": iso_now(),
        "scan_error": None,
        "sections": sections,
        "profiles": {},
        "capabilities": capabilities,
        "contract": descriptor,
        "contract_fingerprint": fingerprint,
        "previous_contract_fingerprint": previous_fp or None,
        "contract_changed": contract_changed,
        "warnings": [
            message
            for message in (
                server_error,
                cli_error,
                loaders_error,
                (
                    "audio.cpp CLI/help contract fingerprint changed since the last scan"
                    if contract_changed
                    else None
                ),
                *contract_warnings,
            )
            if message
        ],
    }


def audio_cpp_model_profile_fingerprint(version_row: dict, model: dict) -> str:
    from backend.engines.audio_cpp.artifact import audio_builtin_model_id

    artifact = model.get("artifact") if isinstance(model.get("artifact"), dict) else {}
    builtin_id = audio_builtin_model_id(model)
    path = artifact.get("path") or model.get("local_path") or ""
    resolved = _abs_audio_path(str(path)) if path and not builtin_id else ""
    stat_payload: dict = {}
    try:
        stat = os.stat(resolved)
        stat_payload = {
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
        }
    except OSError:
        pass
    manifest = model.get("manifest") if isinstance(model.get("manifest"), dict) else {}
    from backend.engines.audio_cpp.contracts import (
        contracts_fingerprint,
        load_family_contract,
        load_family_contracts,
    )

    cli_path = str(version_row.get("cli_binary_path") or "")
    source_root = _audio_cpp_source_root(version_row, cli_path)
    family = str(model.get("family") or "").strip()
    config = model.get("config") if isinstance(model.get("config"), dict) else {}
    engine_config = (config.get("engines") or {}).get("audio_cpp") or {}
    spec_source = engine_config.get("model_spec_override") or source_root
    contract = load_family_contract(spec_source, family) if family else None
    contracts = (
        {family: contract}
        if contract
        else (load_family_contracts(source_root) if not family else {})
    )
    binary_stat = {}
    try:
        binary = os.stat(cli_path)
        binary_stat = {"mtime_ns": binary.st_mtime_ns, "size": binary.st_size}
    except OSError:
        pass
    payload = {
        "profile_schema": 2,
        "contracts": contracts_fingerprint(contracts),
        "cli_path": os.path.realpath(cli_path) if cli_path else "",
        "cli_stat": binary_stat,
        "load_options": engine_config.get("load_options") or {},
        "model_spec_override": engine_config.get("model_spec_override"),
        "version": version_row.get("source_commit") or version_row.get("version"),
        "path": os.path.realpath(resolved) if resolved else "",
        "builtin_id": builtin_id,
        "stat": stat_payload,
        "family": model.get("family"),
        "tasks": model.get("tasks") or [],
        "manifest_fingerprint": manifest.get("capability_fingerprint")
        or manifest.get("fingerprint"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _audio_model_path(model: dict) -> str:
    from backend.engines.audio_cpp.artifact import resolve_audio_model_path

    return resolve_audio_model_path(model)


def _audio_profile_identity_section(inspection: dict, model: dict) -> dict:
    task_options = [
        {"value": task["task"], "label": task["task"]}
        for task in inspection.get("tasks") or []
        if task.get("task")
    ]
    modes = []
    for task in inspection.get("tasks") or []:
        for mode in task.get("modes") or []:
            if mode not in modes:
                modes.append(mode)
    family = inspection.get("family") or model.get("family")
    params = [
        {
            "key": "family",
            "label": "Family",
            "description": "Inspected audio.cpp loader family",
            "type": "select",
            "value_kind": "enum",
            "scalar_type": "string",
            "options": [{"value": family, "label": family}] if family else [],
            "default": family,
            "scope": "model",
            "transport": "server_config",
            "emission": {"transport": "server_config", "key": "family"},
            "required": True,
            "reserved": False,
        },
        {
            "key": "task",
            "label": "Task",
            "description": "Task exposed by the inspected package",
            "type": "select",
            "value_kind": "enum",
            "scalar_type": "string",
            "options": task_options,
            "default": (model.get("task") or (task_options[0]["value"] if task_options else None)),
            "scope": "model",
            "transport": "server_config",
            "emission": {"transport": "server_config", "key": "task"},
            "required": True,
            "reserved": False,
        },
        {
            "key": "mode",
            "label": "Mode",
            "description": "Offline or streaming session mode",
            "type": "select",
            "value_kind": "enum",
            "scalar_type": "string",
            "options": [{"value": mode, "label": mode} for mode in modes],
            "default": model.get("mode")
            or ("offline" if "offline" in modes else (modes[0] if modes else None)),
            "scope": "model",
            "transport": "server_config",
            "emission": {"transport": "server_config", "key": "mode"},
            "required": True,
            "reserved": False,
        },
    ]
    from backend.audio.model_config import selectable_package_assets

    model_path = _audio_model_path(model)
    for key, label in (("configs", "Config"), ("weights", "Weight")):
        singular = key[:-1]
        assets = selectable_package_assets(model_path, inspection.get(key) or [])
        if not assets:
            continue
        params.append(
            {
                "key": singular,
                "label": label,
                "description": f"Discovered {singular} asset",
                "type": "select",
                "value_kind": "enum",
                "scalar_type": "string",
                "options": [
                    {
                        "value": asset.get("id"),
                        "label": asset.get("id"),
                        "path": asset.get("path"),
                    }
                    for asset in assets
                ],
                "default": assets[0].get("id") if len(assets) == 1 else None,
                "scope": "model",
                "transport": "server_config",
                "emission": {"transport": "server_config", "key": singular},
                "required": False,
                "reserved": False,
                "asset_selector": True,
            }
        )
    return {"id": "model_identity", "label": "Model identity", "params": params}


def scan_audio_cpp_model_profile(
    store: Any,
    version_row: dict,
    model: dict,
    *,
    force: bool = False,
) -> dict:
    version = str(version_row.get("version") or "")
    fingerprint = audio_cpp_model_profile_fingerprint(version_row, model)
    if not force:
        cached = get_model_profile_entry(store, "audio_cpp", version, fingerprint)
        # Failed scans are persisted for UI visibility but must not stick forever —
        # retry on the next lazy load so a flaky install-time inspect can recover.
        if cached and not cached.get("scan_error"):
            inspection = cached.get("inspection")
            if isinstance(inspection, dict):
                from backend.engines.audio_cpp.voices import attach_packaged_voices

                attach_packaged_voices(
                    inspection,
                    cached.get("model_path") or _audio_model_path(model),
                    family=inspection.get("family") or model.get("family"),
                    source_path=cached.get("model_spec_source")
                    or str(version_row.get("source_path") or "")
                    or None,
                )
            return cached

    cli_path = _abs_audio_path(str(version_row.get("cli_binary_path") or ""))
    model_path = _audio_model_path(model)
    if not cli_path or not os.path.isfile(cli_path):
        profile = {
            **_error_entry(cli_path, "audio.cpp CLI binary unavailable"),
            "fingerprint": fingerprint,
        }
        upsert_model_profile_entry(store, "audio_cpp", version, fingerprint, profile)
        return profile
    from backend.engines.audio_cpp.artifact import audio_model_ready

    if not audio_model_ready(model):
        profile = {
            **_error_entry(model_path, "prepared audio.cpp model path unavailable"),
            "fingerprint": fingerprint,
        }
        upsert_model_profile_entry(store, "audio_cpp", version, fingerprint, profile)
        return profile

    workdir = _audio_cpp_workdir(version_row, cli_path)
    family = str(model.get("family") or "").strip()
    base_argv = [cli_path, "--model", model_path]
    if family:
        base_argv.extend(["--family", family])
    spec_override = _audio_cpp_model_spec_override(version_row, cli_path)
    if spec_override:
        # Prefer explicit override so scans work even when cwd is wrong.
        base_argv.extend(["--model-spec-override", spec_override])
    config = model.get("config") if isinstance(model.get("config"), dict) else {}
    engine_config = (
        ((config.get("engines") or {}).get("audio_cpp") or {}) if isinstance(config, dict) else {}
    )
    for key, value in (engine_config.get("load_options") or {}).items():
        if value is not None and str(value) != "":
            base_argv.extend(["--load-option", f"{key}={value}"])
    # User/config override wins over discovered source model_specs.
    config_spec = str(engine_config.get("model_spec_override") or "").strip()
    if config_spec:
        if "--model-spec-override" in base_argv:
            idx = base_argv.index("--model-spec-override")
            base_argv[idx + 1] = config_spec
        else:
            base_argv.extend(["--model-spec-override", config_spec])

    _scan_stage("help", 30, "Inspecting audio.cpp model profile")
    inspect_text, inspect_error = _run_audio_cpp_inspect(
        base_argv,
        cli_path,
        cwd=workdir,
        source_path=str(version_row.get("source_path") or ""),
    )
    if not inspect_text.strip() or inspect_error:
        profile = {
            **_error_entry(cli_path, inspect_error or "empty audio.cpp inspection"),
            "fingerprint": fingerprint,
        }
        upsert_model_profile_entry(store, "audio_cpp", version, fingerprint, profile)
        return profile

    help_text, help_error = _run_help_argv(
        [*base_argv, "--help"],
        cwd=workdir,
        extra_env=_audio_env(cli_path),
        scan_engine="audio_cpp",
    )
    if not help_text.strip():
        profile = {
            **_error_entry(cli_path, help_error or "empty model-aware help"),
            "fingerprint": fingerprint,
        }
        upsert_model_profile_entry(store, "audio_cpp", version, fingerprint, profile)
        return profile

    try:
        _scan_stage("parse", 60, "Extracting model-aware audio.cpp options")
        inspection = parse_audio_cpp_inspection(inspect_text)
        sections = parse_audio_cpp_help_to_sections(help_text, source="cli")
        family_name = str(inspection.get("family") or family or model.get("family") or "").strip()
        from backend.engines.audio_cpp.voices import attach_packaged_voices

        attach_packaged_voices(
            inspection,
            model_path,
            family=family_name,
            source_path=config_spec or str(version_row.get("source_path") or "") or None,
        )
        discovery_root = _audio_cpp_source_root(version_row, cli_path)
        if (config_spec or discovery_root) and family_name:
            try:
                from backend.engines.audio_cpp.contracts import load_family_contract
                from backend.engines.audio_cpp.spec_fields import (
                    merge_spec_contract_into_sections,
                )

                contract = load_family_contract(config_spec or discovery_root, family_name)
                if contract:
                    sections = merge_spec_contract_into_sections(sections, contract)
            except Exception:
                logger.exception(
                    "audio.cpp model spec option overlay failed for family=%s",
                    family_name,
                )
        applicability = {
            "families": [inspection.get("family")] if inspection.get("family") else [],
            "tasks": inspection.get("task_names") or [],
            "modes": {
                task.get("task"): task.get("modes") or [] for task in inspection.get("tasks") or []
            },
        }
        for section in sections:
            for param in section.get("params") or []:
                param["applicability"] = applicability
        sections.insert(0, _audio_profile_identity_section(inspection, model))
        profile = {
            "fingerprint": fingerprint,
            "model_id": model.get("id"),
            "model_path": model_path,
            "engine_version": version,
            "scanned_at": iso_now(),
            "scan_error": help_error,
            "inspection": inspection,
            "sections": sections,
            "applicability": applicability,
            "discovery_source_root": discovery_root,
            "model_spec_source": config_spec or discovery_root,
        }
        _scan_after_parse(help_text, sections, parser="parse_audio_cpp_help_to_sections[model]")
    except Exception as exc:
        logger.exception("audio.cpp model profile parse failed")
        profile = {
            **_error_entry(cli_path, f"model profile parse error: {exc}"),
            "fingerprint": fingerprint,
        }
    upsert_model_profile_entry(store, "audio_cpp", version, fingerprint, profile)
    return profile


def _error_entry(binary_path: str, message: str) -> dict:
    return {
        "binary_path": binary_path or None,
        "scanned_at": iso_now(),
        "scan_error": message,
        "sections": [],
    }


def _scan_llama_help(store: Any, engine: str, version_row: dict, session: Any, ver: str) -> dict:
    row = dict(version_row)
    active = store.get_active_engine_version(engine)
    if active and active.get("version") == ver and active.get("binary_path"):
        try:
            from backend.engines.llama_cpp.resolve import (
                get_active_native_proxy_binary_path,
                infer_llama_engine_for_binary,
            )

            swap_bin = get_active_native_proxy_binary_path(store)
            if swap_bin and infer_llama_engine_for_binary(store, swap_bin) == engine:
                row["binary_path"] = swap_bin
                session.log(f"using Studio proxy binary: {swap_bin}")
        except Exception as e:
            logger.debug("Active Studio proxy binary override skipped: %s", e)
    return scan_llama_engine_version(engine, row)


def _scan_audio_cpp(store: Any, engine: str, version_row: dict, session: Any, ver: str) -> dict:
    previous = get_version_entry(store, engine, str(ver)) or {}
    row = dict(version_row)
    if previous.get("contract_fingerprint"):
        row["contract_fingerprint"] = previous.get("contract_fingerprint")
    entry = scan_audio_cpp_version(row)
    if isinstance(entry, dict) and not entry.get("scan_error"):
        entry["capability_delta"] = compute_audio_cpp_capability_delta(previous, entry)
    return entry


SCANNER_KIND_DISPATCH = {
    "llama_help": _scan_llama_help,
    "audio_cpp": _scan_audio_cpp,
}


# Parse-only counterparts for scanner kinds a YAML definition may declare.
# The legacy adapters above keep owning the nine generated engines' probes
# (binary resolution, argv, venv env); these functions ONLY turn help text
# into catalog sections, reusing the same parsers so the catalog shape is
# identical. A new scanner kind still requires an explicit entry — the
# dispatch vocabulary does not grow by accident.
DEFINITION_HELP_PARSERS = {
    "llama_help": parse_llama_help_to_sections,
    "lmdeploy_help": lambda text, engine: lmdeploy_params_to_sections(
        parse_lmdeploy_api_server_help(text)
    ),
    "vllm_help": lambda text, engine: vllm_params_to_sections(parse_vllm_serve_help(text)),
    "sglang_help": lambda text, engine: sglang_params_to_sections(
        parse_sglang_launch_server_help(text)
    ),
    "sglang_diffusion_help": lambda text, engine: sglang_params_to_sections(
        parse_sglang_diffusion_help(text)
    ),
    "ninfer_help": parse_ninfer_serve_help_to_sections,
    "onecat_help": parse_onecat_serve_help_to_sections,
    "maya_help": parse_maya_serve_help_to_sections,
    # A Python server's argparse help is the same shape as LMDeploy's
    # argparse-based server help; definitions may use this generic name.
    "python_argparse_help": lambda text, engine: lmdeploy_params_to_sections(
        parse_lmdeploy_api_server_help(text)
    ),
}


def scan_definition_engine_version(engine: str, version_row: dict) -> dict:
    """Scan ``--help`` using the engine definition's YAML ``discovery`` block.

    Definition-backed engines only. The executable comes from the runtime
    profile (the same resolver the launch uses), while the probe argv and
    the parser name come from the definition — nothing about the probe is
    Python-owned. Generated engines never reach this path.
    """
    from backend.proxy.profile_launch import (
        expand_profile_path_tokens,
        profile_executable,
        profile_scan_contract,
        profile_variant_executable,
    )

    contract = profile_scan_contract(engine) or {}
    if str(contract.get("mode") or "probes") == "adapter":
        return _error_entry(
            "",
            f"{engine} definition delegates discovery to its scanner-kind adapter",
        )
    parser = str(contract.get("parser") or "")
    prefix = [str(item) for item in (contract.get("probe_argv_prefix") or [])]
    variants = [dict(item) for item in (contract.get("probe_variants") or ())]
    if not parser or (not prefix and not variants):
        return _error_entry(
            "",
            f"{engine} definition must declare discovery.parser and discovery.probe_argv_prefix",
        )
    parse = DEFINITION_HELP_PARSERS.get(parser)
    if parse is None:
        return _error_entry("", f"{engine} discovery parser {parser!r} has no parse-only adapter")

    # Ordered probe variants: use the first executable the row can supply.
    # A variant without its own executable resolves through the launch profile.
    selected = None
    last_error: Optional[Exception] = None
    for variant in variants or [{"argv_prefix": prefix}]:
        try:
            if variant.get("executable"):
                executable = profile_variant_executable(variant["executable"], engine, version_row)
            else:
                executable = profile_executable(engine, version_row)
        except Exception as exc:  # noqa: BLE001 — try the next declared variant
            last_error = exc
            continue
        selected = (
            executable,
            [str(item) for item in (variant.get("argv_prefix") or prefix)],
            str(variant.get("cwd") or contract.get("cwd") or "bin_dir"),
        )
        break
    if selected is None:
        return _error_entry(
            str((version_row or {}).get("venv_path") or ""),
            str(last_error or f"{engine} executable unavailable"),
        )
    executable, prefix, cwd_mode = selected
    try:
        prefix = expand_profile_path_tokens(prefix, version_row)
    except Exception as exc:  # noqa: BLE001 — report the typed launch failure as scan error
        return _error_entry(executable, str(exc))

    bin_dir = os.path.dirname(executable)
    venv_root = os.path.dirname(bin_dir)
    venv_bin = bin_dir if os.path.basename(bin_dir) == "bin" and os.path.isdir(venv_root) else ""
    extra_env: dict = {}
    if venv_bin:
        extra_env = {
            "VIRTUAL_ENV": venv_root,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        }
    cuda_decl = contract.get("cuda_env")
    if cuda_decl:
        # A probe that imports CUDA extensions needs the managed toolkit on
        # PATH/LD_LIBRARY_PATH, exactly like the launch environment. A string
        # declaration is the DEFAULT toolkit version when the row carries none.
        try:
            from backend.cuda_installer import get_cuda_installer

            cuda_version = (version_row or {}).get("cuda_version")
            if not cuda_version and isinstance(cuda_decl, str):
                cuda_version = cuda_decl
            cuda_env = get_cuda_installer().get_cuda_env(
                str(cuda_version) if cuda_version else None
            )
            for key, value in cuda_env.items():
                if key not in {"PATH", "LD_LIBRARY_PATH"}:
                    extra_env[key] = value
            if cuda_env.get("LD_LIBRARY_PATH"):
                extra_env["LD_LIBRARY_PATH"] = cuda_env["LD_LIBRARY_PATH"]
            cuda_path = [part for part in str(cuda_env.get("PATH") or "").split(os.pathsep) if part]
            if cuda_path:
                extra_env["PATH"] = os.pathsep.join(
                    [part for part in [venv_bin, *cuda_path] if part]
                )
        except Exception as exc:  # noqa: BLE001 — probe may still work without CUDA
            logger.debug("Could not resolve Studio CUDA for %s scan: %s", engine, exc)
    if venv_bin:
        path_parts = [part for part in str(extra_env.get("PATH") or "").split(os.pathsep) if part]
        if venv_bin not in path_parts:
            extra_env["PATH"] = os.pathsep.join([venv_bin, *path_parts])
    extra_env.update(contract.get("env_defaults") or {})
    final_env = dict(os.environ)
    final_env.update({str(key): str(value) for key, value in extra_env.items()})
    for required in contract.get("env_required") or ():
        name = str(required.get("name") or "")
        if not final_env.get(name):
            return _error_entry(
                executable,
                str(required.get("error") or f"{engine} requires {name}"),
            )

    def cwd_for(mode: str) -> str:
        if mode == "venv_root" and os.path.isdir(venv_root):
            return venv_root
        return bin_dir

    probe_cwd = cwd_for(cwd_mode)
    _scan_stage("help", 22, f"Running {engine} {' '.join(prefix)}")
    text, run_err = _run_help_argv(
        [executable, *prefix],
        cwd=probe_cwd if os.path.isdir(probe_cwd) else None,
        extra_env=extra_env,
        scan_engine=engine,
    )
    if not text.strip():
        return _error_entry(executable, run_err or "empty help output")
    try:
        _scan_stage("parse", 55, f"Extracting {engine} flags from {' '.join(prefix)}")
        sections = parse(text, engine)
    except Exception as e:
        logger.exception("definition help parse failed")
        return _error_entry(executable, f"parse error: {e}")

    n_params = sum(len(s.get("params") or []) for s in sections)
    if n_params == 0:
        return _error_entry(
            executable,
            run_err or f"No CLI flags parsed from {executable} help",
        )
    _scan_after_parse(text, sections, parser=f"definition:{parser}")
    entry = {
        "binary_path": executable,
        "scanned_at": iso_now(),
        "scan_error": None,
        "sections": sections,
    }
    if contract.get("primary_runtime"):
        entry["runtime"] = str(contract["primary_runtime"])
    return _definition_runtime_probes(
        entry,
        engine=engine,
        executable=executable,
        extra_env=extra_env,
        contract=contract,
        cwd_for=cwd_for,
    )


def _definition_runtime_probes(
    entry: dict,
    *,
    engine: str,
    executable: str,
    extra_env: dict,
    contract: dict,
    cwd_for,
) -> dict:
    """Run each declared secondary probe and attach its catalog.

    A definition can declare several runtime arms (e.g. a diffusion server) that
    share the executable but have their own argv, parser and "not available"
    marker. Each result keeps the legacy shape: same entry keys PLUS
    ``runtime``, collected under ``runtime_profiles``.
    """
    probes = contract.get("runtime_probes") or {}
    if not probes:
        return entry
    profiles: dict = {}
    for name, probe in probes.items():
        parser_kind = str(probe.get("parser") or "")
        parser = DEFINITION_HELP_PARSERS.get(parser_kind)
        base = {"runtime": name}
        if parser is None:
            profiles[name] = {
                **_error_entry(
                    executable,
                    f"{engine} discovery parser {parser_kind!r} has no parse-only adapter",
                ),
                **base,
            }
            continue
        cwd = cwd_for(str(probe.get("cwd") or contract.get("cwd") or "bin_dir"))
        text, run_err = _run_help_argv(
            [executable, *[str(item) for item in (probe.get("argv_prefix") or ())]],
            cwd=cwd if os.path.isdir(cwd) else None,
            extra_env=extra_env,
            scan_engine=engine,
        )
        marker = str(probe.get("unavailable_marker") or "")
        if marker and marker in text:
            profiles[name] = {**_error_entry(executable, marker), **base}
            continue
        if not text.strip():
            profiles[name] = {
                **_error_entry(executable, run_err or "empty help output"),
                **base,
            }
            continue
        try:
            sections = parser(text, engine)
        except Exception as exc:  # noqa: BLE001 — one arm must not erase the rest
            logger.exception("%s %s probe parse failed", engine, name)
            profiles[name] = {**_error_entry(executable, f"parse error: {exc}"), **base}
            continue
        profiles[name] = {
            "binary_path": executable,
            "scanned_at": iso_now(),
            "scan_error": None,
            "sections": sections,
            **base,
        }
        _scan_after_parse(text, sections, parser=f"definition:{parser_kind}")
    entry["runtime_profiles"] = profiles
    return entry


def scan_engine_version(store: Any, engine: str, version_row: dict) -> dict:
    """Parse --help and write catalog for this version row. Returns entry dict."""
    ver = version_row.get("version")
    owned = False
    session = get_param_scan_session()
    if session is None or session._finished:
        session = start_param_scan(engine, version=str(ver) if ver else None)
        owned = True
    try:
        if not ver:
            entry = _error_entry("", "version row missing version id")
            session.log_catalog(entry)
            if owned:
                session.finish_from_entry(entry)
            return entry

        session.set_stage("resolve", 10, f"Resolving {engine} {ver}")
        stored = {}
        if callable(getattr(store, "get_engine_versions", None)):
            stored = resolve_version_row(store, engine, str(ver)) or {}
        if stored:
            merged = dict(stored)
            merged.update(
                {key: value for key, value in version_row.items() if value not in (None, "")}
            )
            version_row = merged
        from backend.engines.registry import get_engine_spec
        from backend.proxy.profile_launch import profile_scan_contract

        spec = get_engine_spec(engine)
        contract = profile_scan_contract(engine)
        adapter_mode = contract is not None and str(contract.get("mode") or "probes") == "adapter"
        if spec is not None and contract is not None and not adapter_mode:
            entry = scan_definition_engine_version(engine, version_row)
        else:
            scanner = SCANNER_KIND_DISPATCH.get(spec.scanner_kind if spec else "")
            if scanner is None:
                entry = _error_entry("", f"unknown engine {engine}")
            else:
                entry = scanner(store, engine, version_row, session, str(ver))

        try:
            session.log_catalog(entry)
        except Exception:
            logger.debug("param scan catalog log failed", exc_info=True)
        try:
            session.set_stage("catalog", 90, "Writing parameter catalog")
            upsert_version_entry(store, engine, str(ver), entry)
            _clear_llama_flags_cache()
            # Engine install/scan is the discovery point for media model
            # support: invalidate cached Search recipes and refresh task-model
            # records against the newly scanned manifest/capabilities.
            try:
                from backend.media.model_catalog import invalidate_media_model_catalog_cache
                from backend.media.task_models import refresh_task_generation_models

                invalidate_media_model_catalog_cache()
                refresh_task_generation_models(engine)
            except Exception:  # noqa: BLE001 - media discovery must not fail a scan
                logger.debug("Media catalog refresh after scan failed", exc_info=True)
        except Exception as e:
            logger.error("Failed to write param catalog: %s", e)
            try:
                session.log(f"catalog_write_error: {e}")
            except Exception:
                pass
        if owned:
            session.finish_from_entry(entry)
        return entry
    except Exception as exc:
        if owned:
            session.fail(str(exc))
        raise
    finally:
        if owned:
            session.detach()


def resolve_version_row(store: Any, engine: str, version: Optional[str]) -> Optional[dict]:
    """Pick version dict from engines.yaml."""
    versions = store.get_engine_versions(engine)
    if version:
        for v in versions:
            if v.get("version") == version:
                return v
        return None
    active = store.get_active_engine_version(engine)
    return active
