"""Declaration-driven readiness probes and CLI parameter scans for media jobs.

Before a preset is offered or a job is admitted, Studio verifies the installed
binary: each ``readiness.probes`` declaration (for example ``--version`` and
``doctor --json`` with an ABI expectation), then ``<kind> --help`` for every
declared kind. Flags the manifest promises to emit must be advertised by that
help. All probes use argv arrays and run off the event loop; failures disable
the surface with a concrete reason instead of failing mid-job.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from backend.concurrency import run_blocking
from backend.logging_config import get_logger
from backend.media.command import missing_advertised_flags
from backend.media.manifest import (
    JobManifestRegistry,
    MediaEngineManifest,
    PresetSelection,
)

logger = get_logger(__name__)

PROBE_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class CommandOutput:
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def combined(self) -> str:
        return "\n".join(part for part in (self.stdout, self.stderr) if part)


CommandRunner = Callable[..., CommandOutput]


def default_command_runner(
    argv: Sequence[str], *, timeout_s: float, env: Optional[Mapping[str, str]] = None
) -> CommandOutput:
    """Run one probe without a shell and capture bounded text."""
    try:
        completed = subprocess.run(
            [str(item) for item in argv],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=dict(env) if env is not None else None,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except FileNotFoundError as exc:
        return CommandOutput(127, "", f"binary not found: {exc}")
    except subprocess.TimeoutExpired:
        return CommandOutput(124, "", f"timed out after {timeout_s:g}s")
    except OSError as exc:
        return CommandOutput(126, "", f"could not run {argv[0] if argv else 'command'}: {exc}")
    return CommandOutput(completed.returncode, completed.stdout or "", completed.stderr or "")


@dataclass
class CapabilityReport:
    engine_id: str
    engine_label: str
    ready: bool
    probed_at: str
    checks: list[dict[str, str]]
    binary_path: str = ""
    error: Optional[str] = None
    # Internal only: scanned sections per kind for the safe command builder.
    scans: dict[str, dict[str, Any]] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "engine_label": self.engine_label,
            "ready": self.ready,
            "probed_at": self.probed_at,
            "checks": [dict(item) for item in self.checks],
            "binary_path": self.binary_path,
            "error": self.error,
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _check(check_id: str, label: str, ok: bool, detail: str) -> dict[str, str]:
    return {
        "id": check_id,
        "label": label,
        "status": "ok" if ok else "failed",
        "detail": detail[:2000],
    }


def _parse_json_document(text: str) -> Optional[dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return None
    candidates = [raw]
    start, end = raw.find("{"), raw.rfind("}")
    if start >= 0 and end > start:
        candidates.append(raw[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _lookup_path(document: Any, dotted: str) -> tuple[bool, Any]:
    current = document
    for part in str(dotted).split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return False, None
    return True, current


def _probe_environment(
    engine: MediaEngineManifest, active: Mapping[str, Any], executable: str
) -> dict[str, str]:
    """Compose a probe environment from the definition's default profile."""
    env = dict(os.environ)
    definition = engine.definition
    env_spec: Mapping[str, Any] = {}
    kind = ""
    if definition is not None:
        try:
            profile = definition.profile("")
            env_spec = profile.get("env") or {}
            executable_spec = profile.get("executable") or {}
            kind = str(executable_spec.get("kind") or "")
        except Exception:  # noqa: BLE001 - a manifest-only definition is still probeable
            env_spec = {}
    try:
        from backend.engines.caches import resolve_profile_caches

        for name, value in resolve_profile_caches(env_spec, active).items():
            env.setdefault(name, str(value))
    except Exception:  # noqa: BLE001 - caches are an optimization, not a requirement
        logger.debug("Could not resolve engine caches for media capability probe", exc_info=True)
    defaults = env_spec.get("defaults") or {}
    for name, value in dict(defaults).items():
        env.setdefault(str(name), str(value))
    cuda_spec = env_spec.get("cuda")
    if cuda_spec:
        try:
            from backend.cuda_installer import get_cuda_installer

            cuda_version = str(active.get("cuda_version") or "")
            if not cuda_version and isinstance(cuda_spec, str):
                cuda_version = cuda_spec
            cuda_env = get_cuda_installer().get_cuda_env(cuda_version or None)
            for name, value in cuda_env.items():
                if name in {"PATH", "LD_LIBRARY_PATH"}:
                    current = env.get(name, "")
                    env[name] = str(value) + (os.pathsep + current if current else "")
                else:
                    env.setdefault(str(name), str(value))
        except Exception:  # noqa: BLE001 - bundle-runtime executables do not need a toolkit
            logger.debug("Could not compose CUDA env for media probe", exc_info=True)
    bin_dir = os.path.dirname(executable)
    if bin_dir and (
        kind in {"venv_console_script", "venv_python"} or env_spec.get("prepend_bin_to_path")
    ):
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    # One-shot jobs run on the devices declared by their selected GPU profile.
    # Probe with the same visibility contract (the union of declared devices) so
    # doctor reports on the GPUs the jobs can actually use, not unrelated cards.
    devices: list[str] = []
    for profile in engine.gpu_profiles.values():
        if not isinstance(profile, Mapping):
            continue
        for device in profile.get("devices") or ():
            token = str(device)
            if token not in devices:
                devices.append(token)
    if devices:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    return env


def _resolve_executable(engine: MediaEngineManifest, active: Mapping[str, Any]) -> str:
    from backend.proxy.profile_launch import profile_variant_executable

    executable_spec = engine.executable
    if not executable_spec:
        raise ValueError("one_shot_jobs.executable is not declared")
    return profile_variant_executable(executable_spec, engine.engine_id, active)


class CapabilityProbe:
    """Caches per-engine capability reports and runs synchronous probes off-loop."""

    def __init__(
        self,
        manifests: JobManifestRegistry,
        *,
        command_runner: Optional[CommandRunner] = None,
        active_row_getter: Optional[Callable[[str], Mapping[str, Any]]] = None,
    ) -> None:
        self.manifests = manifests
        self._runner = command_runner or default_command_runner
        self._active_row_getter = active_row_getter
        self._cache: dict[str, CapabilityReport] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._probe_locks: dict[str, asyncio.Lock] = {}

    def _active_row(self, engine_id: str) -> Mapping[str, Any]:
        if self._active_row_getter is not None:
            return dict(self._active_row_getter(engine_id) or {})
        from backend.data_store import get_store

        return dict(get_store().get_active_engine_version(engine_id) or {})

    def cached(self, engine_id: str) -> Optional[CapabilityReport]:
        return self._cache.get(engine_id)

    def invalidate(self, engine_id: Optional[str] = None) -> None:
        if engine_id:
            self._cache.pop(engine_id, None)
        else:
            self._cache.clear()

    async def get(self, engine_id: str, *, force: bool = False) -> CapabilityReport:
        engine = self.manifests.engine(engine_id)
        if engine is None:
            raise KeyError(engine_id)
        if not force and engine_id in self._cache:
            return self._cache[engine_id]
        lock = self._locks.setdefault(engine_id, asyncio.Lock())
        async with lock:
            if not force and engine_id in self._cache:
                return self._cache[engine_id]
            report = await self._probe(engine)
            self._cache[engine_id] = report
            return report

    async def get_all(self, *, force: bool = False) -> list[CapabilityReport]:
        if not self.manifests.engines:
            return []
        return list(
            await asyncio.gather(
                *(self.get(engine.engine_id, force=force) for engine in self.manifests.engines)
            )
        )

    async def _probe(self, engine: MediaEngineManifest) -> CapabilityReport:
        started = _utc_now()
        try:
            active = await run_blocking(self._active_row, engine.engine_id)
        except Exception as exc:  # noqa: BLE001 - a store error disables the surface truthfully
            return CapabilityReport(
                engine_id=engine.engine_id,
                engine_label=engine.engine_label,
                ready=False,
                probed_at=started,
                checks=[
                    _check(
                        "active_install",
                        "Installed engine",
                        False,
                        f"Could not read the active engine install: {exc}",
                    )
                ],
                error=f"Could not read the active engine install: {exc}",
            )
        if not active:
            detail = f"{engine.engine_label} has no active installed version"
            return CapabilityReport(
                engine_id=engine.engine_id,
                engine_label=engine.engine_label,
                ready=False,
                probed_at=started,
                checks=[_check("active_install", "Installed engine", False, detail)],
                error=detail,
            )
        try:
            executable = await run_blocking(_resolve_executable, engine, active)
        except Exception as exc:  # noqa: BLE001
            detail = f"{engine.engine_label} executable is unavailable: {exc}"
            return CapabilityReport(
                engine_id=engine.engine_id,
                engine_label=engine.engine_label,
                ready=False,
                probed_at=started,
                checks=[_check("binary", "Engine binary", False, detail)],
                error=detail,
            )
        env = await run_blocking(_probe_environment, engine, active, executable)
        checks: list[dict[str, str]] = []
        scans: dict[str, dict[str, Any]] = {}

        for probe in engine.readiness.get("probes") or ():
            if not isinstance(probe, Mapping):
                continue
            probe_id = str(probe.get("id") or "probe")
            label = str(probe.get("label") or probe_id.replace("_", " ").title())
            argv = [executable, *[str(item) for item in probe.get("argv") or ()]]
            timeout = float(
                probe.get("timeout_s") or engine.readiness.get("timeout_s") or PROBE_TIMEOUT_SECONDS
            )
            try:
                output = await run_blocking(self._runner, argv, timeout_s=timeout, env=env)
            except Exception as exc:  # noqa: BLE001
                output = CommandOutput(125, "", f"probe raised {type(exc).__name__}: {exc}")
            ok = output.returncode == 0
            detail = f"exit {output.returncode}"
            if ok and probe.get("expect_regex"):
                try:
                    pattern = re.compile(str(probe["expect_regex"]))
                except re.error as exc:
                    pattern = None
                    detail = f"invalid expect_regex: {exc}"
                if pattern is not None:
                    if pattern.search(output.combined):
                        detail = "matched " + str(probe["expect_regex"])
                    else:
                        ok = False
                        detail = f"output did not match {probe['expect_regex']!r}"
            if ok and probe.get("json_expect"):
                document = _parse_json_document(output.stdout)
                if document is None:
                    ok = False
                    detail = "probe did not return a JSON object"
                else:
                    failures = []
                    for dotted, expected in dict(probe["json_expect"]).items():
                        found, actual = _lookup_path(document, dotted)
                        accepted = expected if isinstance(expected, (list, tuple)) else [expected]
                        if not found or actual not in accepted:
                            failures.append(f"{dotted}={actual!r} (expected {expected!r})")
                    if failures:
                        ok = False
                        detail = "; ".join(failures)
                    else:
                        detail = "JSON expectations matched"
            if not ok and not detail:
                detail = (output.combined or "probe failed")[-1000:]
            checks.append(_check(probe_id, label, ok, detail))

        for kind_id in engine.kind_ids():
            kind = engine.kind(kind_id)
            scan = kind.get("scan") if isinstance(kind.get("scan"), Mapping) else {}
            scan_argv = [str(item) for item in scan.get("argv") or ()]
            label = f"{str(kind.get('label') or kind_id)} CLI scan"
            check_id = f"help:{kind_id}"
            if not scan_argv:
                checks.append(_check(check_id, label, False, "no scan.argv declared"))
                continue
            argv = [executable, *scan_argv]
            timeout = float(engine.readiness.get("timeout_s") or PROBE_TIMEOUT_SECONDS)
            try:
                output = await run_blocking(self._runner, argv, timeout_s=timeout, env=env)
            except Exception as exc:  # noqa: BLE001
                output = CommandOutput(125, "", f"scan raised {type(exc).__name__}: {exc}")
            if output.returncode != 0:
                checks.append(
                    _check(
                        check_id,
                        label,
                        False,
                        f"exit {output.returncode}: {(output.combined or 'help failed')[-1000:]}",
                    )
                )
                continue
            try:
                from backend.engines.scan.clap_help import parse_clap_help_to_sections

                sections = parse_clap_help_to_sections(output.combined, engine.engine_id)
            except Exception as exc:  # noqa: BLE001
                checks.append(_check(check_id, label, False, f"could not parse help: {exc}"))
                continue
            missing: list[str] = []
            for selection in self.manifests.all_presets():
                if selection.kind_id != kind_id or selection.engine.engine_id != engine.engine_id:
                    continue
                for profile_id in selection.allowed_gpu_profiles:
                    try:
                        profile = engine.gpu_profile(profile_id)
                    except Exception:  # noqa: BLE001 - validation should prevent this
                        continue
                    for flag in missing_advertised_flags(selection, profile, sections):
                        if flag not in missing:
                            missing.append(flag)
            if missing:
                checks.append(
                    _check(
                        check_id,
                        label,
                        False,
                        "installed CLI does not advertise manifest flags: " + ", ".join(missing),
                    )
                )
            else:
                checks.append(
                    _check(
                        check_id,
                        label,
                        True,
                        f"parsed {len(sections)} section(s); all declared flags advertised",
                    )
                )
                scans[kind_id] = {
                    "sections": sections,
                    "argv": scan_argv,
                }

        # If no readiness probes were declared, still account for the binary and
        # help scans; the kind checks above are the evidence.
        if not checks:
            checks.append(_check("binary", "Engine binary", True, executable))
        ready = bool(checks) and all(item["status"] == "ok" for item in checks)
        error = next((item["detail"] for item in checks if item["status"] != "ok"), None)
        return CapabilityReport(
            engine_id=engine.engine_id,
            engine_label=engine.engine_label,
            ready=ready,
            probed_at=_utc_now(),
            checks=checks,
            binary_path=executable,
            error=error,
            scans=scans,
        )


def scan_sections_for(report: CapabilityReport, kind_id: str) -> list[dict[str, Any]]:
    entry = report.scans.get(kind_id) or {}
    sections = entry.get("sections")
    return list(sections) if isinstance(sections, list) else []


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def uptime_since(started: float) -> float:
    return max(0.0, time.monotonic() - started)


__all__ = [
    "CapabilityProbe",
    "CapabilityReport",
    "CommandOutput",
    "CommandRunner",
    "default_command_runner",
    "scan_sections_for",
]
