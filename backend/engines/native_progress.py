"""Progress stage bands and Rust compile tracking for native build commands."""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

from backend.build_progress import BuildProgressTracker, _exp_approach, _is_rust_compile_line

NATIVE_STAGE_WINDOWS: Dict[str, Tuple[int, int]] = {
    "native_cmake_build": (28, 48),
    "native_rust_build": (48, 90),
    "native_install_artifact": (90, 94),
}

NATIVE_STAGE_MESSAGES = {
    "native_cmake_build": "Building native CMake targets",
    "native_rust_build": "Compiling Rust library",
    "native_install_artifact": "Installing native library",
}


def native_stage_window(stage: str) -> Optional[Tuple[int, int]]:
    return NATIVE_STAGE_WINDOWS.get(str(stage or ""))


def native_stage_message(stage: str) -> str:
    return NATIVE_STAGE_MESSAGES.get(str(stage or ""), "")


def is_rust_progress_stage(stage: str) -> bool:
    return str(stage or "") == "native_rust_build"


class RustBuildProgressTracker:
    """Extend compiler-counter tracking with Cargo's ``Compiling`` lines and idle creep."""

    def __init__(self, tracker: BuildProgressTracker, *, rust_progress: bool) -> None:
        self.tracker = tracker
        self.rust_progress = bool(rust_progress)
        self._rust_lines = 0
        self._rust_started: Optional[float] = time.monotonic() if self.rust_progress else None

    @property
    def progress(self) -> int:
        return self.tracker.progress

    def apply_line(self, line: str) -> Optional[Tuple[int, str]]:
        step = self.tracker.apply_line(line)
        if step is not None or not self.rust_progress or not _is_rust_compile_line(line):
            return step
        self._rust_lines += 1
        high = max(self.tracker.floor, self.tracker.ceil - 1)
        if high > self.tracker.floor:
            mapped = self.tracker.floor + (high - self.tracker.floor) * _exp_approach(
                self._rust_lines, 400.0
            )
            self.tracker.progress = max(self.tracker.progress, min(high, int(mapped)))
        return self.tracker.progress, "Compiling Rust"

    def advance_idle(self) -> Optional[Tuple[int, str]]:
        """Advance a quiet Rust compile toward, but never onto, its ceiling."""
        if not self.rust_progress or self._rust_started is None:
            return None
        high = max(self.tracker.floor, self.tracker.ceil - 1)
        if high <= self.tracker.progress:
            return None
        mapped = self.tracker.floor + (high - self.tracker.floor) * _exp_approach(
            time.monotonic() - self._rust_started, 420.0
        )
        if mapped <= self.tracker.progress:
            return None
        self.tracker.progress = min(high, int(mapped))
        return self.tracker.progress, "Compiling Rust"

    def complete(self) -> int:
        return self.tracker.complete()
