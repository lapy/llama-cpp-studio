"""Manifest-driven parsing of one-shot job output into structured progress.

The task profile owns the log grammar
(``one_shot_jobs.kinds.<kind>.progress.rules``, supplied by the media model
catalog); this module only applies regular expressions and maps named groups
onto the shared progress fields. Raw logs always remain available, so a shifted
upstream format degrades to text-only feedback rather than breaking the job.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

_STEP_FIELDS = ("step", "total_steps")


@dataclass(frozen=True)
class ProgressRule:
    """One compiled output-line matcher."""

    stage: str
    regex: re.Pattern[str]
    message: Optional[str] = None

    @classmethod
    def compile(cls, raw: Mapping[str, Any]) -> "ProgressRule":
        stage = str(raw.get("stage") or "").strip()
        pattern = raw.get("regex")
        if not stage or not isinstance(pattern, str) or not pattern:
            raise ValueError("progress rule requires stage and regex")
        return cls(stage=stage, regex=re.compile(pattern), message=raw.get("message"))


class ProgressParser:
    """Line matcher for one media kind, preserving elapsed time and step state."""

    def __init__(
        self,
        rules: Iterable[Mapping[str, Any]] = (),
        *,
        stage_order: Iterable[str] = (),
    ) -> None:
        self.rules = tuple(ProgressRule.compile(rule) for rule in rules)
        declared = [str(stage) for stage in stage_order if str(stage)]
        self._stage_rank = {stage: index for index, stage in enumerate(declared)}

    def __bool__(self) -> bool:
        return bool(self.rules)

    def parse(
        self,
        line: str,
        *,
        previous: Optional[Mapping[str, Any]] = None,
        elapsed_s: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Return an updated progress document when ``line`` matches a rule.

        ``None`` means the line did not advance a declared stage. Step fields
        carry forward across lines in the same stage so a later "denoising"
        line without numbers does not erase a step count already reported.
        """
        text = str(line or "").rstrip("\r\n")
        if not text.strip():
            return None
        matches: list[tuple[int, int, ProgressRule, re.Match[str]]] = []
        for index, rule in enumerate(self.rules):
            match = rule.regex.search(text)
            if match is None:
                continue
            rank = self._stage_rank.get(rule.stage, len(self._stage_rank) + index)
            matches.append((rank, index, rule, match))
        if not matches:
            return None
        # A final structured JSON line can contain timings for every phase at
        # once. Advance to the highest declared stage matched on that line
        # instead of stopping at the first (typically "loading") match.
        _rank, _index, rule, match = max(matches, key=lambda item: (item[0], item[1]))
        groups = match.groupdict()
        progress = dict(previous or {})
        same_stage = str(progress.get("stage") or "") == rule.stage
        progress["stage"] = rule.stage
        for field in _STEP_FIELDS:
            parsed = _positive_int(groups.get(field))
            if parsed is not None:
                progress[field] = parsed
            elif not same_stage or field not in progress:
                progress[field] = None
        if rule.message:
            progress["message"] = rule.message
        elif groups.get("message"):
            progress["message"] = str(groups["message"]).strip()[:500]
        elif not same_stage or "message" not in progress:
            progress["message"] = None
        progress["elapsed_s"] = round(
            max(0.0, float(elapsed_s if elapsed_s is not None else 0.0)), 3
        )
        progress["updated_at"] = float(now if now is not None else time.time())
        return progress


def _positive_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def initial_progress(stage: str = "queued") -> dict[str, Any]:
    """The empty progress shape every persisted job starts with."""
    return {
        "stage": stage,
        "step": None,
        "total_steps": None,
        "elapsed_s": 0.0,
        "message": None,
    }


def progress_for_stage(
    stage: str,
    previous: Optional[Mapping[str, Any]] = None,
    *,
    elapsed_s: Optional[float] = None,
    message: Optional[str] = None,
) -> dict[str, Any]:
    """Transition to a runner-owned lifecycle stage without inventing steps."""
    current = dict(previous or {})
    current["stage"] = stage
    current.setdefault("step", None)
    current.setdefault("total_steps", None)
    current["elapsed_s"] = round(max(0.0, float(elapsed_s or 0.0)), 3)
    if message is not None:
        current["message"] = message
    return current
