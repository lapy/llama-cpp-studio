"""Persistent quota reservations and bounded, metadata-only request telemetry.

All SQLite work is invoked off the ASGI event loop. Reservations are committed
before dispatch; unfinished reservations survive crashes as conservative charges.
UTC calendar budgets and rolling minute limits include outstanding reservations.
"""

from __future__ import annotations

import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

POLICY_LIMITS = (
    "input_tokens_per_minute",
    "output_tokens_per_minute",
    "daily_token_budget",
    "monthly_token_budget",
    "max_output_tokens",
    "max_concurrent_requests",
)
# Periodic callers flush new history every second. Running index-backed
# retention sweeps at that cadence when nothing changed only burns CPU, so an
# idle database is swept at most once per minute. A flush carrying new history
# still enforces both retention bounds immediately.
HISTORY_MAINTENANCE_INTERVAL_SECONDS = 60.0
MAX_CACHED_KEY_LEDGERS = 4096


class AdmissionError(Exception):
    def __init__(
        self, message: str, code: str = "quota_exceeded", status: int = 429, retry_after: int = 60
    ):
        super().__init__(message)
        self.code, self.status, self.retry_after = code, status, retry_after


def validate_policy(body: dict) -> dict:
    result = {}
    for name in (*POLICY_LIMITS, "rate_limit_per_minute"):
        value = body.get(name)
        if value is None or value == "":
            result[name] = None
        elif isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10**12:
            raise ValueError(f"{name} must be a positive integer or null")
        else:
            result[name] = value
    mode = body.get("token_accounting", "auto")
    if mode not in ("auto", "exact"):
        raise ValueError("token_accounting must be auto or exact")
    result["token_accounting"] = mode
    return result


def periods(now: float) -> tuple[float, float, float, float]:
    stamp = datetime.fromtimestamp(now, timezone.utc)
    day = stamp.replace(hour=0, minute=0, second=0, microsecond=0)
    month = day.replace(day=1)
    next_month = month.replace(
        year=month.year + (month.month == 12), month=1 if month.month == 12 else month.month + 1
    )
    return day.timestamp(), month.timestamp(), day.timestamp() + 86400, next_month.timestamp()


def process_stamp(pid: int) -> str | None:
    try:
        # Linux process birth time distinguishes reused PIDs after a restart.
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        try:
            os.kill(pid, 0)
            return "alive"
        except OSError:
            return None


class Accounting:
    def __init__(self, path: str):
        self.path = path
        self._owner = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._db_lock = threading.RLock()
        self._db_depth = 0
        self._admission_cache = None
        self._admission_now = None
        self._db_revision = 0
        self._summary_cache = None
        self._ledger_cache = {}
        self._ledger_epoch = None
        self._last_maintenance = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-accounting")
        self._batchers: dict = {}
        self.live: dict[str, dict] = {}
        self._pending: list[dict] = []
        self._settlements: list[tuple] = []
        self.dropped_history = 0
        self._stats_since = time.time()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=FULL")
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS reservations (
                    id TEXT PRIMARY KEY, key_id TEXT NOT NULL, started REAL NOT NULL,
                    input INTEGER NOT NULL, output INTEGER NOT NULL, active INTEGER NOT NULL,
                    known INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS reservation_key_time ON reservations(key_id, started);
                CREATE INDEX IF NOT EXISTS reservation_active ON reservations(key_id, active);
                CREATE INDEX IF NOT EXISTS reservation_estimated ON reservations(key_id, known, active, started);
                CREATE TABLE IF NOT EXISTS usage_totals (
                    key_id TEXT, period TEXT, started REAL, input INTEGER, output INTEGER,
                    PRIMARY KEY(key_id, period, started)
                );
                CREATE TABLE IF NOT EXISTS requests (
                    id TEXT PRIMARY KEY, started REAL NOT NULL, key_id TEXT, model TEXT,
                    state TEXT, status INTEGER, payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS request_time ON requests(started DESC);
                CREATE TABLE IF NOT EXISTS owners(id TEXT PRIMARY KEY, pid INTEGER, stamp TEXT);
                CREATE TABLE IF NOT EXISTS metadata(name TEXT PRIMARY KEY, value REAL);
                CREATE TABLE IF NOT EXISTS key_activity(id TEXT PRIMARY KEY, last_used REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS settlements(
                    request_id TEXT NOT NULL, field TEXT NOT NULL, value INTEGER NOT NULL,
                    settled_at REAL NOT NULL, PRIMARY KEY(request_id, field)
                );
                CREATE INDEX IF NOT EXISTS settlement_time ON settlements(settled_at);
                CREATE INDEX IF NOT EXISTS reservation_started ON reservations(started);
                CREATE INDEX IF NOT EXISTS usage_total_started ON usage_totals(started);
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(reservations)")}
            for name, definition in (
                ("owner", "TEXT"),
                ("input_known", "INTEGER NOT NULL DEFAULT 0"),
                ("output_known", "INTEGER NOT NULL DEFAULT 0"),
                ("input_confirmed", "INTEGER"),
                ("output_confirmed", "INTEGER"),
                ("settlement_seq", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if name not in columns:
                    db.execute(f"ALTER TABLE reservations ADD COLUMN {name} {definition}")
            if "input_known" not in columns:
                # A legacy row marked known carried both authoritative counts;
                # an unknown inactive row is a retained conservative charge.
                db.execute(
                    "UPDATE reservations SET input_known=known,output_known=known,"
                    "input_confirmed=CASE WHEN known=1 THEN input END,"
                    "output_confirmed=CASE WHEN known=1 THEN output END"
                )
            if not db.execute("SELECT 1 FROM metadata WHERE name='totals_migrated'").fetchone():
                for name, modifier in (("day", "start of day"), ("month", "start of month")):
                    db.execute(
                        """INSERT OR IGNORE INTO usage_totals
                        SELECT key_id, ?, CAST(strftime('%s',started,'unixepoch',?) AS REAL),sum(input),sum(output)
                        FROM reservations GROUP BY key_id,strftime('%s',started,'unixepoch',?)""",
                        (name, modifier, modifier),
                    )
                db.execute("INSERT INTO metadata VALUES('totals_migrated',1)")
            stale = [
                row[0]
                for row in db.execute("SELECT id,pid,stamp FROM owners")
                if process_stamp(row[1]) != row[2]
            ]
            for owner in [*stale, None]:
                rows = db.execute(
                    "SELECT id,key_id,started,input,output FROM reservations WHERE active=1 AND owner IS ?",
                    (owner,),
                ).fetchall()
                for request_id, key_id, started, input_tokens, output_tokens in rows:
                    trace = {
                        "id": request_id,
                        "key_id": key_id,
                        "started_at": started,
                        "completed_at": time.time(),
                        "state": "cancelled",
                        "status": 499,
                        "error": "proxy_process_interrupted",
                        "usage_source": "reservation",
                        "usage_status": "partial",
                        "observation_reasons": ["proxy_process_interrupted"],
                        "input_tokens": None,
                        "output_tokens": None,
                        "input_tokens_total": None,
                        "output_tokens_total": None,
                        "input_reserved": input_tokens,
                        "output_reserved": output_tokens,
                        "input_tokens_reserved": input_tokens,
                        "output_tokens_reserved": output_tokens,
                    }
                    db.execute(
                        "INSERT OR IGNORE INTO requests VALUES(?,?,?,?,?,?,?)",
                        (
                            request_id,
                            started,
                            key_id,
                            None,
                            "cancelled",
                            499,
                            json.dumps(trace, ensure_ascii=False),
                        ),
                    )
                db.execute("UPDATE reservations SET active=0 WHERE owner IS ?", (owner,))
                db.execute("DELETE FROM owners WHERE id IS ?", (owner,))
            db.execute(
                "INSERT INTO owners VALUES(?,?,?)",
                (self._owner, os.getpid(), process_stamp(os.getpid())),
            )
            db.execute(
                "INSERT OR IGNORE INTO metadata VALUES('stats_since',?)", (self._stats_since,)
            )
            self._stats_since = db.execute(
                "SELECT value FROM metadata WHERE name='stats_since'"
            ).fetchone()[0]

    @contextmanager
    def _db(self):
        # Keep WAL open across transactions. Reopening the final connection
        # for every request forces repeated checkpoints and journal setup.
        # This lock is separate from live-state snapshots: disk sync never
        # blocks the event loop's begin/finish/update operations.
        with self._db_lock:
            outer = self._db_depth == 0
            self._db_depth += 1
            before = self._connection.total_changes if outer else 0
            try:
                yield self._connection
                if outer:
                    self._connection.commit()
                    if self._connection.total_changes != before:
                        # Cache identity for all derived reads. Another worker's
                        # commits are detected separately with PRAGMA data_version.
                        self._db_revision += 1
            except BaseException:
                if outer:
                    self._connection.rollback()
                raise
            finally:
                self._db_depth -= 1

    async def reserve_async(self, *args):
        return await self._submit("reserve", args)

    async def adjust_async(self, *args):
        return await self._submit("adjust", args)

    async def settle_async(self, *args):
        return await self._submit("settle", args)

    async def _submit(self, operation, args):
        loop = asyncio.get_running_loop()
        state = self._batchers.setdefault(loop, {"jobs": [], "task": None})
        future = loop.create_future()
        state["jobs"].append((operation, args, future))
        if state["task"] is None or state["task"].done():
            state["task"] = loop.create_task(self._drain_batch(state))
        return await asyncio.shield(future)

    async def _drain_batch(self, state):
        loop = asyncio.get_running_loop()
        while state["jobs"]:
            # Coalesce work already runnable on this event-loop turn. No fixed
            # delay on an otherwise idle proxy. One FULL-sync commit durably
            # admits the whole batch before any caller can forward upstream.
            await asyncio.sleep(0)
            jobs, state["jobs"] = state["jobs"][:128], state["jobs"][128:]
            try:
                results = await loop.run_in_executor(self._executor, self._transact, jobs)
            except Exception as exc:
                results = [exc] * len(jobs)
            for (_, _, future), result in zip(jobs, results, strict=True):
                if not future.done():
                    if isinstance(result, Exception):
                        future.set_exception(result)
                    else:
                        future.set_result(result)

    def _transact(self, jobs):
        results = []
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            # The write transaction excludes other workers. Reuse counters
            # across consecutive admissions for the same key, not across
            # transactions. Reconciliation invalidates this short-lived cache.
            self._admission_cache = {}
            self._admission_now = time.time()
            try:
                for operation, args, _ in jobs:
                    if operation != "reserve":
                        self._admission_cache.clear()
                    try:
                        results.append(getattr(self, operation)(*args))
                    except AdmissionError as exc:
                        results.append(exc)
            finally:
                self._admission_cache = None
                self._admission_now = None
        return results

    def begin(self, trace: dict):
        with self._lock:
            self.live[trace["id"]] = trace

    def finish(self, trace: dict):
        with self._lock:
            self.live.pop(trace["id"], None)
            self._pending.append(dict(trace))
            if len(self._pending) > 1000:
                del self._pending[0]
                self.dropped_history += 1

    def defer_settlement(self, *settlement):
        with self._lock:
            self._settlements.append(settlement)

    def flush(self, retention_days: int = 7, max_rows: int = 100000):
        with self._lock:
            settlements, self._settlements = self._settlements, []
        try:
            for settlement in settlements:
                self.settle(*settlement)
        except Exception:
            with self._lock:
                self._settlements = settlements + self._settlements
            raise
        with self._lock:
            batch, self._pending = self._pending, []
        now = time.time()
        maintenance = (int(retention_days), int(max_rows))
        with self._db_lock:
            due = (
                self._last_maintenance is None
                or self._last_maintenance[0] != maintenance
                or now - self._last_maintenance[1] >= HISTORY_MAINTENANCE_INTERVAL_SECONDS
            )
            if not batch and not due:
                # No new history and no maintenance due: a timer tick, Prometheus
                # scrape, or open Proxy page must not open a write transaction
                # just to repeat the same retention DELETEs.
                return
            cleanup = bool(batch) or due
            try:
                with self._db() as db:
                    db.executemany(
                        "INSERT OR REPLACE INTO requests VALUES (?,?,?,?,?,?,?)",
                        [
                            (
                                r["id"],
                                r["started_at"],
                                r.get("key_id"),
                                r.get("model"),
                                r["state"],
                                r.get("status"),
                                json.dumps(r, ensure_ascii=False),
                            )
                            for r in batch
                        ],
                    )
                    if cleanup:
                        db.execute(
                            "DELETE FROM requests WHERE started < ?",
                            (now - retention_days * 86400,),
                        )
                        db.execute(
                            "DELETE FROM requests WHERE id IN (SELECT id FROM requests ORDER BY started DESC LIMIT -1 OFFSET ?)",
                            (max_rows,),
                        )
                        db.execute(
                            "DELETE FROM settlements WHERE settled_at < ?",
                            (now - retention_days * 86400,),
                        )
                    for row in batch:
                        if row.get("accounting_mode") == "batched_usage" and row.get("dispatched"):
                            known = (
                                row.get("input_tokens") is not None
                                and row.get("output_tokens") is not None
                            )
                            input_known = row.get("input_tokens") is not None
                            output_known = row.get("output_tokens") is not None
                            input_tokens = row.get("input_tokens") or 0
                            output_tokens = row.get("output_tokens") or 0
                            added = db.execute(
                                "INSERT OR IGNORE INTO reservations"
                                "(id,key_id,started,input,output,active,known,owner,"
                                "input_known,output_known,input_confirmed,output_confirmed)"
                                " VALUES(?,?,?,?,?,0,?,?,?,?,?,?)",
                                (
                                    row["id"],
                                    row["key_id"],
                                    row["started_at"],
                                    input_tokens,
                                    output_tokens,
                                    int(known),
                                    self._owner,
                                    int(input_known),
                                    int(output_known),
                                    input_tokens if input_known else None,
                                    output_tokens if output_known else None,
                                ),
                            )
                            if added.rowcount:
                                self._charge(
                                    db,
                                    row["key_id"],
                                    row["started_at"],
                                    input_tokens,
                                    output_tokens,
                                )
                                db.execute(
                                    "INSERT INTO key_activity VALUES(?,?) ON CONFLICT(id) DO UPDATE SET last_used=max(last_used,excluded.last_used)",
                                    (row["key_id"], row["started_at"]),
                                )
                    if cleanup:
                        # Budget history must outlive telemetry retention. Last month's
                        # reservations can be removed without affecting current windows.
                        _, month, _, _ = periods(now)
                        db.execute(
                            "DELETE FROM reservations WHERE started < ? AND active=0",
                            (month - 60,),
                        )
                        db.execute(
                            "DELETE FROM usage_totals WHERE started < ? AND NOT EXISTS (SELECT 1 FROM reservations WHERE active=1 AND reservations.key_id=usage_totals.key_id AND reservations.started < ?)",
                            (month, month),
                        )
                if cleanup:
                    self._last_maintenance = (maintenance, now)
            except Exception:
                with self._lock:
                    combined = batch + self._pending
                    self.dropped_history += max(0, len(combined) - 1000)
                    self._pending = combined[-1000:]
                raise

    def reserve(self, request_id: str, key: dict, input_tokens: int, output_tokens: int) -> dict:
        key_id = key["id"]
        with self._db() as db:
            if not db.in_transaction:
                db.execute("BEGIN IMMEDIATE")
            now = self._admission_now if self._admission_cache is not None else time.time()
            day, month, day_reset, month_reset = periods(now)
            counters = (
                self._admission_cache.get(key_id) if self._admission_cache is not None else None
            )
            if counters is None:
                minute = db.execute(
                    "SELECT coalesce(sum(started>?),0),coalesce(sum(input),0),coalesce(sum(output),0) FROM reservations WHERE key_id=? AND (started>? OR active=1)",
                    (now - 60, key_id, now - 60),
                ).fetchone()
                active = db.execute(
                    "SELECT count(*) FROM reservations WHERE key_id=? AND active=1", (key_id,)
                ).fetchone()[0]
                daily = self._total(db, key_id, "day", day)
                monthly = self._total(db, key_id, "month", month)
            else:
                minute, active, daily, monthly = counters
            checks = (
                ("rate_limit_per_minute", minute[0] + 1, 60),
                ("input_tokens_per_minute", minute[1] + input_tokens, 60),
                ("output_tokens_per_minute", minute[2] + output_tokens, 60),
                ("max_concurrent_requests", active + 1, 1),
                (
                    "daily_token_budget",
                    daily + input_tokens + output_tokens,
                    max(1, int(day_reset - now)),
                ),
                (
                    "monthly_token_budget",
                    monthly + input_tokens + output_tokens,
                    max(1, int(month_reset - now)),
                ),
            )
            for name, usage, retry in checks:
                if key.get(name) and usage > key[name]:
                    raise AdmissionError(f"Key limit reached: {name}", name, retry_after=retry)
            db.execute(
                "INSERT INTO reservations(id,key_id,started,input,output,active,owner) VALUES(?,?,?,?,?,1,?)",
                (request_id, key_id, now, input_tokens, output_tokens, self._owner),
            )
            self._charge(db, key_id, now, input_tokens, output_tokens)
            db.execute(
                "INSERT INTO key_activity VALUES(?,?) ON CONFLICT(id) DO UPDATE SET last_used=excluded.last_used",
                (key_id, now),
            )
            if self._admission_cache is not None:
                self._admission_cache[key_id] = (
                    (minute[0] + 1, minute[1] + input_tokens, minute[2] + output_tokens),
                    active + 1,
                    daily + input_tokens + output_tokens,
                    monthly + input_tokens + output_tokens,
                )
            return {
                "input_reserved": input_tokens,
                "output_reserved": output_tokens,
                "remaining_requests": max(0, key["rate_limit_per_minute"] - minute[0] - 1)
                if key.get("rate_limit_per_minute")
                else None,
                "remaining_daily_tokens": max(
                    0, key["daily_token_budget"] - daily - input_tokens - output_tokens
                )
                if key.get("daily_token_budget")
                else None,
                "remaining_monthly_tokens": max(
                    0, key["monthly_token_budget"] - monthly - input_tokens - output_tokens
                )
                if key.get("monthly_token_budget")
                else None,
            }

    @staticmethod
    def _total(db, key_id: str, period: str, started: float) -> int:
        row = db.execute(
            "SELECT input+output FROM usage_totals WHERE key_id=? AND period=? AND started=?",
            (key_id, period, started),
        ).fetchone()
        return row[0] if row else 0

    @staticmethod
    def _charge(db, key_id: str, started: float, input_tokens: int, output_tokens: int):
        day, month, _, _ = periods(started)
        for name, window in (("day", day), ("month", month)):
            db.execute(
                """INSERT INTO usage_totals VALUES(?,?,?,?,?)
                ON CONFLICT(key_id,period,started) DO UPDATE SET
                input=usage_totals.input+excluded.input,output=usage_totals.output+excluded.output""",
                (key_id, name, window, input_tokens, output_tokens),
            )

    def adjust(self, request_id: str, key: dict, input_tokens: int):
        """Replace a provisional prompt reservation atomically before dispatch."""
        with self._db() as db:
            if not db.in_transaction:
                db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT key_id,started,input,output,active FROM reservations WHERE id=?",
                (request_id,),
            ).fetchone()
            if row is None or not row[4] or row[0] != key["id"]:
                raise AdmissionError(
                    "Reservation is no longer active", "reservation_unavailable", 503
                )
            delta = input_tokens - row[2]
            day, month, day_reset, month_reset = periods(row[1])
            minute = db.execute(
                "SELECT coalesce(sum(input),0) FROM reservations WHERE key_id=? AND (started>? OR active=1)",
                (row[0], time.time() - 60),
            ).fetchone()[0]
            for name, usage, retry in (
                ("input_tokens_per_minute", minute + delta, 60),
                (
                    "daily_token_budget",
                    self._total(db, row[0], "day", day) + delta,
                    max(1, int(day_reset - time.time())),
                ),
                (
                    "monthly_token_budget",
                    self._total(db, row[0], "month", month) + delta,
                    max(1, int(month_reset - time.time())),
                ),
            ):
                if key.get(name) and usage > key[name]:
                    raise AdmissionError(f"Key limit reached: {name}", name, retry_after=retry)
            self._charge(db, row[0], row[1], delta, 0)
            db.execute("UPDATE reservations SET input=? WHERE id=?", (input_tokens, request_id))
            return {
                "input_reserved": input_tokens,
                "output_reserved": row[3],
                "remaining_daily_tokens": max(
                    0, key["daily_token_budget"] - self._total(db, row[0], "day", day)
                )
                if key.get("daily_token_budget")
                else None,
                "remaining_monthly_tokens": max(
                    0, key["monthly_token_budget"] - self._total(db, row[0], "month", month)
                )
                if key.get("monthly_token_budget")
                else None,
            }

    def settle(
        self, request_id: str, input_tokens: int | None, output_tokens: int | None, dispatched: bool
    ):
        """Reconcile confirmed usage per field, retaining unknown allowances.

        The first authoritative value for a field wins. Later retries with the
        same or a conflicting value cannot replace a newer settlement; a field
        that was still unknown can be upgraded by a deferred retry. A request
        that never dispatched releases both fields.
        """
        with self._db() as db:
            if not db.in_transaction:
                db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT key_id,started,input,output,input_known,output_known,active "
                "FROM reservations WHERE id=?",
                (request_id,),
            ).fetchone()
            if row is None:
                return
            key_id, started, current_input, current_output, input_known, output_known, active = row
            if not dispatched:
                self._charge(db, key_id, started, -current_input, -current_output)
                db.execute(
                    "UPDATE reservations SET input=0,output=0,active=0,known=1,"
                    "input_known=1,output_known=1,input_confirmed=0,output_confirmed=0,"
                    "settlement_seq=settlement_seq+1 WHERE id=?",
                    (request_id,),
                )
                return
            fields = (
                ("input", input_tokens, current_input, bool(input_known)),
                ("output", output_tokens, current_output, bool(output_known)),
            )
            for field, value, current, known in fields:
                if value is None or known:
                    continue
                if value < 0:
                    continue
                inserted = db.execute(
                    "INSERT OR IGNORE INTO settlements VALUES(?,?,?,?)",
                    (request_id, field, value, time.time()),
                )
                if not inserted.rowcount:
                    # A newer authoritative settlement already exists.
                    continue
                self._charge(
                    db,
                    key_id,
                    started,
                    value - current if field == "input" else 0,
                    value - current if field == "output" else 0,
                )
                db.execute(
                    f"UPDATE reservations SET {field}=?,{field}_known=1,"
                    f"{field}_confirmed=?,settlement_seq=settlement_seq+1 WHERE id=?",
                    (value, value, request_id),
                )
            db.execute(
                "UPDATE reservations SET active=0,known=CASE WHEN input_known=1 AND "
                "output_known=1 THEN 1 ELSE known END,settlement_seq=settlement_seq+1 "
                "WHERE id=?",
                (request_id,),
            )

    def key_usage(self, key: dict) -> dict:
        now = time.time()
        day, month, day_reset, month_reset = periods(now)
        minute = now - 60
        ledger_key = (key["id"], day, month)
        with self._db() as db:
            epoch = (self._db_revision, db.execute("PRAGMA data_version").fetchone()[0])
            if epoch != self._ledger_epoch:
                self._ledger_cache.clear()
                self._ledger_epoch = epoch
            cached = self._ledger_cache.get(ledger_key)
            # Rolling windows decay with wall time, so they stay live. Daily and
            # monthly ledger components only change with the database epoch.
            rolling = db.execute(
                "SELECT count(*),coalesce(sum(input),0),coalesce(sum(output),0),"
                "coalesce(sum(active),0) FROM reservations "
                "WHERE key_id=? AND started>?",
                (key["id"], minute),
            ).fetchone()
            older_active = db.execute(
                "SELECT count(*),coalesce(sum(input),0),coalesce(sum(output),0) "
                "FROM reservations INDEXED BY reservation_active "
                "WHERE key_id=? AND active=1 AND started<=?",
                (key["id"], minute),
            ).fetchone()
            ledger = None
            if cached is not None:
                ledger = cached
            if ledger is None:
                row = db.execute(
                    """SELECT
                    coalesce(sum(CASE WHEN started>=? AND input_known=1 THEN input ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND output_known=1 THEN output ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND active=1 THEN input ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND active=1 THEN output ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND active=0 AND input_known=0 THEN input ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND active=0 AND output_known=0 THEN output ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND input_known=1 THEN input ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND output_known=1 THEN output ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND active=1 THEN input ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND active=1 THEN output ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND active=0 AND input_known=0 THEN input ELSE 0 END),0),
                    coalesce(sum(CASE WHEN started>=? AND active=0 AND output_known=0 THEN output ELSE 0 END),0),
                    coalesce(sum(CASE WHEN active=0 AND (input_known=0 OR output_known=0) THEN 1 ELSE 0 END),0)
                    FROM reservations WHERE key_id=? AND started>=?""",
                    (
                        day,
                        day,
                        day,
                        day,
                        day,
                        day,
                        month,
                        month,
                        month,
                        month,
                        month,
                        month,
                        key["id"],
                        month,
                    ),
                ).fetchone()
                ledger = {
                    "daily_confirmed_input_tokens": row[0],
                    "daily_confirmed_output_tokens": row[1],
                    "daily_reserved_input_tokens": row[2],
                    "daily_reserved_output_tokens": row[3],
                    "daily_retained_input_tokens": row[4],
                    "daily_retained_output_tokens": row[5],
                    "monthly_confirmed_input_tokens": row[6],
                    "monthly_confirmed_output_tokens": row[7],
                    "monthly_reserved_input_tokens": row[8],
                    "monthly_reserved_output_tokens": row[9],
                    "monthly_retained_input_tokens": row[10],
                    "monthly_retained_output_tokens": row[11],
                    "estimated_requests": row[12],
                }
                # Do not evict when a page lists more keys than the cap: a
                # sequential scan would evict the entry it will request next.
                if len(self._ledger_cache) < MAX_CACHED_KEY_LEDGERS:
                    self._ledger_cache[ledger_key] = ledger
            daily = self._total(db, key["id"], "day", day)
            monthly = self._total(db, key["id"], "month", month)
            activity = db.execute(
                "SELECT last_used FROM key_activity WHERE id=?", (key["id"],)
            ).fetchone()
        active = rolling[3] + older_active[0]
        with self._lock:
            active += sum(
                row.get("accounting_mode") == "batched_usage" and row.get("key_id") == key["id"]
                for row in self.live.values()
            )
        return {
            "requests_per_minute": rolling[0],
            "input_tokens_per_minute": rolling[1] + older_active[1],
            "output_tokens_per_minute": rolling[2] + older_active[2],
            "concurrent_requests": active,
            "daily_tokens": daily,
            "monthly_tokens": monthly,
            "daily_confirmed_tokens": ledger["daily_confirmed_input_tokens"]
            + ledger["daily_confirmed_output_tokens"],
            "daily_reserved_tokens": ledger["daily_reserved_input_tokens"]
            + ledger["daily_reserved_output_tokens"],
            "daily_retained_tokens": ledger["daily_retained_input_tokens"]
            + ledger["daily_retained_output_tokens"],
            "daily_confirmed_input_tokens": ledger["daily_confirmed_input_tokens"],
            "daily_confirmed_output_tokens": ledger["daily_confirmed_output_tokens"],
            "daily_reserved_input_tokens": ledger["daily_reserved_input_tokens"],
            "daily_reserved_output_tokens": ledger["daily_reserved_output_tokens"],
            "daily_retained_input_tokens": ledger["daily_retained_input_tokens"],
            "daily_retained_output_tokens": ledger["daily_retained_output_tokens"],
            "monthly_confirmed_tokens": ledger["monthly_confirmed_input_tokens"]
            + ledger["monthly_confirmed_output_tokens"],
            "monthly_reserved_tokens": ledger["monthly_reserved_input_tokens"]
            + ledger["monthly_reserved_output_tokens"],
            "monthly_retained_tokens": ledger["monthly_retained_input_tokens"]
            + ledger["monthly_retained_output_tokens"],
            "monthly_confirmed_input_tokens": ledger["monthly_confirmed_input_tokens"],
            "monthly_confirmed_output_tokens": ledger["monthly_confirmed_output_tokens"],
            "monthly_reserved_input_tokens": ledger["monthly_reserved_input_tokens"],
            "monthly_reserved_output_tokens": ledger["monthly_reserved_output_tokens"],
            "monthly_retained_input_tokens": ledger["monthly_retained_input_tokens"],
            "monthly_retained_output_tokens": ledger["monthly_retained_output_tokens"],
            "daily_remaining": max(0, key["daily_token_budget"] - daily)
            if key.get("daily_token_budget")
            else None,
            "monthly_remaining": max(0, key["monthly_token_budget"] - monthly)
            if key.get("monthly_token_budget")
            else None,
            "day_resets_at": day_reset,
            "month_resets_at": month_reset,
            "estimated_requests": ledger["estimated_requests"],
            "last_used_at": activity[0] if activity else None,
        }

    def query(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        model: str = "",
        key_id: str = "",
        state: str = "",
        status: int | None = None,
        outcome: str = "",
        search: str = "",
    ) -> dict:
        filters, values = [], []
        for name, value in (
            ("model", model),
            ("key_id", key_id),
            ("state", state),
            ("status", status),
        ):
            if value is not None and value != "":
                filters.append(f"{name}=?")
                values.append(value)
        if outcome in ("4xx", "5xx", "errors"):
            filters.append("status>=? AND status<?")
            values.extend({"4xx": (400, 500), "5xx": (500, 600), "errors": (400, 600)}[outcome])
        if search:
            filters.append("lower(payload) LIKE ? ESCAPE '\\'")
            values.append(
                "%"
                + search.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                + "%"
            )
        where = " WHERE " + " AND ".join(filters) if filters else ""
        with self._db() as db:
            total = db.execute("SELECT count(*) FROM requests" + where, values).fetchone()[0]
            rows = db.execute(
                "SELECT payload FROM requests" + where + " ORDER BY started DESC LIMIT ?",
                [*values, offset + limit],
            ).fetchall()
        with self._lock:
            live = [dict(r) for r in self.live.values()]

        def matches(r):
            return (
                all(
                    r.get(name) == value
                    for name, value in (
                        ("model", model),
                        ("key_id", key_id),
                        ("state", state),
                        ("status", status),
                    )
                    if value is not None and value != ""
                )
                and (
                    not outcome
                    or (outcome == "4xx" and 400 <= (r.get("status") or 0) < 500)
                    or (outcome == "5xx" and 500 <= (r.get("status") or 0) < 600)
                    or (outcome == "errors" and 400 <= (r.get("status") or 0) < 600)
                )
                and (not search or search.lower() in json.dumps(r, ensure_ascii=False).lower())
            )

        for row in live:
            if row.get("phase_started_at") and row["state"] in ("queued", "loading"):
                row["queue_ms" if row["state"] == "queued" else "loading_ms"] = max(
                    0, (time.time() - row["phase_started_at"]) * 1000
                )
            row.pop("phase_started_at", None)
        live = [r for r in live if matches(r)]
        combined = sorted(
            live + [json.loads(r[0]) for r in rows], key=lambda r: r["started_at"], reverse=True
        )
        return {"requests": combined[offset : offset + limit], "total": total + len(live)}

    def summary(self) -> dict:
        with self._lock:
            live = [dict(r) for r in self.live.values()]
        with self._db_lock:
            with self._db() as db:
                epoch = (self._db_revision, db.execute("PRAGMA data_version").fetchone()[0])
                stats_since = db.execute(
                    "SELECT value FROM metadata WHERE name='stats_since'"
                ).fetchone()[0]
                self._stats_since = stats_since
                cache_key = (epoch, stats_since)
                cached = self._summary_cache
                rows = None
                if cached is not None and cached[0] == cache_key:
                    base = dict(cached[1])
                else:
                    # One scan feeds every counter and percentile input. Repeated
                    # polls hit the cache until this or another worker commits.
                    rows = db.execute(
                        """SELECT status,
                        json_extract(payload,'$.usage_source'),
                        json_extract(payload,'$.input_tokens'),
                        json_extract(payload,'$.output_tokens'),
                        json_extract(payload,'$.latency_ms'),
                        json_extract(payload,'$.ttft_ms'),
                        json_extract(payload,'$.latency_excluding_startup_ms'),
                        json_extract(payload,'$.ttft_excluding_startup_ms'),
                        json_extract(payload,'$.engine_start_to_ready_ms'),
                        json_extract(payload,'$.proxy_decode_tokens_per_second'),
                        json_extract(payload,'$.input_tokens_total'),
                        json_extract(payload,'$.input_tokens_cached'),
                        json_extract(payload,'$.usage_status')
                        FROM requests WHERE started>=?""",
                        (stats_since,),
                    ).fetchall()

        if rows is not None:
            counts = [0] * 12
            latencies, ttft_values, decode_values, startup_values = [], [], [], []
            cache_total_known = 0
            for (
                status,
                usage_source,
                input_tokens,
                output_tokens,
                latency_ms,
                ttft_ms,
                latency_excluding_startup_ms,
                ttft_excluding_startup_ms,
                engine_start_to_ready_ms,
                decode_rate,
                input_total,
                input_cached,
                usage_status,
            ) in rows:
                status = status or 0
                counts[0] += 1
                counts[1] += status >= 400
                counts[2] += usage_source in ("unknown", "reservation")
                counts[3] += input_tokens or 0
                counts[4] += output_tokens or 0
                counts[5] += 400 <= status < 500
                counts[6] += status >= 500
                counts[7] += input_total or 0
                counts[8] += input_cached or 0
                counts[9] += usage_status == "authoritative"
                counts[10] += input_total is not None
                cache_known = (
                    input_total is not None
                    and input_cached is not None
                    and input_cached <= input_total
                )
                counts[11] += cache_known
                if cache_known:
                    cache_total_known += input_total
                effective_latency = (
                    latency_excluding_startup_ms
                    if latency_excluding_startup_ms is not None
                    else latency_ms
                )
                if effective_latency is not None:
                    latencies.append(effective_latency)
                effective_ttft = (
                    ttft_excluding_startup_ms if ttft_excluding_startup_ms is not None else ttft_ms
                )
                if effective_ttft is not None:
                    ttft_values.append(effective_ttft)
                if engine_start_to_ready_ms is not None:
                    startup_values.append(engine_start_to_ready_ms)
                if decode_rate is not None:
                    decode_values.append(decode_rate)
            latencies.sort()
            ttft_values.sort()
            decode_values.sort()
            startup_values.sort()

            def percentile(q, values):
                import math

                return values[max(0, math.ceil(len(values) * q) - 1)] if values else None

            cache_known_requests = counts[11]
            base = {
                "dropped_history": 0,
                "since": stats_since,
                "requests": counts[0],
                "active": 0,
                "queued": 0,
                "loading": 0,
                "streaming": 0,
                "errors": counts[1],
                "client_errors": counts[5],
                "server_errors": counts[6],
                "p50_latency_ms": percentile(0.5, latencies),
                "p95_latency_ms": percentile(0.95, latencies),
                "p50_ttft_ms": percentile(0.5, ttft_values),
                "p95_ttft_ms": percentile(0.95, ttft_values),
                "p50_engine_start_to_ready_ms": percentile(0.5, startup_values),
                "p95_engine_start_to_ready_ms": percentile(0.95, startup_values),
                "engine_start_to_ready_samples": len(startup_values),
                "p50_decode_tokens_per_second": percentile(0.5, decode_values),
                "p95_decode_tokens_per_second": percentile(0.95, decode_values),
                "unknown_usage": counts[2],
                "input_tokens": counts[3],
                "output_tokens": counts[4],
                "input_tokens_total": counts[7],
                "input_tokens_cached": counts[8],
                "authoritative_usage_requests": counts[9],
                "input_count_known_requests": counts[10],
                "cache_known_requests": cache_known_requests,
                "cache_unknown_requests": max(0, counts[10] - cache_known_requests),
                "cache_hit_ratio": (counts[8] / cache_total_known if cache_total_known else None),
                "cache_coverage": (cache_known_requests / counts[10] if counts[10] else None),
            }
            with self._db_lock:
                with self._db() as db:
                    current_epoch = (
                        self._db_revision,
                        db.execute("PRAGMA data_version").fetchone()[0],
                    )
                if current_epoch == epoch:
                    self._summary_cache = (cache_key, base)

        base.update(
            dropped_history=self.dropped_history,
            active=len(live),
            queued=sum(r["state"] == "queued" for r in live),
            loading=sum(r["state"] == "loading" for r in live),
            streaming=sum(r["state"] == "streaming" for r in live),
        )
        return base

    def reset_stats(self):
        self._stats_since = time.time()
        with self._db() as db:
            db.execute("UPDATE metadata SET value=? WHERE name='stats_since'", (self._stats_since,))


_instances: dict[str, Accounting] = {}
_instances_lock = threading.Lock()


def get_accounting() -> Accounting:
    from backend.data_store import get_store

    path = os.path.join(get_store()._config_dir, "proxy-accounting.sqlite3")
    with _instances_lock:
        if path not in _instances:
            _instances[path] = Accounting(path)
        return _instances[path]
