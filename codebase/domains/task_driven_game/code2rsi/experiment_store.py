from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import threading
import time


def utc():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Store:
    def __init__(self, path, readonly=False):
        self.path = Path(path)
        if self.path.is_symlink():
            raise ValueError("Database may not be a symlink")
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = (sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False, timeout=60)
                   if readonly else sqlite3.connect(self.path, check_same_thread=False, timeout=60))
        if not readonly:
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS records (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY, run_id TEXT, time_utc TEXT, kind TEXT, payload TEXT);
            """)
            self.db.commit()
            self.path.chmod(0o600)

    def close(self):
        with self.lock:
            self.db.close()

    def get(self, key, default=None):
        with self.lock:
            row = self.db.execute("SELECT value FROM records WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key, value):
        with self.lock, self.db:
            self.db.execute("INSERT INTO records VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                            (key, encode(value)))

    def records(self, prefix):
        with self.lock:
            rows = self.db.execute("SELECT key,value FROM records WHERE substr(key,1,?)=? ORDER BY key",
                                   (len(prefix), prefix)).fetchall()
        return [(k, json.loads(v)) for k, v in rows]

    def event(self, run_id, kind, payload):
        with self.lock, self.db:
            self.db.execute("INSERT INTO events(run_id,time_utc,kind,payload) VALUES (?,?,?,?)",
                            (run_id, utc(), kind, encode(payload)))

    @contextmanager
    def step(self, run_id, kind, **metadata):
        start, clock = utc(), time.perf_counter()
        status = "complete"
        try:
            yield
        except BaseException as exc:
            status = "failed"
            metadata["error_type"] = type(exc).__name__
            raise
        finally:
            self.event(run_id, kind, dict(metadata, started_at=start, ended_at=utc(),
                                         duration_seconds=time.perf_counter()-clock, status=status))


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def usage_record(response, model):
    raw = response.get("usage") or {}
    prompt = raw.get("prompt_tokens")
    completion = raw.get("completion_tokens")
    prompt_details = raw.get("prompt_tokens_details") or {}
    completion_details = raw.get("completion_tokens_details") or {}
    cached = raw.get("prompt_cache_hit_tokens", prompt_details.get("cached_tokens"))
    actual = raw.get("cost")
    actual = float(actual) if finite_number(actual) else None
    estimate = None
    if finite_number(prompt) and finite_number(completion):
        cache = min(prompt, cached) if finite_number(cached) else 0
        estimate = ((prompt-cache)*model["input_usd_per_million"] +
                    cache*model["cache_read_usd_per_million"] +
                    completion*model["output_usd_per_million"])/1e6
    return {
        "raw_usage": raw, "prompt_tokens": prompt, "completion_tokens": completion,
        "total_tokens": raw.get("total_tokens"), "cached_tokens": cached,
        "cache_write_tokens": prompt_details.get("cache_write_tokens"),
        "reasoning_tokens": completion_details.get("reasoning_tokens"),
        "actual_cost_usd": actual, "estimated_cost_usd": estimate,
        "cost_source": "api.usage.cost" if actual is not None else "configured_token_rates" if estimate is not None else "unavailable",
        "estimate_source": model["price_source"],
    }
