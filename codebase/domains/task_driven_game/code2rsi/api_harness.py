from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import urllib.error
import urllib.request

from common import ARTIFACTS, digest
from evaluation import evaluate_static
from experiment_store import encode, finite_number, usage_record, utc
from framework.execution import check_cancelled
from framework.utils import providers

URL = providers.provider("deepseek").chat_completions_url()


class CallStopped(RuntimeError):
    pass


class TransientAPIError(CallStopped):
    def __init__(self, code):
        self.code = code
        super().__init__(f"Transient provider failure ({code})")


RETRYABLE_CODES = {429, 502, 503, 504}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise CallStopped("API redirect refused")


def transport(payload, key, timeout):
    request = urllib.request.Request(URL, data=encode(payload).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.build_opener(NoRedirect).open(request, timeout=timeout) as response:
        data = response.read(8_000_001)
        if len(data) > 8_000_000:
            raise CallStopped("Oversize API response")
        headers = {k: v for k, v in response.headers.items()
                   if k.lower() in {"date", "x-request-id", "cf-ray"}}
        return json.loads(data), {"http_status": response.status, "headers": headers}


def scrub(value, secret):
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]") if secret else value
    if isinstance(value, list):
        return [scrub(v, secret) for v in value]
    if isinstance(value, dict):
        return {k: scrub(v, secret) for k, v in value.items()}
    return value


class Client:
    def __init__(self, config, ledger, run_id, budget_usd, authorized=False, sender=transport):
        self.config, self.ledger, self.run_id = config, ledger, run_id
        self.budget_usd, self.authorized, self.sender = budget_usd, authorized, sender
        if authorized and any(config["model"][k] <= 0 for k in (
                "input_usd_per_million", "output_usd_per_million",
                "max_input_usd_per_million", "max_output_usd_per_million")):
            raise ValueError("Configure current official prices and reservation rates before model calls")
        self.budget_lock = threading.RLock()
        self.active_calls = set()
        self.stopped = threading.Event()

    def call(self, messages, tools, method, call_id, store, metadata, *, tool_choice="auto", max_tokens=None, timeout_seconds=None):
        model = self.config["model"]
        retries = model.get("max_transient_retries", 0)
        for attempt in range(retries + 1):
            check_cancelled()
            if self.stopped.is_set():
                raise CallStopped("Another task stopped this study; no new requests")
            attempt_id = call_id if attempt == 0 else f"{call_id}/retry{attempt}"
            try:
                return self._call_once(messages, tools, method, attempt_id, store,
                    dict(metadata, logical_call_id=call_id, transport_attempt=attempt), tool_choice=tool_choice,
                    max_tokens=max_tokens, timeout_seconds=timeout_seconds)
            except TransientAPIError as exc:
                if attempt >= retries:
                    self.stopped.set()
                    raise CallStopped(f"Transient retry limit reached after {attempt+1} attempts") from exc
                delay = min(model.get("retry_initial_seconds", 5) * 2**attempt,
                            model.get("retry_max_seconds", 60))
                store.event(self.run_id, "retry_backoff", {"logical_call_id": call_id,
                    "method": method, "after_attempt": attempt, "provider_error_code": exc.code,
                    "delay_seconds": delay, "next_attempt": attempt+1})
                print(f"[{method}] provider {exc.code}; retry {attempt+1}/{retries} in {delay}s", flush=True)
                if self.stopped.wait(delay):
                    raise CallStopped("Retry cancelled after another task stopped")
            except BaseException:
                self.stopped.set()
                raise

    def _call_once(self, messages, tools, method, call_id, store, metadata, *, tool_choice="auto", max_tokens=None, timeout_seconds=None):
        if not self.authorized:
            raise CallStopped("Model calls require --allow-model-calls and an explicit --budget-usd")
        model = self.config["model"]
        output_limit = model['max_tokens'] if max_tokens is None else max_tokens
        if not isinstance(output_limit, int) or not 1 <= output_limit <= 32768:
            raise ValueError('Invalid output token limit')
        request_timeout = model['timeout_seconds'] if timeout_seconds is None else timeout_seconds
        if not isinstance(request_timeout, (int, float)) or not 0 < request_timeout <= 600:
            raise ValueError('Invalid request timeout')
        endpoint = providers.credentials(model, "deepseek")
        key = endpoint.api_key or ""
        if not key:
            raise CallStopped(f"Missing {endpoint.key_name()}")
        payload = {"model": model["id"], "messages": messages, "tools": tools,
                   "tool_choice": tool_choice, "stream": False,
                   "temperature": model["temperature"], "max_tokens": output_limit, "thinking": {"type": "disabled"}}
        identity = digest(payload)
        request_key = f"call/{self.run_id}/{call_id}"
        archive_key = f"request/{self.run_id}/{call_id}"
        byte_count = len(encode(payload).encode())
        if byte_count > model["max_request_bytes"]:
            raise CallStopped("Request exceeds configured byte limit; no silent evidence truncation")
        reserved = ((byte_count + 8192)*model["max_input_usd_per_million"] +
                    output_limit*model["max_output_usd_per_million"])/1e6
        with self.budget_lock:
            check_cancelled()
            if self.stopped.is_set():
                raise CallStopped("Study stopped before reservation")
            existing = self.ledger.get(request_key)
            if existing:
                if existing["request_hash"] != identity:
                    raise CallStopped("A resumed request changed")
                if existing["status"] == "retryable_error":
                    raise TransientAPIError(existing["provider_error_code"])
                if existing["status"] != "complete":
                    raise CallStopped("Prior request is failed/uncertain; refusing an automatic repeat charge")
                cached = store.get(archive_key)
                if not cached:
                    raise CallStopped("Completed ledger request has no archived response")
                return cached["response"]
            history = self.ledger.records(f"call/{self.run_id}/")
            if any(r["status"] not in {"complete", "retryable_error", "superseded_route_error"} and
                   not (r["status"] == "reserved" and k in self.active_calls) for k, r in history):
                raise CallStopped("Study has an unresolved model request; inspect its ledger before proceeding")
            rows = [r for _, r in history]
            if sum(r["method"] == method for r in rows) >= self.config["experiment"]["max_calls_per_method"]:
                raise CallStopped("Per-method request cap reached")
            used = sum(r["accounted_cost_usd"] for r in rows)
            method_used = sum(r["accounted_cost_usd"] for r in rows if r["method"] == method)
            if used + reserved > self.budget_usd or method_used + reserved > self.budget_usd / 2:
                raise CallStopped("Cost allowance exhausted before request; equal half-budget per method")
            started, clock = utc(), time.perf_counter()
            record = dict(metadata, method=method, request_hash=identity, status="reserved",
                          started_at=started, reserved_cost_usd=reserved, accounted_cost_usd=reserved,
                          request_bytes=byte_count, requested_model=model["id"], requested_provider=endpoint.name,
                          request_timeout_seconds=request_timeout, requested_max_tokens=output_limit)
            self.ledger.put(request_key, record)
            store.put(archive_key, {"request": scrub(payload, key), "metadata": record})
            self.active_calls.add(request_key)
        try:
            response, http = self.sender(payload, key, request_timeout)
            response, http = scrub(response, key), scrub(http, key)
            usage = usage_record(response, model)
            record.update(usage, ended_at=utc(), duration_seconds=time.perf_counter()-clock,
                          response_id=response.get("id"), returned_model=response.get("model"),
                          returned_provider=response.get("provider"), http=http,
                          time_to_first_token_seconds=None, streaming=False,
                          server_created=response.get("created"),
                          system_fingerprint=response.get("system_fingerprint"))
            cost = usage["actual_cost_usd"] if usage["actual_cost_usd"] is not None else usage["estimated_cost_usd"]
            record["accounted_cost_usd"] = cost if cost is not None else reserved
            store.put(archive_key, {"request": scrub(payload, key), "response": response, "metadata": record})
            if response.get("error") or not response.get("choices"):
                error = response.get("error") or {}
                code = error.get("code") if isinstance(error, dict) else None
                if str(code).isdigit():
                    code = int(code)
                if code in RETRYABLE_CODES:
                    raise TransientAPIError(code)
                raise CallStopped("DeepSeek returned an error or no choices")
            if response.get("model") != model["id"]:
                raise CallStopped("Returned model differs from the frozen model")
            if cost is None:
                raise CallStopped("API token usage missing; cannot account for cost")
            if cost > reserved + 1e-9:
                raise CallStopped("Actual charge exceeded conservative reservation; stop and inspect")
            record["status"] = "complete"
            self.ledger.put(request_key, record)
            store.put(archive_key, {"request": scrub(payload, key), "response": response, "metadata": record})
            return response
        except BaseException as exc:
            code = getattr(exc, "code", None)
            retryable = (isinstance(exc, TransientAPIError) or
                         isinstance(exc, urllib.error.HTTPError) and code in RETRYABLE_CODES)
            record.update(status="retryable_error" if retryable else "failed", ended_at=utc(),
                          duration_seconds=time.perf_counter()-clock, error_type=type(exc).__name__,
                          provider_error_code=code if retryable else None,
                          http_status=code if isinstance(exc, urllib.error.HTTPError) else None)
            self.ledger.put(request_key, record)
            store.event(self.run_id, "api_failure", record)
            if retryable:
                raise TransientAPIError(code) from exc
            raise
        finally:
            with self.budget_lock:
                self.active_calls.discard(request_key)


def tool(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False}}}


TOOLS = [
    tool("read_file", "Read one supplied input, retained instruction, feedback or output file.",
         {"path": {"type": "string"}}, ["path"]),
    tool("write_file", "Write one permitted output file as UTF-8 text. No other paths can change.",
         {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    tool("check_world", "Run the fixed local static checker on the current output files.", {}, []),
]


def score_files(case, files, scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cell-", dir=scratch) as directory:
        root = Path(directory)
        for name in ARTIFACTS:
            if name in files:
                (root / name).write_text(files[name], encoding="utf-8")
        return evaluate_static(case, root)


class FileHarness:
    def __init__(self, client, scratch):
        self.client, self.scratch = client, Path(scratch)

    def run(self, *, prompt, inputs, outputs, case, role, method, session_id, store, metadata, turns):
        key = f"session/{self.client.run_id}/{session_id}"
        identity = digest({"prompt": prompt, "inputs": inputs, "outputs": outputs, "turns": turns})
        saved = store.get(key)
        if saved and saved["identity"] != identity:
            raise RuntimeError("Session identity changed")
        if saved and saved["status"] == "complete":
            if digest(saved["result"]) != saved["result_hash"]:
                raise RuntimeError("Cached session contents changed")
            return saved["result"]
        files = dict(inputs)
        files.update(outputs)
        allowed = set(ARTIFACTS) if role == "constructor" else {"proposal.json"}
        tools = TOOLS if role == "constructor" else TOOLS[:2]
        messages = [{"role": "system", "content": prompt +
                    "\nUse only the supplied file tools. These files are virtual. "
                    "No shell, network, renderer or external evaluator is available. "
                    "Write the required files using write_file, then give a brief final response."},
                    {"role": "user", "content": "Supplied files\n" + encode(files)}]
        start, clock = utc(), time.perf_counter()
        used_turns, tool_count, end_reason = 0, 0, "turn_limit"
        for turn in range(turns):
            response = self.client.call(messages, tools, method, f"{session_id}/turn{turn}", store,
                                        dict(metadata, role=role, session_id=session_id, turn=turn))
            used_turns += 1
            choice = response["choices"][0]
            message = choice["message"]
            messages.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                end_reason = choice.get("finish_reason", "stop")
                break
            if len(calls) > 32:
                raise CallStopped("Too many tool calls in one response")
            for call in calls:
                tool_count += 1
                begin, tool_clock = utc(), time.perf_counter()
                name = call["function"]["name"]
                result = None
                try:
                    args = json.loads(call["function"]["arguments"])
                    if not isinstance(args, dict):
                        raise ValueError("Tool arguments must be an object")
                    if name == "read_file":
                        result = {"content": files[args["path"]]}
                    elif name == "write_file":
                        path, content = args["path"], args["content"]
                        if path not in allowed or not isinstance(content, str) or len(content.encode()) > 200000:
                            raise ValueError("Invalid output path, content or size")
                        files[path] = content
                        result = {"written": path, "bytes": len(content.encode()),
                                  "sha256": hashlib.sha256(content.encode()).hexdigest()}
                    elif name == "check_world" and case is not None:
                        result = score_files(case, files, self.scratch)
                    else:
                        raise ValueError("Unknown tool")
                except (ValueError, KeyError, TypeError) as exc:
                    result = {"error": str(exc)}
                store.event(self.client.run_id, "tool", dict(metadata, session_id=session_id, turn=turn,
                            tool=name, tool_call_id=call["id"], started_at=begin, ended_at=utc(),
                            duration_seconds=time.perf_counter()-tool_clock, result=result))
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": encode(result)})
        result = {"files": {k: v for k, v in files.items() if k in allowed}, "turns": used_turns,
                  "tool_calls": tool_count, "end_reason": end_reason,
                  "started_at": start, "ended_at": utc(), "duration_seconds": time.perf_counter()-clock}
        store.put(key, {"identity": identity, "status": "complete", "result": result,
                        "result_hash": digest(result)})
        return result
