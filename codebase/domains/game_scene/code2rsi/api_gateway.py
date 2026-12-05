from contextlib import contextmanager
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import http.client
import ssl
import time
import os
from pathlib import Path
import secrets
import threading
import urllib.error
import urllib.request

from common import read_json, write_json
from execution import file_lock, check_cancelled
from framework.utils import providers

MODEL = 'deepseek-v4.1-flash'
PROVIDER = 'deepseek'
UPSTREAM = providers.provider('deepseek').chat_completions_url()
PROCESS_OWNER = f'{os.getpid()}-{secrets.token_hex(12)}'
SETTLED = {'complete', 'rejected_before_inference'}


def api_key(config):
    endpoint = providers.credentials(config, 'deepseek')
    name = endpoint.key_name()
    value = endpoint.api_key or ''
    if not value and config.get('secrets_file'):
        for line in Path(config['secrets_file']).read_text().splitlines():
            key, sep, candidate = line.partition('=')
            if sep and key.strip().removeprefix('export ') == name:
                value = candidate.strip().strip('\"\'')
                break
    if not value:
        raise RuntimeError(f'{name} is not configured')
    return value


def official_cost(usage, prices):
    hit_price, miss_price, output_price = prices
    hit = usage.get('prompt_cache_hit_tokens', 0)
    miss = usage.get('prompt_cache_miss_tokens', usage.get('prompt_tokens', 0) - hit)
    output = usage.get('completion_tokens', 0)
    if any(type(x) is not int or x < 0 for x in (hit, miss, output)):
        raise RuntimeError('Invalid provider token count')
    return float((hit * hit_price + miss * miss_price + output * output_price) / 1000000)


def summarize(work):
    path = Path(work) / 'api_usage.json'
    if not path.exists():
        return {'known_cost_usd': 0.0, 'requests': 0, 'incomplete_requests': 0, 'reserved_cost_usd': 0.0, 'cost_upper_bound_usd': 0.0, 'by_round': {}}
    ledger = read_json(path)
    groups = {}
    for row in ledger['requests']:
        parts = Path(row['session']).parts
        group = row.get('round') or ('rsi-' + str(int(parts[1][1:]) - 1) if parts[0] == 'proposals' else parts[0])
        item = groups.setdefault(group, {'known_cost_usd': 0.0, 'requests': 0,
                                        'prompt_tokens': 0, 'completion_tokens': 0, 'incomplete_requests': 0, 'reserved_cost_usd': 0.0})
        item['requests'] += 1
        item['known_cost_usd'] += row.get('cost_usd', 0.0)
        item['incomplete_requests'] += row['status'] not in SETTLED
        if row['status'] in ('reserved', 'unresolved', 'failed_reserved', 'retry_exhausted') and 'cost_usd' not in row:
            item['reserved_cost_usd'] += row['reserved_usd']
        usage = row.get('usage', {})
        item['prompt_tokens'] += usage.get('prompt_tokens', 0)
        item['completion_tokens'] += usage.get('completion_tokens', 0)
    return {'known_cost_usd': sum(g['known_cost_usd'] for g in groups.values()),
            'reserved_cost_usd': sum(g['reserved_cost_usd'] for g in groups.values()),
            'cost_upper_bound_usd': sum(g['known_cost_usd'] + g['reserved_cost_usd'] for g in groups.values()),
            'requests': len(ledger['requests']),
            'incomplete_requests': sum(g['incomplete_requests'] for g in groups.values()), 'by_round': groups}


class ProviderFailure(RuntimeError):
    def __init__(self, error, generation_id=None):
        super().__init__('Upstream stream error: ' + str(error.get('message', 'unknown'))[:300])
        try:
            self.code = int(error.get('code', 0))
        except (TypeError, ValueError):
            self.code = 0
        self.generation_id = generation_id


def retryable(exc):
    if isinstance(exc, (ProviderFailure, urllib.error.HTTPError)):
        return exc.code in {408, 409, 425, 429, 500, 502, 503, 504}
    if isinstance(exc, urllib.error.URLError):
        return not isinstance(exc.reason, ssl.SSLCertVerificationError)
    return isinstance(exc, (TimeoutError, ConnectionError, http.client.IncompleteRead))


def usage_from_response(payload, streaming, expected_provider=PROVIDER, prices=None):
    if streaming:
        objects = []
        for line in payload.decode('utf-8').splitlines():
            if line.startswith('data:') and line[5:].strip() != '[DONE]':
                objects.append(json.loads(line[5:].strip()))
    else:
        objects = [json.loads(payload)]
    error_row = next((row for row in objects if row.get('error')), None)
    if error_row:
        raise ProviderFailure(error_row['error'], error_row.get('id'))
    usage = next((row['usage'] for row in reversed(objects) if row.get('usage')), None)
    if isinstance(usage, dict):
        usage = {**usage, 'cost': official_cost(usage, prices), 'cost_source': 'configured_token_rates'}
    if not isinstance(usage, dict) or type(usage.get('cost')) not in (int, float):
        raise RuntimeError('Provider token usage is missing; stop for billing reconciliation')
    cost = Decimal(str(usage['cost']))
    if not cost.is_finite() or cost < 0:
        raise RuntimeError('Invalid provider cost')
    for field in ('prompt_tokens', 'completion_tokens'):
        if type(usage.get(field)) is not int or usage[field] < 0:
            raise RuntimeError('Invalid provider token count')
    provider = next((row.get('provider') for row in objects if row.get('provider')), None)
    generation_id = next((row.get('id') for row in objects if row.get('id')), None)
    return usage, generation_id, provider


class Meter:
    def __init__(self, work, session, config, key, opener=None):
        self.work, self.session, self.config, self.key = Path(work), Path(session), config, key
        self.opener = opener or urllib.request.urlopen
        self.provider = config.get('provider', PROVIDER)
        self.model = config.get('model', MODEL)
        if self.provider != PROVIDER:
            raise ValueError('Unsupported explicitly pinned provider')
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.ledger = self.work / 'api_usage.json'
        self.limit = Decimal(str(config['max_cost_usd']))
        self.prompt_price = Decimal(str(config['max_prompt_price_per_million']))
        self.output_price = Decimal(str(config['max_completion_price_per_million']))
        self.hit_price = Decimal(str(config.get('cache_hit_price_per_million', config['max_prompt_price_per_million'])))
        self.output_cap = config.get('max_output_tokens', 10240)
        self.reasoning_enabled = config.get('reasoning_enabled')
        if self.reasoning_enabled is not None and type(self.reasoning_enabled) is not bool:
            raise ValueError('reasoning_enabled must be boolean')
        self.retry_rounds = config.get('max_retry_rounds', 0)
        self.retry_delay = config.get('retry_backoff_sec', 2)
        self.sleeper = time.sleep
        for name in ('max_requests', 'max_requests_per_session'):
            value = config.get(name, 0)
            if type(value) is not int or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer (0 means unlimited)')
        if type(self.retry_rounds) is not int or not 0 <= self.retry_rounds <= 10:
            raise ValueError('max_retry_rounds must be an integer in [0,10]')
        if type(self.retry_delay) not in (int, float) or not 0 <= self.retry_delay <= 60:
            raise ValueError('retry_backoff_sec must be in [0,60]')
        if any(not x.is_finite() or x <= 0 for x in (self.limit, self.prompt_price, self.output_price)):
            raise ValueError('Positive finite price and budget limits are required')
        if type(self.output_cap) is not int or not 1 <= self.output_cap <= 65536:
            raise ValueError('Pilot output cap must be in [1,65536]')
        self.reserve = (Decimal(1048576) * self.prompt_price + self.output_cap * self.output_price) / 1000000

    def forward(self, body):
        with self.lock:
            request_group = secrets.token_hex(8)
            for retry_round in range(self.retry_rounds + 1):
                self._check()
                try:
                    return self._forward(body, retry_round, request_group)
                except Exception as exc:
                    if not retryable(exc) or retry_round >= self.retry_rounds:
                        raise
                    delay = self._retry_delay(exc, retry_round)
                    print(f'API transient {type(exc).__name__}; retry {retry_round + 1}/{self.retry_rounds} in {delay}s (budget remains enforced)', flush=True)
                    self.sleeper(delay)

    def _check(self):
        check_cancelled()
        if (self.work / 'API_STOP').exists():
            raise RuntimeError('API_STOP: external calls are paused by the user')
        if self.stop_event.is_set():
            raise RuntimeError('Gateway session stopped; no further requests')

    def _retry_delay(self, exc, retry_round):
        delay = self.retry_delay * 2 ** retry_round
        if getattr(exc, 'code', None) == 429:
            delay = max(delay, self.config.get('rate_limit_backoff_sec', self.retry_delay) * 2 ** retry_round)
        headers = getattr(exc, 'headers', None)
        try:
            delay = max(delay, float(headers.get('Retry-After', 0))) if headers else delay
        except (ValueError, TypeError):
            pass
        return min(60, delay)

    def _reserve(self, body, retry_round, request_group):
        with file_lock(self.work / '.api-usage.lock', blocking=True):
            ledger = read_json(self.ledger) if self.ledger.exists() else {'requests': []}
            rows = ledger['requests']
            if any(r['status'] not in (*SETTLED, 'failed_reserved', 'reserved')
                   or (r['status'] == 'reserved' and r.get('owner') != PROCESS_OWNER) for r in rows):
                raise RuntimeError('An earlier API request is unresolved; no automatic retry')
            session_name = str(self.session.relative_to(self.work))
            request_limit = self.config.get('max_requests', 128)
            if request_limit and len(rows) >= request_limit:
                raise RuntimeError('Pilot API request count limit reached')
            groups = {r.get('request_group') or f"legacy-{r['index']}"
                      for r in rows if r['session'] == session_name}
            session_limit = self.config.get('max_requests_per_session', 16)
            if session_limit and request_group not in groups and len(groups) >= session_limit:
                raise RuntimeError('Per-session logical model-turn limit reached')
            spent = sum((Decimal(str(r['cost_usd'] if r['status'] in SETTLED else r['reserved_usd']))
                         for r in rows), Decimal(0))
            if spent + self.reserve > self.limit:
                active = sum((Decimal(str(r['reserved_usd'])) for r in rows if r['status'] == 'reserved'), Decimal(0))
                if active and spent - active + self.reserve <= self.limit:
                    return None, .25
                raise RuntimeError('Pilot cost budget reached; no new API request was sent')
            cooldown = ledger.get('not_before', 0) - time.time()
            if cooldown > 0:
                return None, cooldown
            index = len(rows) + 1
            folder = self.session / 'api' / f'request-{index}'
            row = {'index':index, 'session':session_name, 'status':'reserved',
                   'reserved_usd':float(self.reserve), 'model':self.model, 'provider':self.provider,
                   'max_cost_usd':float(self.limit), 'request_group':request_group,
                   'retry_round':retry_round, 'max_retry_rounds':self.retry_rounds, 'owner':PROCESS_OWNER}
            rows.append(row)
            ledger['not_before'] = time.time() + self.config.get('min_request_interval_sec', 0)
            write_json(folder / 'request.json', body)
            write_json(self.ledger, ledger)
            write_json(self.work / 'cost_report.json', summarize(self.work))
            return (row, folder), 0

    def _settle(self, row, folder, cooldown=0):
        with file_lock(self.work / '.api-usage.lock', blocking=True):
            ledger = read_json(self.ledger)
            prior = ledger['requests'][row['index'] - 1]
            if prior['status'] != 'reserved' or prior.get('owner') != PROCESS_OWNER or prior.get('request_group') != row['request_group']:
                raise RuntimeError('Reservation changed before settlement')
            ledger['requests'][row['index'] - 1] = row
            if cooldown:
                ledger['not_before'] = max(ledger.get('not_before', 0), time.time() + cooldown)
            write_json(self.ledger, ledger)
            write_json(folder / 'billing.json', row)
            write_json(self.work / 'cost_report.json', summarize(self.work))

    def _forward(self, body, retry_round=0, request_group=None):
        if body.get('model') != self.model or 'models' in body or body.get('plugins'):
            raise ValueError('Only the pinned text model without server-side plugins is allowed')
        for msg in body.get('messages', []):
            content = msg.get('content')
            if isinstance(content, list):
                for part in content:
                    if part.get('type') == 'text':
                        continue
                    if (not self.config.get('allow_images', False) or part.get('type') != 'image_url'
                            or not part.get('image_url', {}).get('url', '').startswith('data:image/')):
                        raise ValueError('Only explicitly enabled inline image inputs are permitted')
        body = dict(body)
        cap = body.pop('max_completion_tokens', body.pop('max_tokens', self.output_cap))
        if type(cap) is not int or cap < 1:
            raise ValueError('Invalid output limit')
        body['max_tokens'] = min(cap, self.output_cap)
        body.pop('provider', None)
        body.pop('reasoning', None)
        body.pop('reasoning_effort', None)
        if self.reasoning_enabled is not None:
            body['thinking'] = {'type': 'enabled' if self.reasoning_enabled else 'disabled'}
        waiting_since = time.monotonic()
        while True:
            self._check()
            reserved, wait_for = self._reserve(body, retry_round, request_group)
            if reserved is not None:
                row, folder = reserved
                break
            if time.monotonic() - waiting_since > self.config.get('reservation_wait_timeout_sec', 900):
                raise RuntimeError('Timed out waiting for shared API budget or rate-limit cooldown')
            self.sleeper(min(wait_for, 1.0))
        request = urllib.request.Request(UPSTREAM, data=json.dumps(body).encode(),
                   headers={'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'}, method='POST')
        try:
            timeout = self.config.get('request_timeout_sec', 1200)
            deadline = time.monotonic() + timeout
            chunks, length = [], 0
            suffix = 'sse' if body.get('stream') else 'json'
            partial = folder / ('response.partial.' + suffix)
            with self.opener(request, timeout=timeout) as response, partial.open('wb') as saved:
                content_type = response.headers.get('Content-Type', 'application/json')
                read_chunk = getattr(response, 'read1', response.read)
                while True:
                    self._check()
                    if time.monotonic() > deadline:
                        raise TimeoutError('Upstream response exceeded the request deadline')
                    chunk = read_chunk(65536)
                    if not chunk:
                        break
                    saved.write(chunk)
                    saved.flush()
                    chunks.append(chunk)
                    length += len(chunk)
                    if length > 32 * 1024 * 1024:
                        raise RuntimeError('Oversize response; billing requires reconciliation')
            payload = b''.join(chunks)
            partial.rename(folder / ('response.' + suffix))
            usage, generation_id, provider = usage_from_response(payload, body.get('stream', False), self.provider,
                                                                 (self.hit_price, self.prompt_price, self.output_price))
            row.update(status='complete', usage=usage, cost_usd=usage['cost'], generation_id=generation_id,
                       reported_provider=provider)
            if Decimal(str(usage['cost'])) > self.reserve:
                row['status'] = 'price_bound_exceeded'
                raise RuntimeError('Provider charge exceeded the reserved bound; stopped')
        except BaseException as exc:
            if row['status'] == 'reserved':
                row['status'] = 'unresolved'
            row['error_type'] = type(exc).__name__
            row['error_message'] = str(exc).replace(self.key, '[REDACTED]')[:500]
            row['retryable'] = retryable(exc)
            if isinstance(exc, ProviderFailure):
                row['upstream_error_code'] = exc.code
                row['generation_id'] = exc.generation_id
            if row['status'] == 'unresolved' and retryable(exc) and self.retry_rounds:
                row['status'] = 'failed_reserved' if retry_round < self.retry_rounds else 'retry_exhausted'
            if isinstance(exc, urllib.error.HTTPError):
                row['http_status'] = exc.code
                raw_error = exc.read(1024 * 1024).replace(self.key.encode(), b'[REDACTED]')
                (folder / 'upstream_error.txt').write_bytes(raw_error)
            cooldown = self._retry_delay(exc, retry_round) if getattr(exc, 'code', None) == 429 else 0
            self._settle(row, folder, cooldown=cooldown)
            if getattr(exc, 'code', None) in {401, 402, 403}:
                write_json(self.work / 'API_STOP', {'reason': 'terminal_auth_or_billing_error',
                           'status': exc.code, 'request_index': row['index']})
            raise
        self._settle(row, folder)
        return payload, content_type


@contextmanager
def gateway(work, session, config):
    meter = Meter(work, session, config, api_key(config))
    local_token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != '/v1/chat/completions' or self.headers.get('Authorization') != 'Bearer ' + local_token:
                self.send_error(403)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 16 * 1024 * 1024:
                    raise ValueError('Invalid request size')
                body = json.loads(self.rfile.read(size))
                payload, kind = meter.forward(body)
                status = 200
            except Exception as exc:
                status, kind = 502, 'application/json'
                payload = json.dumps({'error': {'message': 'Metered request stopped; inspect local billing records',
                                               'type': type(exc).__name__}}).encode()
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1', local_token
    finally:
        meter.stop_event.set()
        server.shutdown()
        server.server_close()
        thread.join()
