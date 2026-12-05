import contextlib
import fcntl
import json
import os
from pathlib import Path
import threading
import sys
import urllib.error
import urllib.request

sys.path.append(str(Path(__file__).resolve().parents[3]))
from framework.utils import providers

LOCK = threading.Lock()


def usage_cost(usage, model='gpt-6-luna'):
    if model in ('z-ai/glm-5.3-flash', 'qwen/qwen3.8-27b'):
        if usage.get('cost') is None:
            raise ValueError('API response omitted its billed cost')
        return float(usage['cost'])
    details = usage.get('prompt_tokens_details', {})
    cached, written = details.get('cached_tokens', 0), details.get('cache_write_tokens', 0)
    return ((usage['prompt_tokens']-cached-written)*1e-7 + cached*1e-8
            + written*1.25e-7 + usage['completion_tokens']*5e-7) * (100 if model == 'gpt-6-astra' else 1)


@contextlib.contextmanager
def ledger():
    path = Path(os.environ.get('ROBOT_API_LEDGER') or os.environ['ROBOT_LUNA_LEDGER'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with LOCK, path.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        state = json.loads(f.read() or '{"calls": [], "stopped": false}')
        yield state
        f.seek(0)
        f.truncate()
        json.dump(state, f, indent=2)
        f.flush()
        os.fsync(f.fileno())


def complete(messages, max_tokens, api_key, timeout, label, model='gpt-6-luna'):
    openai_api = providers.provider('openai')
    if model == 'gpt-6-astra':
        body = dict(model=model, input=messages, reasoning={'effort':'high'},
                    max_output_tokens=max_tokens, store=False)
        url, cap, input_rate, output_rate = openai_api.url('responses'), 20., 1.25e-5, 5e-5
    elif model == 'gpt-6-luna':
        body = dict(model=model, messages=messages, reasoning_effort='high',
                    max_completion_tokens=max_tokens, stream=False)
        url, cap, input_rate, output_rate = openai_api.chat_completions_url(), 1., 1.25e-7, 5e-7
    else:
        raise SystemExit(f'Unsupported model: {model}')
    cap = min(cap, float(os.environ.get('ROBOT_API_CAP_USD', cap)))
    call_limit = min(94, int(os.environ.get('ROBOT_API_CALL_LIMIT', 94)))
    if cap <= 0 or call_limit <= 0:
        raise SystemExit('API budget and call limit must be positive')
    input_bound = len(json.dumps(messages, ensure_ascii=False).encode()) + 4096
    reservation = input_bound * input_rate + max_tokens * output_rate
    with ledger() as state:
        if state.get('model', model) != model:
            raise SystemExit('Budget ledger belongs to a different model')
        state.update(model=model, cap_usd=cap, endpoint=url,
                     reasoning='high')
        for call in state['calls']:
            if call['status'] == 'completed':
                call['committed_usd'] = usage_cost(call['usage'], model)
        if state['stopped'] or len(state['calls']) >= call_limit:
            raise SystemExit(f'{model} experiment stopped or {call_limit}-call limit reached')
        if sum(c['committed_usd'] for c in state['calls']) + reservation > cap:
            raise SystemExit(f'{model} ${cap} experiment budget would be exceeded')
        index = len(state['calls'])
        state['calls'].append(dict(label=label, status='reserved', committed_usd=reservation,
                                   input_token_bound=input_bound, max_output_tokens=max_tokens))
    request = urllib.request.Request(url,
        data=json.dumps(body).encode(), headers={'Content-Type':'application/json',
        'Authorization':'Bearer '+api_key}, method='POST')
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except (urllib.error.URLError, TimeoutError) as exc:
        with ledger() as state:
            state['calls'][index]['status'] = f'HTTP {exc.code}' if isinstance(exc, urllib.error.HTTPError) else 'network error'
            state['stopped'] = True
        raise SystemExit(f'{model} request failed; stopped without retry (see cost ledger)') from None
    usage = data.get('usage', {})
    if model == 'gpt-6-astra':
        usage = dict(prompt_tokens=usage.get('input_tokens'), completion_tokens=usage.get('output_tokens'),
                     prompt_tokens_details=usage.get('input_tokens_details', {}),
                     completion_tokens_details=usage.get('output_tokens_details', {}))
    if 'prompt_tokens' not in usage or 'completion_tokens' not in usage:
        with ledger() as state:
            state['stopped'] = True
        raise SystemExit('Missing official usage; reservation retained and run stopped')
    try:
        cost = usage_cost(usage, model)
    except (ValueError, TypeError):
        with ledger() as state:
            state['stopped'] = True
        raise SystemExit('Missing billing usage; reservation retained and run stopped') from None
    with ledger() as state:
        state['calls'][index].update(status='completed', committed_usd=cost, usage=usage,
                                    model=data.get('model'), provider=data.get('provider'), request_id=data.get('id'))
    if model == 'gpt-6-astra':
        if data.get('status') != 'completed':
            raise RuntimeError(f"Incomplete Astra output: {data.get('incomplete_details')}")
        text = ''.join(part.get('text','') for item in data.get('output',[]) if item.get('type')=='message'
                       for part in item.get('content',[]) if part.get('type')=='output_text')
        return text, dict(usage, estimated_cost_usd=cost)
    choice = data['choices'][0]
    if choice.get('finish_reason') != 'stop':
        raise RuntimeError(f"Incomplete {model} output: {choice.get('finish_reason')}")
    return choice['message']['content'], dict(usage, estimated_cost_usd=cost)
