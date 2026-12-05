#!/usr/bin/env python3
"""Fixed harness: prompt -> LLM policy -> PyBullet execution and render -> bounded repair.

    python harness.py --dry-run                       # export task.json + prompt.txt, no API, no simulation
    python harness.py --task pick_and_place     # generate, run, render; one repair on failure
    python harness.py --task-set train --guidance AGENTS.md --run-tag train-v2-r0

Adapted from run_pybullet/llm_variants/deepseek.py plus the new-task wrapper
llm_variants/new/deepseek.py. Bundled task specs are read from
data/robot/examples.json; external datasets may use per-task folders. All tasks share one
runtime (env/). The program_optimization_loop, the leak-free feedback, code normalisation,
caching and output layout are unchanged. Additions: `--task-set`, `--guidance`
(text appended to the prompt under "## Agent notes", the RSI hook), `--run-tag`
(one sub-directory per evaluation) and a `summary.json` per invocation. The endpoint
(base URL and key variable) is the configs/providers.toml entry named by --endpoint
(default deepseek); its variables are read from the environment or an optional
--env-file, and DEEPSEEK_MODEL may name the model. Nothing secret is written to disk.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
ENV = HERE / "env"
sys.path.insert(0, str(ENV))
from prompts import SYSTEM_PROMPT, build_prompt, build_repair_prompt
from task_catalog import TASK_NAMES
from task_support import OUTPUT_ROOT
sys.path.append(str(HERE.parents[2]))
from framework.utils import providers

DEFAULT_ENDPOINT = "deepseek"
LUNA_MODELS = ("gpt-6-luna", "gpt-6-astra")

DATASET = Path(os.environ.get("PYBULLET_ROBOT_DATASET", HERE.parents[2] / "data" / "robot"))
TASK_SETS = {"examples": "examples.json", "eval": "eval_tasks", "train": "train_tasks", "ext": "eval_ext_tasks"}


def load_specs(task_set):
    folder = DATASET / TASK_SETS[task_set]
    if task_set == "examples":
        examples = json.loads(folder.read_text(encoding="utf-8"))
        specs = {name: example["task"] for name, example in examples.items()}
    else:
        specs = {}
        for path in sorted(folder.glob("*/task.json")):
            spec = json.loads(path.read_text(encoding="utf-8"))
            specs[spec["task_name"]] = spec
    if not specs:
        raise SystemExit(f"no tasks in {folder}")
    return {name: specs[name] for name in TASK_NAMES if name in specs} | {n: s for n, s in specs.items() if n not in TASK_NAMES}


def repair_feedback(result):
    error = result.get("error") or ""
    feedback = dict(success=result.get("success", False), execution_error=bool(error))
    if error:
        exception_name = error.rstrip().splitlines()[-1].partition(":")[0]
        if exception_name in {"AttributeError", "TypeError", "KeyError", "IndexError",
                              "NameError", "ValueError", "RuntimeError", "ZeroDivisionError"}:
            feedback["error_type"] = exception_name
        lines = re.findall(r'File "[^"\n]*[/\\]generated\.py", line (\d+),', error)
        if lines:
            feedback["policy_line"] = int(lines[-1])
        if "AttributeError: 'dict' object has no attribute " in error:
            feedback["hint"] = ("Scene entities and their shapes are dictionaries. "
                                "Access fields with brackets, for example entity['position'] "
                                "and shape['color'], not attribute access.")
        elif error.rstrip().endswith("RuntimeError: Simulation step budget exhausted"):
            feedback["hint"] = "The policy exceeded the simulation step budget. Bound its loops and ensure progress."
    return json.dumps(feedback, ensure_ascii=False)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def task_progress(result):
    if not result:
        return 0.0
    if result.get("success"):
        return 1.0

    def closeness(err, scale=0.5):
        return max(0.0, 1.0 - float(err) / scale)
    if "placements" in result:
        parts = [1.0 if x.get("placed") or x.get("inside") else closeness(x["goal_error_xy"]) if "goal_error_xy" in x else 0.0
                 for x in result["placements"]]
        p = sum(parts) / len(parts) if parts else 0.0
    elif "waypoints_total" in result:
        p = (result["waypoints_reached"] - 1) / max(1, result["waypoints_total"] - 1)
        if result.get("collision_frames"):
            p *= 0.5
    elif "paddle_returned" in result:
        p = 0.5 * closeness(result["goal_error_xy"]) + 0.5 * (1.0 if result["paddle_returned"] else 0.0)
    elif "goal_error_xy" in result:
        p = closeness(result["goal_error_xy"])
    elif "beam_contacts_both_pillars" in result:
        c = result["beam_contacts_both_pillars"]
        p = sum(1.0 for x in c if x) / len(c) if c else 0.0
    elif "drawer_opening_m" in result:
        p = min(1.0, max(0.0, result["drawer_opening_m"]) / 0.2)
    else:
        p = 0.0
    if result.get("remaining_grasp_constraints"):
        p *= 0.9
    return round(min(p, 0.99), 4)


def env_config(path):
    config = {}
    if path and path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:]
            key, sep, value = line.partition("=")
            if sep:
                value = value.strip()
                if value[:1] in ("'", '"') and value[-1:] == value[:1]:
                    value = value[1:-1]
                else:
                    value = value.split(" #", 1)[0].rstrip()
                config[key.strip()] = value
    config.update(os.environ)
    return config


def safe_model(model):
    name = re.sub(r"[^a-zA-Z0-9_.-]", "_", model).strip(". ")
    if not name:
        raise ValueError("Invalid model name")
    return name


def request_payload(model, messages, max_tokens, base_url, provider=None, temperature=None):
    payload = dict(model=model, messages=messages, max_tokens=max_tokens, stream=False)
    if temperature is not None:
        payload["temperature"] = float(temperature)
    if "deepseek" in base_url.lower():
        payload["thinking"] = {"type": "disabled"}
    return payload


def complete(messages, args, config):
    if args.model in LUNA_MODELS and providers.same_endpoint(args.base_url, "openai"):
        from official_luna import complete as luna_complete
        return luna_complete(messages, args.max_tokens, config[args.api_key_env], args.api_timeout, args.run_tag, args.model)
    payload = request_payload(args.model, messages, args.max_tokens, args.base_url, args.provider, args.temperature)
    request = urllib.request.Request(args.base_url.rstrip("/")+"/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json",
        "Authorization": "Bearer "+config[args.api_key_env]}, method="POST")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=args.api_timeout) as response:
                data = json.load(response)
            choice = data["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise RuntimeError(f'Incomplete model output: {choice.get("finish_reason")}')
            usage = dict(data.get("usage", {}))
            if data.get("provider"):
                usage["provider"] = data["provider"]
                if args.provider and data["provider"].lower() not in args.provider.lower():
                    raise RuntimeError(f"served by {data['provider']}, not the pinned provider {args.provider}")
            return choice["message"]["content"], usage
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"LLM HTTP {exc.code}; check model, endpoint, key and quota") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise RuntimeError("LLM request timed out or network unavailable") from None
        time.sleep(2 ** attempt)


def extract_code(raw):
    code = raw.strip()
    fenced = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", code, re.S)
    if fenced:
        code = fenced.group(1)
    tree = ast.parse(code)
    if not any(isinstance(n, ast.FunctionDef) and n.name == "solve" for n in tree.body):
        raise ValueError("Expected def solve(ctx)")
    lines = code.splitlines()
    insertion = max((n.end_lineno for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"), default=0)
    lines[insertion:insertion] = ["import math", "import numpy as np", "import pybullet as p"]
    code = "\n".join(lines)+"\n"
    if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "run_generated" for n in ast.walk(tree)):
        code += '\nfrom generated_runtime import run_generated\nif __name__ == "__main__":\n    raise SystemExit(run_generated(__file__, solve))\n'
    compile(code, "generated.py", "exec")
    return code


def execute_policy(code_path, run_dir, name, args):
    env = {k: v for k, v in os.environ.items() if not any(x in k.upper() for x in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
    env["PYTHONPATH"] = str(ENV)
    with (run_dir / "run.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run([sys.executable, str(code_path), "--output-dir", str(run_dir),
            "--width", str(args.width), "--height", str(args.height), "--fps", str(args.fps)],
            cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=args.run_timeout, check=False)
    result_path = run_dir / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    frames = 0
    video = run_dir / f"{name}.mp4"
    if video.exists():
        import imageio.v2 as imageio
        with imageio.get_reader(str(video)) as reader:
            reader.get_data(0)
            frames = reader.count_frames()
    return proc.returncode, result, frames


def program_optimization_loop(name, spec, args, config):
    folder = args.output_root / args.model_dir / args.run_tag / name
    manifest_path = folder / "generation.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    prompt = build_prompt(spec, args.guidance_text)
    options = {key: getattr(args, key) for key in (
        'model', 'provider', 'base_url', 'temperature', 'max_tokens', 'repairs',
        'run_timeout', 'width', 'height', 'fps', 'task_set')}
    digest = hashlib.sha256(json.dumps(dict(spec=spec, prompt=prompt, options=options),
                                       sort_keys=True, allow_nan=False).encode())
    for source in sorted(HERE.glob('*.py')) + sorted(ENV.glob('*.py')):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    fingerprint = digest.hexdigest()
    if not args.force:
        if previous and previous.get('fingerprint') != fingerprint:
            raise ValueError('Cached run fingerprint changed; use a new run tag or --force')
        if not previous and any(path.is_file() for path in (folder / 'generated.py', folder / f'{name}.py')):
            raise ValueError('Existing policy has no cache manifest; use a new run tag or --force')
        if previous and not args.dry_run:
            if previous.get('success'):
                if not all((folder / f).is_file() and (folder / f).stat().st_size
                           for f in ('generated.py', 'result.json', f'{name}.mp4')):
                    raise ValueError('Cached successful run has missing artifacts; use a new run tag or --force')
                print(f'[{name}] cached successful output', flush=True)
                return True
            if len(previous.get('attempts', [])) >= args.repairs + 1:
                print(f'[{name}] cached exhausted repair budget', flush=True)
                return False
    resume = (not args.force and previous and not previous.get('success')
              and 0 < len(previous.get('attempts', [])) < args.repairs + 1)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "task.json", spec)
    (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
    if args.dry_run:
        print(f"[{name}] task.json + prompt.txt exported", flush=True)
        return True
    messages = [dict(role="system", content=SYSTEM_PROMPT), dict(role="user", content=prompt)]
    manifest = dict(model=args.model, provider=args.provider, base_url=args.base_url, temperature=args.temperature,
                    task=name, task_set=args.task_set, run_tag=args.run_tag, fingerprint=fingerprint,
                    guidance_sha256=hashlib.sha256(args.guidance_text.encode()).hexdigest() if args.guidance_text else None,
                    success=False, attempts=[])
    if resume:
        manifest = previous
        for record in manifest['attempts']:
            saved = folder / record['directory']
            if (saved / 'response.txt').exists():
                messages.append(dict(role='assistant', content=(saved / 'response.txt').read_text()))
            result_path = saved / 'result.json'
            result = json.loads(result_path.read_text()) if result_path.exists() else None
            feedback_file = saved / 'feedback.json'
            feedback = (json.dumps(json.loads(feedback_file.read_text()), ensure_ascii=False) if feedback_file.is_file() else
                        record.get('error') or (repair_feedback(result) if result else 'The generated program failed to run.'))
            messages.append(dict(role='user', content=build_repair_prompt(feedback)))
        print(f'[{name}] resuming after {len(manifest["attempts"])} completed attempts', flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    artifacts = ("generated.py", "result.json", f"{name}.mp4", "run.log", "feedback.json")
    for attempt in range(len(manifest['attempts']), args.repairs+1):
        run_dir = folder / "attempts" / f"{stamp}_{attempt+1}"
        run_dir.mkdir(parents=True)
        write_json(run_dir / "task.json", spec)
        (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        record = dict(attempt=attempt+1, directory=str(run_dir.relative_to(folder)))
        manifest["attempts"].append(record)
        try:
            print(f"[{name}] generating attempt {attempt+1}", flush=True)
            raw, usage = complete(messages, args, config)
            record["usage"] = usage
            (run_dir / "response.txt").write_text(raw, encoding="utf-8")
            code = extract_code(raw)
            (run_dir / "generated.py").write_text(code, encoding="utf-8")
            print(f"[{name}] rendering attempt {attempt+1}", flush=True)
            exit_code, result, frames = execute_policy(run_dir / "generated.py", run_dir, name, args)
            record.update(exit_code=exit_code, video_frames=frames)
            ok = exit_code == 0 and result.get("success") is True and frames > 1
            record["success"] = bool(ok)
            record["execution_error"] = bool(result.get("error"))
            feedback = json.loads(repair_feedback(result))
            feedback['success'] = bool(ok)
            if not result:
                feedback.update(execution_error=True, feedback="The generated program failed to run.")
            elif frames <= 1:
                feedback['feedback'] = "No decodable multi-frame video was delivered."
            write_json(run_dir / "feedback.json", feedback)
            for filename in artifacts:
                if (run_dir / filename).exists():
                    shutil.copy2(run_dir / filename, folder / filename)
                elif (folder / filename).exists():
                    (folder / filename).unlink()
            if ok:
                manifest["success"] = True
                write_json(manifest_path, manifest)
                print(f"[{name}] success: {folder}", flush=True)
                return True
        except Exception as exc:
            feedback = f"{type(exc).__name__}: {exc}"
            record["error"] = feedback
            write_json(run_dir / "feedback.json", dict(success=False, execution_error=True, feedback=feedback))
            for filename in artifacts:
                if (run_dir / filename).exists():
                    shutil.copy2(run_dir / filename, folder / filename)
                elif (folder / filename).exists():
                    (folder / filename).unlink()
        write_json(manifest_path, manifest)
        print(f"[{name}] attempt {attempt+1} failed; diagnostics saved", flush=True)
        if attempt < args.repairs:
            if (run_dir / "response.txt").exists():
                messages.append(dict(role="assistant", content=(run_dir / "response.txt").read_text(encoding="utf-8")))
            messages.append(dict(role="user", content=build_repair_prompt(
                feedback if isinstance(feedback, str) else json.dumps(feedback, ensure_ascii=False))))
    return False


def select_tasks(task, task_set):
    specs = load_specs(task_set)
    if task and task != "all":
        names = [t.strip() for t in task.split(",") if t.strip()]
        unknown = [t for t in names if t not in specs]
        if unknown:
            raise SystemExit(f"Unknown task(s) in {task_set}: {', '.join(unknown)}; choose from {', '.join(specs)}")
        specs = {n: specs[n] for n in names}
    return specs


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="all", help="comma-separated task names within --task-set, or 'all'")
    parser.add_argument("--task-set", choices=sorted(TASK_SETS), default="examples", help="examples = bundled demos; other sets require a separate dataset")
    parser.add_argument("--guidance", type=Path, help="text file appended to every prompt under '## Agent notes' (RSI state)")
    parser.add_argument("--run-tag", default="harness", help="sub-directory under <output-root>/<model>/ for this evaluation")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--model")
    parser.add_argument("--model-dir", help="results folder name under --output-root (default: sanitised model id)")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT,
                        help="configs/providers.toml entry supplying the base URL and key variable")
    parser.add_argument("--base-url", help="override the endpoint's base URL")
    parser.add_argument("--provider", help="Provider label for run metadata")
    parser.add_argument("--api-key-env", help="override the endpoint's key variable")
    parser.add_argument("--temperature", type=float, default=None, help="sampling temperature for policy calls (default: provider default)")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--dry-run", action="store_true", help="Export specs and prompts without API or simulation")
    parser.add_argument("--force", action="store_true", help="Regenerate even when outputs exist")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--repairs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=10240)
    parser.add_argument("--api-timeout", type=int, default=180)
    parser.add_argument("--run-timeout", type=int, default=180)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if min(args.jobs, args.max_tokens, args.api_timeout, args.run_timeout, args.width, args.height, args.fps) < 1 or args.repairs < 0:
        parser.error("Counts/timeouts must be positive; repairs must be nonnegative")
    if args.width % 2 or args.height % 2:
        parser.error("MP4 width and height must be even")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_tag):
        parser.error("--run-tag must be a plain directory name")
    args.output_root = args.output_root.resolve()
    args.guidance_text = args.guidance.read_text(encoding="utf-8") if args.guidance else ""
    config = env_config(args.env_file)
    overrides = {"api_key_env": args.api_key_env} if args.api_key_env else {}
    endpoint = providers.credentials({"endpoint": args.endpoint, **overrides}, env=config)
    args.api_key_env = endpoint.key_name()
    args.base_url = args.base_url or endpoint.base_url
    if endpoint.api_key and not config.get(args.api_key_env):
        config[args.api_key_env] = endpoint.api_key
    args.model = args.model or config.get("DEEPSEEK_MODEL", "deepseek-v4.1-flash")
    args.model_dir = args.model_dir or safe_model(args.model)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.model_dir):
        parser.error("--model-dir must be a plain directory name")
    if not args.dry_run and not config.get(args.api_key_env):
        parser.error(f"Missing {args.api_key_env} in the environment" + (f" or {args.env_file}" if args.env_file else ""))
    specs = select_tasks(args.task, args.task_set)
    names = list(specs)
    with ThreadPoolExecutor(max_workers=min(args.jobs, len(names))) as pool:
        outcomes = dict(zip(names, pool.map(lambda name: program_optimization_loop(name, specs[name], args, config), names)))
    root = args.output_root / args.model_dir / args.run_tag
    summary = dict(model=args.model, provider=args.provider, temperature=args.temperature, task_set=args.task_set, run_tag=args.run_tag,
                   dry_run=args.dry_run, repairs=args.repairs,
                   guidance=str(args.guidance) if args.guidance else None, tasks={}, finished=datetime.now(timezone.utc).isoformat())
    for name in names:
        manifest = root / name / "generation.json"
        record = json.loads(manifest.read_text()) if manifest.exists() else {}
        result_path = root / name / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        summary["tasks"][name] = dict(success=bool(outcomes[name]), attempts=len(record.get("attempts", [])),
                                      execution_error=any(a.get("execution_error") or a.get("error") for a in record.get("attempts", [])),
                                      progress=1.0 if outcomes[name] else (task_progress(result) if not args.dry_run else 0.0))
    summary["success_rate"] = sum(t["success"] for t in summary["tasks"].values()) / len(names)
    summary["progress"] = sum(t["progress"] for t in summary["tasks"].values()) / len(names)
    write_json(root / "summary.json", summary)
    print(f"Completed: {sum(outcomes.values())}/{len(names)}; outputs: {root}")
    return 0 if all(outcomes.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
