from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tomllib

from rsi_common import digest


HERE = Path(__file__).resolve().parent


def _absolute(value, base):
    path = Path(value).expanduser()
    return str((base / path).resolve() if not path.is_absolute() else path.resolve())


def load_config(path, run_id=None):
    path = Path(path).expanduser().resolve(strict=True)
    config = tomllib.loads(path.read_text())
    base = path.parent
    required = {"paths", "experiment", "model", "optimization"}
    if not required.issubset(config):
        raise ValueError("config needs paths, experiment, model and optimization tables")
    config["_config_path"] = str(path)
    for name in ("cases", "output_root"):
        config["paths"][name] = _absolute(config["paths"][name], base)
    if config["paths"].get("work"):
        config["paths"]["work"] = _absolute(config["paths"]["work"], base)
    if run_id:
        config["experiment"]["run_id"] = run_id
    model = config["model"].get("id", "").strip()
    run = config["experiment"].get("run_id", "").strip()
    if not model or not run:
        raise ValueError("model.id and experiment.run_id must be nonempty")
    if any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.+-" for ch in run):
        raise ValueError("experiment.run_id is not a safe path component")
    opt = config["optimization"]
    for name in ("rounds", "runs", "harness_rounds", "proposal_tries"):
        if type(opt.get(name)) is not int or opt[name] < 1:
            raise ValueError(f"optimization.{name} must be a positive integer")
    target = opt.get("target", 10.0)
    if type(target) not in (int, float) or not 0 <= target <= 10:
        raise ValueError("optimization.target must be in [0,10]")
    if not config["paths"].get("work"):
        model_dir = model.replace("/", "_")
        config["paths"]["work"] = str(Path(config["paths"]["output_root"]) /
                                              model_dir / "harness-rsi" / run)
    return config


def load_cases(path):
    path = Path(path).resolve(strict=True)
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("cases file must contain a nonempty list")
    result, seen = [], set()
    forbidden = {"--out", "--output-dir", "--output-root", "--run-id", "--rsi-round",
                 "--model", "--rounds", "--max-rounds", "--overwrite", "--resume",
                 "--no-llm", "--agent-state"}
    path_options = {"--task-dir", "--data", "--target-image-path", "--target-video-path",
                    "--init-image-path", "--init-code-path", "--assets-dir",
                    "--description-file", "--mesh"}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each case must be an object")
        row = {"split": "train", **row}
        case_id, mode = row.get("id"), row.get("mode")
        if (not isinstance(case_id, str) or not case_id or case_id in seen
                or mode != "nonrigid"
                or row.get("split") not in {"train", "heldout"}):
            raise ValueError(f"invalid or duplicate case: {case_id!r}")
        args = list(row.get("args", []))
        for i, value in enumerate(args[:-1]):
            if value in path_options:
                args[i + 1] = _absolute(args[i + 1], path.parent)
        if not isinstance(args, list) or not args or not all(isinstance(x, str) for x in args):
            raise ValueError(f"case {case_id}: args must be a nonempty string list")
        if any(value in forbidden for value in args):
            raise ValueError(f"case {case_id}: controller-owned option appears in args")
        for index, value in enumerate(args):
            if value in path_options:
                if index + 1 >= len(args) or not Path(args[index + 1]).expanduser().exists():
                    raise ValueError(f"case {case_id}: unreadable path after {value}")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"case {case_id}: prompt is required for leakage checks")
        seen.add(case_id)
        result.append({**row, "args": args})
    if not any(row["split"] == "train" for row in result):
        raise ValueError("at least one training case is required")
    return result


def implementation_hash():
    value = hashlib.sha256()
    roots = (HERE, HERE.parent / "verifier", HERE.parent / "common")
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            value.update(str(path.relative_to(HERE.parent)).encode())
            value.update(path.read_bytes())
    return value.hexdigest()


def fingerprint(config, cases):
    frozen = {key: value for key, value in config.items() if not key.startswith("_")}
    return digest({"config": frozen, "cases": cases, "implementation": implementation_hash()})
