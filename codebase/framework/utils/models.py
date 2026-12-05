from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import yaml
except Exception:
    yaml = None

from framework.utils import providers

DEFAULT_PROVIDER = "openai"
DEFAULT_API_BASE = providers.load_registry()["providers"][DEFAULT_PROVIDER].get("base_url", "")
EXTRA_CONFIG_PATHS = ((Path(os.environ["PIPELINE_SECRETS_FILE"]).expanduser(),)
                      if os.getenv("PIPELINE_SECRETS_FILE") else ())


@dataclass(frozen=True)
class ApiConfig:
    api_key: str | None
    api_base: str
    model: str
    provider: str = DEFAULT_PROVIDER
    api_key_env: str = providers.provider(DEFAULT_PROVIDER, env={}).key_name()


def load_api_config(
    config_path: str | Path | None,
    model: str | None,
    *,
    default_model: str,
    model_env_vars: Iterable[str] = (),
    model_config_keys: Iterable[str] = (),
    provider: str | None = None,
) -> ApiConfig:
    values: dict[str, Any] = {}
    for path in _candidate_config_paths(config_path):
        for key, value in _load_config_file(path).items():
            if key not in values or values[key] in (None, ""):
                values[key] = value

    name = provider or _find_value(values, ("endpoint",)) or DEFAULT_PROVIDER
    endpoint = providers.provider(name)
    api_key = (
        _first_env(endpoint.api_key_env)
        or _find_value(values, (*endpoint.api_key_env, "api_key"))
        or endpoint.api_key
    )
    api_base = (
        _first_env(endpoint.base_url_env)
        or _find_value(values, (*endpoint.base_url_env, "base_url", "api_base"))
        or endpoint.base_url
    )
    if not api_base:
        raise ValueError(f"{name}: no base URL; set {endpoint.url_name() or 'base_url'} or configs/providers.toml")
    resolved_model = model or _resolve_model(values, model_env_vars, model_config_keys) or default_model
    if not resolved_model:
        raise ValueError("Select an explicitly approved model via --model or the step-specific environment variable.")
    return ApiConfig(api_key=api_key, api_base=str(api_base), model=str(resolved_model),
                     provider=name, api_key_env=endpoint.key_name())


def _first_env(names: Iterable[str]) -> str | None:
    for name in names:
        if os.getenv(name):
            return os.getenv(name)
    return None


def _resolve_model(
    values: dict[str, Any], model_env_vars: Iterable[str], model_config_keys: Iterable[str]
) -> str | None:
    found = _first_env(model_env_vars)
    return found or _find_value(values, tuple(model_config_keys))


def _candidate_config_paths(config_path: str | Path | None) -> list[Path]:
    paths: list[Path] = []
    if config_path:
        paths.append(Path(config_path))
    paths.extend(EXTRA_CONFIG_PATHS)

    seen: set[Path] = set()
    result: list[Path] = []
    for path in paths:
        path = path.expanduser()
        if path not in seen and path.exists():
            seen.add(path)
            result.append(path)
    return result


def _load_config_file(path: Path) -> dict[str, Any]:
    try:
        if path.suffix == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        if path.suffix in {".yaml", ".yml"} and yaml is not None:
            return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if path.suffix == ".toml":
            return tomllib.loads(path.read_text(encoding="utf-8"))
        return _load_env_file(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read API config {path}: {exc}") from exc


def _load_env_file(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        data[key.strip().removeprefix("export ").strip()] = value.strip().strip('"').strip("'")
    return data


def _find_value(data: Any, names: tuple[str, ...]) -> Any:
    if isinstance(data, dict):
        for key, value in data.items():
            if str(key) in names and value not in (None, ""):
                return value
        for value in data.values():
            found = _find_value(value, names)
            if found not in (None, ""):
                return found
    elif isinstance(data, list):
        for item in data:
            found = _find_value(item, names)
            if found not in (None, ""):
                return found
    return None
