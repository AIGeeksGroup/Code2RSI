from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import tomllib
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs/providers.toml"
LOCAL = ROOT / "configs/providers.local.toml"
_cache: dict[tuple[Path, Path], dict] = {}


def _names(value) -> tuple[str, ...]:
    if value in (None, ""):
        return ()
    return (value,) if isinstance(value, str) else tuple(value)


def _read(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open("rb") as stream:
        return tomllib.load(stream)


def load_registry(path: Path | None = None, local: Path | None = None) -> dict:
    key = (Path(path or REGISTRY), Path(local or LOCAL))
    if key not in _cache:
        registry, override = _read(key[0]), _read(key[1])
        if not isinstance(registry.get("providers"), dict) or not registry["providers"]:
            raise ValueError(f"{key[0]} must define a [providers.<name>] table")
        for name, table in override.get("providers", {}).items():
            registry["providers"][name] = {**registry["providers"].get(name, {}), **table}
        registry.setdefault("model_prefixes", {}).update(override.get("model_prefixes", {}))
        _cache[key] = registry
    return _cache[key]


@dataclass(frozen=True)
class Endpoint:
    name: str
    base_url: str | None
    api_key: str | None = field(default=None, repr=False)
    api_key_env: tuple[str, ...] = ()
    base_url_env: tuple[str, ...] = ()

    def key_name(self) -> str:
        return self.api_key_env[0] if self.api_key_env else f"providers.{self.name}.api_key"

    def url_name(self) -> str | None:
        return self.base_url_env[0] if self.base_url_env else None

    def url(self, suffix: str) -> str:
        if not self.base_url:
            raise RuntimeError(f"{self.name}: no base URL; set {self.url_name() or 'base_url'}")
        return self.base_url.rstrip("/") + "/" + suffix.lstrip("/")

    def chat_completions_url(self) -> str:
        return self.url("chat/completions")

    def require(self) -> "Endpoint":
        missing = [name for name, value in ((self.url_name() or "base_url", self.base_url),
                                            (self.key_name(), self.api_key)) if not value]
        if missing:
            raise RuntimeError(f"{self.name}: set {', '.join(missing)} (see configs/providers.toml)")
        return self

    def public(self) -> dict:
        return {"endpoint": self.name, "base_url": self.base_url,
                "api_key_env": self.key_name(), "base_url_env": self.url_name()}


def _first(env, names):
    return next((env[name] for name in names if env.get(name)), None)


def _build(name: str, table: dict, env) -> Endpoint:
    key_envs, url_envs = _names(table.get("api_key_env")), _names(table.get("base_url_env"))
    return Endpoint(name=name,
                    base_url=_first(env, url_envs) or table.get("base_url") or None,
                    api_key=_first(env, key_envs) or table.get("api_key") or None,
                    api_key_env=key_envs, base_url_env=url_envs)


def provider(name: str, *, env=None, registry: dict | None = None) -> Endpoint:
    registry = registry or load_registry()
    if name not in registry["providers"]:
        known = ", ".join(sorted(registry["providers"]))
        raise ValueError(f"unknown endpoint {name!r}; known: {known}. Add it to configs/providers.toml")
    return _build(name, registry["providers"][name], os.environ if env is None else env)


def credentials(section: dict, default: str | None = None, *, env=None) -> Endpoint:
    name = section.get("endpoint") or default
    if name:
        provider(name)
        table = dict(load_registry()["providers"][name])
    else:
        table = {}
    for key in ("api_key_env", "base_url_env", "base_url", "api_key"):
        if section.get(key):
            table[key] = section[key]
    if not _names(table.get("api_key_env")) and not table.get("api_key"):
        raise ValueError('config table needs endpoint = "<name>" (configs/providers.toml) or api_key_env')
    return _build(name or "custom", table, os.environ if env is None else env)


def provider_for_model(model: str, *, env=None, registry: dict | None = None) -> Endpoint:
    registry = registry or load_registry()
    prefixes = registry.get("model_prefixes", {})
    lowered = model.lower()
    matches = [p for p in prefixes if p != "default" and lowered.startswith(p.lower())]
    name = prefixes[max(matches, key=len)] if matches else prefixes.get("default", "openai")
    return provider(name, env=env, registry=registry)


def same_endpoint(url: str | None, name: str) -> bool:
    target = provider(name).base_url
    if not url or not target:
        return False
    a, b = urlsplit(url.strip()), urlsplit(target)
    return (a.scheme, a.netloc.lower(), a.path.rstrip("/")) == (b.scheme, b.netloc.lower(), b.path.rstrip("/"))
