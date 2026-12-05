from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit, urlunsplit

sys.path.append(str(Path(__file__).resolve().parents[4]))
from framework.utils import providers


def normalize_url(value):
    parts = urlsplit(value.strip())
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ValueError("API base URL must be an absolute HTTP(S) URL")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("API base URL must not include credentials, query parameters or fragments")
    path = parts.path.rstrip("/")
    if not path.endswith("/v1"):
        path += "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


@dataclass(frozen=True)
class ModelConfig:
    model: str
    provider: str
    key_env: str
    url_env: str
    base_url: str
    api_key: str = field(repr=False)

    def public_info(self):
        return dict(requested_model=self.model, provider=self.provider, key_env=self.key_env,
                    url_env=self.url_env, endpoint_host=urlsplit(self.base_url).hostname)


def resolve_model(model, env=None):
    endpoint = providers.provider_for_model(model, env=os.environ if env is None else env)
    key, url = (endpoint.api_key or "").strip(), (endpoint.base_url or "").strip()
    if not key or not url:
        missing = [name for name, value in ((endpoint.key_name(), key), (endpoint.url_name() or "base_url", url)) if not value]
        raise ValueError(f"{model}: missing {', '.join(missing)}; no cross-provider fallback is allowed")
    return ModelConfig(model, endpoint.name, endpoint.key_name(), endpoint.url_name() or "", normalize_url(url), key)


def safe_error(exc):
    message = str(exc)
    for name, value in os.environ.items():
        if any(token in name.upper() for token in ("KEY", "TOKEN", "SECRET", "PASSWORD")) and value:
            message = message.replace(value, "<REDACTED>")
    return dict(type=type(exc).__name__, status=getattr(exc, "status_code", None),
                code=getattr(exc, "code", None), message=message[:2000])
