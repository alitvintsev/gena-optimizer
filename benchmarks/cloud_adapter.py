"""Pure-stdlib cloud transport adapters for OpenAI, DeepSeek, and GigaChat APIs.

Bridges two provider-specific schema requirements without adding runtime
dependencies to ``src/gena_optimizer/``:
1. OpenAI and DeepSeek reject bare ``role="tool"`` messages without a matching
   ``tool_call_id`` and preceding ``assistant.tool_calls`` entry (HTTP 400).
   ``normalize_messages_for_openai_tools`` synthesizes deterministic paired IDs
   so multi-turn tool transcripts run cleanly on cloud endpoints.
2. GigaChat requires OAuth2 bearer token refresh (~30 min TTL), optional Russian
   Trusted Root CA bundle, and ``role="function"`` for tool outputs.
"""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from gena_optimizer import OpenAICompatibleModel
from gena_optimizer.errors import ModelError
from gena_optimizer.models import Transport, post_json
from gena_optimizer.tokens import TokenCounter

from .metering import MeteredModel, UsageTransport

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "gigachat": "https://gigachat.devices.sberbank.ru/api/v1",
}

DEFAULT_KEY_ENVS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "gigachat": "GIGACHAT_AUTH_KEY",
    "openai_compat": "OPENAI_API_KEY",
}

GIGACHAT_OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"

# Reference published USD / 1M token tariffs for live metering (off-peak DeepSeek rates).
CLOUD_MODEL_PRICES: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {
        "input_per_million": 0.15,
        "output_per_million": 0.60,
        "cached_input_per_million": 0.075,
    },
    "deepseek-flash": {
        "input_per_million": 0.15,
        "output_per_million": 0.60,
        "cached_input_per_million": 0.003,
    },
    "deepseek-v4-pro": {
        "input_per_million": 0.66,
        "output_per_million": 1.98,
        "cached_input_per_million": 0.022,
    },
}


def normalize_messages_for_openai_tools(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Pair bare ``role='tool'`` messages with synthetic ``assistant.tool_calls`` + IDs."""
    out: list[dict[str, Any]] = []
    call_counter = 0
    idx = 0
    raw = [dict(m) for m in messages]

    while idx < len(raw):
        msg = raw[idx]
        if msg.get("role") != "tool" or msg.get("tool_call_id"):
            out.append(msg)
            idx += 1
            continue

        # Group consecutive bare tool messages so one preceding assistant turn owns all calls.
        tool_group: list[dict[str, Any]] = []
        while (
            idx < len(raw) and raw[idx].get("role") == "tool" and not raw[idx].get("tool_call_id")
        ):
            tool_group.append(raw[idx])
            idx += 1

        synthesized_calls: list[dict[str, Any]] = []
        paired_tools: list[dict[str, Any]] = []
        for tmsg in tool_group:
            call_counter += 1
            cid = f"call_gena_{call_counter:04d}"
            synthesized_calls.append(
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": "tool_output", "arguments": "{}"},
                }
            )
            paired_tools.append({**tmsg, "tool_call_id": cid})

        if out and out[-1].get("role") == "assistant" and not out[-1].get("tool_calls"):
            out[-1] = {**out[-1], "tool_calls": synthesized_calls}
        else:
            out.append({"role": "assistant", "content": None, "tool_calls": synthesized_calls})
        out.extend(paired_tools)
    return out


def normalize_messages_for_gigachat(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Translate ``role='tool'`` turns to GigaChat ``role='function'`` JSON payloads."""
    out: list[dict[str, Any]] = []
    for raw in messages:
        msg = dict(raw)
        if msg.get("role") == "tool":
            content = str(msg.get("content", ""))
            try:
                parsed = json.loads(content)
                payload = (
                    content
                    if isinstance(parsed, dict)
                    else json.dumps({"result": parsed}, ensure_ascii=False)
                )
            except ValueError:
                payload = json.dumps({"result": content}, ensure_ascii=False)
            out.append(
                {
                    "role": "function",
                    "name": str(msg.get("name") or "tool_output"),
                    "content": payload,
                }
            )
        else:
            out.append(msg)
    return out


def _post_json_with_ssl(
    url: str,
    headers: Mapping[str, str],
    body: Mapping[str, Any],
    timeout: float,
    *,
    ssl_context: ssl.SSLContext | None = None,
) -> dict[str, Any]:
    data = json.dumps(dict(body), ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **dict(headers)},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_context) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise ModelError(f"provider HTTP {exc.code}: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ModelError(f"provider transport error: {type(exc).__name__}") from exc
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ModelError("provider returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise ModelError("provider JSON root must be an object")
    return parsed


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, urllib.error.URLError)):
        return True
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in {429, 500, 502, 503, 504}
    if isinstance(exc, ModelError):
        msg = str(exc)
        return any(
            code in msg for code in ("HTTP 429", "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")
        ) or ("transport error" in msg.lower())
    return False


class RetryTransport:
    """Wrap a JSON transport with bounded exponential backoff on HTTP 429 / 5xx."""

    def __init__(
        self,
        transport: Transport,
        *,
        max_retries: int = 4,
        base_delay: float = 1.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be nonnegative")
        self._transport = transport
        self._max_retries = max_retries
        self._base_delay = base_delay
        self._sleep = sleep_fn

    def __call__(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout: float
    ) -> dict[str, Any]:
        for attempt in range(self._max_retries + 1):
            try:
                return self._transport(url, headers, body, timeout)
            except Exception as exc:
                if attempt >= self._max_retries or not _is_retryable_error(exc):
                    raise
                self._sleep(self._base_delay * (2**attempt))
        raise AssertionError("unreachable")  # pragma: no cover


class MessageNormalizingTransport:
    """Normalize wire messages (tool_call_id or GigaChat function role) before POST."""

    def __init__(
        self,
        transport: Transport,
        *,
        normalizer: Callable[[Sequence[Mapping[str, Any]]], list[dict[str, Any]]],
    ) -> None:
        self._transport = transport
        self._normalizer = normalizer

    def __call__(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout: float
    ) -> dict[str, Any]:
        updated = dict(body)
        raw_msgs = updated.get("messages")
        if isinstance(raw_msgs, Sequence) and not isinstance(raw_msgs, (str, bytes)):
            updated["messages"] = self._normalizer(raw_msgs)
        return self._transport(url, headers, updated, timeout)


class GigaChatOAuthTransport:
    """Auto-refreshing OAuth2 transport for Sber GigaChat API (~30 min token TTL)."""

    def __init__(
        self,
        auth_key: str,
        *,
        scope: str = "GIGACHAT_API_PERS",
        oauth_url: str = GIGACHAT_OAUTH_URL,
        ca_bundle: str | Path | None = None,
        refresh_margin_seconds: float = 60.0,
        transport: Transport | None = None,
        token_fetcher: Callable[[float], tuple[str, float]] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not auth_key:
            raise ValueError("GigaChat OAuth requires a non-empty Basic auth_key")
        self._auth_key = auth_key
        self._scope = scope
        self._oauth_url = oauth_url
        self._refresh_margin = refresh_margin_seconds
        self._clock = clock
        self._ssl_ctx = ssl.create_default_context(cafile=str(ca_bundle)) if ca_bundle else None
        self._transport: Transport = transport or (
            lambda url, headers, body, timeout: _post_json_with_ssl(
                url, headers, body, timeout, ssl_context=self._ssl_ctx
            )
        )
        self._token_fetcher = token_fetcher or self._fetch_oauth_token
        self._access_token: str | None = None
        self._expires_at: float = 0.0

    def _fetch_oauth_token(self, timeout: float) -> tuple[str, float]:
        form = urllib.parse.urlencode({"scope": self._scope}).encode("utf-8")
        req = urllib.request.Request(
            self._oauth_url,
            data=form,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
                "RqUID": str(uuid.uuid4()),
                "Authorization": f"Basic {self._auth_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=self._ssl_ctx) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise ModelError(f"GigaChat OAuth failed: {type(exc).__name__}") from exc
        token = payload.get("access_token")
        expires_ms = payload.get("expires_at")
        if not isinstance(token, str) or not token:
            raise ModelError("GigaChat OAuth response missing access_token")
        expires_at = (
            float(expires_ms) / 1000.0
            if isinstance(expires_ms, (int, float))
            else self._clock() + 1800.0
        )
        return token, expires_at

    def _ensure_token(self, timeout: float) -> str:
        now = self._clock()
        if self._access_token is None or now >= (self._expires_at - self._refresh_margin):
            self._access_token, self._expires_at = self._token_fetcher(timeout)
        return self._access_token

    def __call__(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout: float
    ) -> dict[str, Any]:
        token = self._ensure_token(timeout)
        auth_headers = {**dict(headers), "Authorization": f"Bearer {token}"}
        return self._transport(url, auth_headers, body, timeout)


def build_cloud_model(
    provider: str,
    model_name: str,
    *,
    counter: TokenCounter,
    stages: tuple[str, ...] = ("downstream",),
    base_url: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    ca_bundle: str | Path | None = None,
    gigachat_scope: str | None = None,
    timeout: float = 120.0,
    max_retries: int = 4,
    prices: dict[str, float] | None = None,
    base_transport: Transport | None = None,
) -> MeteredModel:
    """Build a metered cloud ChatModel with tool-schema compatibility and retry backoff."""
    if provider not in {"openai", "deepseek", "gigachat", "openai_compat"}:
        raise ValueError(f"unsupported cloud provider: {provider!r}")

    env_name = api_key_env or DEFAULT_KEY_ENVS[provider]
    resolved_key = api_key if api_key is not None else os.environ.get(env_name, "")
    if not resolved_key:
        raise ValueError(f"missing API credential: set {env_name} or pass api_key")

    resolved_url = base_url or DEFAULT_BASE_URLS.get(provider)
    if not resolved_url:
        raise ValueError("openai_compat requires an explicit base_url")

    if provider == "gigachat":
        resolved_ca = ca_bundle or os.environ.get("GIGACHAT_CA_BUNDLE")
        resolved_scope = gigachat_scope or os.environ.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
        core_transport: Transport = GigaChatOAuthTransport(
            resolved_key,
            scope=resolved_scope,
            ca_bundle=resolved_ca,
            transport=base_transport,
        )
        normalized_transport: Transport = MessageNormalizingTransport(
            RetryTransport(core_transport, max_retries=max_retries),
            normalizer=normalize_messages_for_gigachat,
        )
        wire_key = "gigachat-oauth-managed"
    else:
        raw_transport: Transport = base_transport or post_json
        normalized_transport = MessageNormalizingTransport(
            RetryTransport(raw_transport, max_retries=max_retries),
            normalizer=normalize_messages_for_openai_tools,
        )
        wire_key = resolved_key

    usage_transport = UsageTransport("openai", transport=normalized_transport)
    chat_model = OpenAICompatibleModel(
        model=model_name,
        api_key=wire_key,
        base_url=resolved_url,
        timeout=timeout,
        transport=usage_transport,
    )
    resolved_prices = prices if prices is not None else CLOUD_MODEL_PRICES.get(model_name)
    return MeteredModel(
        chat_model,
        name=model_name,
        counter=counter,
        prices=resolved_prices,
        transport=usage_transport,
        stages=stages,
    )
