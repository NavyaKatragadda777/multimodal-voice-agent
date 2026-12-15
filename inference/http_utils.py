"""Shared HTTP policy for provider adapters: client construction, retries for
rate limits and transient failures, error classification and health probes.

Retries happen **only before the first byte of a response** has been consumed, so
a partially streamed reply is never duplicated. They are bounded by a small
latency budget, because a voice turn that waits seconds for a retry is already
lost. ``Retry-After`` is honoured when it fits the budget.
"""
from __future__ import annotations

import asyncio
import email.utils
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator, Optional

import httpx

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    """Base class: ``status`` is the HTTP status (if any); ``retry_after`` in seconds."""

    def __init__(self, msg: str, status: Optional[int] = None, retry_after: Optional[float] = None):
        super().__init__(msg)
        self.status = status
        self.retry_after = retry_after


class RateLimitError(ProviderError):
    pass


class MalformedResponseError(ProviderError):
    pass


@dataclass
class RetryPolicy:
    max_retries: int = 1
    budget_s: float = 1.5  # never retry if the retry would end after this much time
    base_backoff_s: float = 0.15

    def delay(self, attempt: int, retry_after: Optional[float]) -> float:
        return retry_after if retry_after is not None else self.base_backoff_s * (2 ** attempt)


def parse_retry_after(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            dt = email.utils.parsedate_to_datetime(value)
            return max(0.0, dt.timestamp() - time.time())
        except Exception:
            return None


def make_client(timeout_s: float, connect_s: float = 5.0, headers: Optional[dict] = None,
                max_connections: int = 16) -> httpx.AsyncClient:
    """Pooled client with keep-alive. ``timeout_s`` bounds each read, including the
    wait for the first streamed token; ``connect_s`` bounds TCP/TLS setup."""
    return httpx.AsyncClient(
        headers=headers or {},
        timeout=httpx.Timeout(timeout_s, connect=connect_s, pool=connect_s),
        limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=8,
                            keepalive_expiry=120))


def classify_http_error(label: str, exc: Exception) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, httpx.TimeoutException):
        return ProviderError(f"{label}: timeout ({type(exc).__name__})")
    if isinstance(exc, httpx.ConnectError):
        return ProviderError(f"{label}: cannot connect ({exc})")
    return ProviderError(f"{label}: {exc}")


async def _error_from_response(label: str, resp: httpx.Response) -> ProviderError:
    try:
        body = (await resp.aread())[:300]
    except Exception:
        body = b""
    ra = parse_retry_after(resp.headers.get("retry-after"))
    cls = RateLimitError if resp.status_code == 429 else ProviderError
    return cls(f"{label}: HTTP {resp.status_code}: {body!r}", resp.status_code, ra)


@asynccontextmanager
async def open_stream(client: httpx.AsyncClient, method: str, url: str, label: str,
                      policy: RetryPolicy, **kw) -> AsyncIterator[httpx.Response]:
    """Open a streaming request with pre-first-byte retries; yields a 200 response."""
    t0 = time.perf_counter()
    attempt = 0
    while True:
        try:
            req = client.build_request(method, url, **kw)
            resp = await client.send(req, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            err: ProviderError = classify_http_error(label, exc)  # retryable: nothing was sent
            resp = None
        except httpx.HTTPError as exc:  # e.g. read timeout waiting for headers: budget spent
            raise classify_http_error(label, exc) from exc
        else:
            if resp.status_code == 200:
                break
            err = await _error_from_response(label, resp)
            await resp.aclose()
            if resp.status_code not in RETRY_STATUS:
                raise err
        wait = policy.delay(attempt, err.retry_after)
        if attempt >= policy.max_retries or time.perf_counter() - t0 + wait > policy.budget_s:
            raise err
        log.warning("%s; retry %d in %.0f ms", err, attempt + 1, wait * 1000)
        await asyncio.sleep(wait)
        attempt += 1
    try:
        yield resp
    finally:
        await resp.aclose()


async def request_json(client: httpx.AsyncClient, method: str, url: str, label: str,
                       policy: RetryPolicy, **kw) -> dict:
    """Non-streaming JSON request with the same retry policy; validates the body is JSON."""
    async with open_stream(client, method, url, label, policy, **kw) as resp:
        raw = await resp.aread()
    try:
        import json
        data = json.loads(raw)
    except ValueError as exc:
        raise MalformedResponseError(f"{label}: response is not JSON: {raw[:120]!r}") from exc
    if not isinstance(data, dict):
        raise MalformedResponseError(f"{label}: unexpected JSON type {type(data).__name__}")
    return data


async def probe(client: httpx.AsyncClient, url: str, timeout_s: float = 3.0) -> tuple[bool, float, str]:
    """GET ``url``; returns (ok, latency_ms, detail)."""
    t0 = time.perf_counter()
    try:
        r = await client.get(url, timeout=timeout_s)
        ms = (time.perf_counter() - t0) * 1000
        return r.status_code < 400, ms, f"HTTP {r.status_code}"
    except Exception as exc:
        return False, (time.perf_counter() - t0) * 1000, f"{type(exc).__name__}: {exc}"[:160]
