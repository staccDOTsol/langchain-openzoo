"""aichat.fyi free-tier micro-PoW (x402-qwork).

The hosted gateway serves ``POST /v1/chat/completions`` for free when the
request carries ``X-Qwencoin-Work: <challenge>:<nonce>``, where the challenge
comes from ``GET /v1/pow-challenge`` and ``sha256(f"{challenge}:{nonce}")`` has
at least ``bits`` leading zero bits. Each stamp is single use, so a fresh one is
solved per call. Free turns are capped at 512 output tokens by the gateway.

Paid callers skip all of this: a prepaid ``qwc_...`` key, a ``qwd1.`` delegation
token or an ``L402 ...`` credential is sent as the API key and the gateway bills
it instead.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from typing import Any, Optional

from openai import DefaultAsyncHttpxClient, DefaultHttpxClient

# openai builds its clients on httpx, or on the httpx2 fork in newer releases.
# Use whichever module its client class comes from so Request/Response match.
httpx: Any = importlib.import_module(DefaultHttpxClient.__bases__[0].__module__.split(".")[0])

POW_HEADER = "X-Qwencoin-Work"
PAID_PREFIXES = ("hs_", "qwc_", "qwd1.", "l402 ", "lsat ", "l402-elysium ")
MAX_BITS = 28


def leading_zero_bits(digest: bytes) -> int:
    bits = 0
    for b in digest:
        if b == 0:
            bits += 8
            continue
        bits += 8 - b.bit_length()
        break
    return bits


def solve_pow_stamp(challenge: str, bits: int, *, max_iters: int = 50_000_000) -> str:
    """Return ``"<challenge>:<nonce>"`` whose sha256 has ``bits`` leading zero bits."""
    bits = int(bits)
    if bits < 0 or bits > MAX_BITS:
        raise ValueError(f"refusing PoW difficulty of {bits} bits")
    prefix = challenge.encode("utf-8") + b":"
    for nonce in range(max_iters):
        if leading_zero_bits(hashlib.sha256(prefix + str(nonce).encode("ascii")).digest()) >= bits:
            return f"{challenge}:{nonce}"
    raise RuntimeError(f"no {bits}-bit PoW stamp within {max_iters} iterations")


def _is_chat_post(request: httpx.Request) -> bool:
    return request.method == "POST" and request.url.path.rstrip("/").endswith(
        "/chat/completions"
    )


def _needs_pow(request: httpx.Request) -> bool:
    if not _is_chat_post(request) or POW_HEADER in request.headers:
        return False
    auth = request.headers.get("Authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else auth.strip()
    low = token.lower()
    return not (low.startswith(PAID_PREFIXES) or auth.lower().startswith(PAID_PREFIXES))


def _challenge_url(request: httpx.Request) -> httpx.URL:
    path = request.url.path.rstrip("/")
    path = path[: -len("/chat/completions")] + "/pow-challenge"
    return request.url.copy_with(path=path, query=None)


def _parse_challenge(data: Any) -> Optional[tuple[str, int]]:
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("pow_challenge"), dict):
        data = data["pow_challenge"]
    ch, bits = data.get("challenge"), data.get("bits")
    if isinstance(ch, str) and ch and isinstance(bits, int):
        return ch, bits
    return None


def _challenge_from_402(body: bytes) -> Optional[tuple[str, int]]:
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        found = _parse_challenge(data["error"])
        if found:
            return found
    return _parse_challenge(data)


def _replay_402(resp: httpx.Response, body: bytes, request: httpx.Request) -> httpx.Response:
    headers = {
        k: v
        for k, v in resp.headers.items()
        if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")
    }
    return httpx.Response(402, headers=headers, content=body, request=request)


def _with_stamp(request: httpx.Request, stamp: str) -> httpx.Request:
    headers = request.headers.copy()
    headers[POW_HEADER] = stamp
    return httpx.Request(
        request.method,
        request.url,
        headers=headers,
        content=request.content,
        extensions=request.extensions,
    )


class PowClient(DefaultHttpxClient):
    """Sync httpx client that stamps free-tier chat calls with a fresh micro-PoW.

    Overriding ``send`` (not the transport) keeps env proxies and mounts working.
    """

    def _fetch_challenge(self, request: httpx.Request) -> Optional[tuple[str, int]]:
        try:
            resp = super().send(
                httpx.Request("GET", _challenge_url(request), headers={"Accept": "application/json"})
            )
        except httpx.HTTPError:
            return None
        try:
            if resp.status_code != 200:
                return None
            return _parse_challenge(resp.json())
        except ValueError:
            return None
        finally:
            resp.close()

    def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:  # type: ignore[override]
        if not _needs_pow(request):
            return super().send(request, **kwargs)
        request.read()
        found = self._fetch_challenge(request)
        stamped = _with_stamp(request, solve_pow_stamp(*found)) if found else request
        resp = super().send(stamped, **kwargs)
        if resp.status_code != 402:
            return resp
        # Expired or raced stamp: the 402 body carries a fresh challenge. Retry once.
        body = resp.read()
        retry = _challenge_from_402(body)
        resp.close()
        if not retry:
            return _replay_402(resp, body, request)
        return super().send(_with_stamp(request, solve_pow_stamp(*retry)), **kwargs)


class AsyncPowClient(DefaultAsyncHttpxClient):
    """Async twin of :class:`PowClient`."""

    async def _fetch_challenge(self, request: httpx.Request) -> Optional[tuple[str, int]]:
        try:
            resp = await super().send(
                httpx.Request("GET", _challenge_url(request), headers={"Accept": "application/json"})
            )
        except httpx.HTTPError:
            return None
        try:
            if resp.status_code != 200:
                return None
            return _parse_challenge(resp.json())
        except ValueError:
            return None
        finally:
            await resp.aclose()

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:  # type: ignore[override]
        if not _needs_pow(request):
            return await super().send(request, **kwargs)
        await request.aread()
        found = await self._fetch_challenge(request)
        stamped = _with_stamp(request, solve_pow_stamp(*found)) if found else request
        resp = await super().send(stamped, **kwargs)
        if resp.status_code != 402:
            return resp
        body = await resp.aread()
        retry = _challenge_from_402(body)
        await resp.aclose()
        if not retry:
            return _replay_402(resp, body, request)
        return await super().send(_with_stamp(request, solve_pow_stamp(*retry)), **kwargs)
