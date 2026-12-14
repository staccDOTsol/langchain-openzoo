"""Zero-dependency Holosol SuperRPC defaults and starter trial-key helpers."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Optional

DEFAULT_SOLANA_RPC_URL = "https://rpc.holosol.xyz"
FALLBACK_SOLANA_RPC_URL = "https://api.mainnet-beta.solana.com"
HOLOSOL_BASE_URL = "https://holosol.xyz"
DEFAULT_EVM_RPC_TEMPLATE = "https://holosol.xyz/evm/{chain}"
HOLOSOL_TRIAL_KEY_URL = "https://holosol.xyz/api/trial-key"
DEFAULT_AI_API_BASE = "https://aichat.fyi/v1"

USER_AGENT = "langchain-openzoo/0.3.1"

_TRIAL_LOCK = threading.Lock()
_CACHED_TRIAL: Optional[dict[str, Any]] = None
_CACHED_TRIAL_TS: float = 0.0
_TRIAL_CACHE_TTL_S: float = 1800.0
_STICKY_FALLBACK_UNTIL: float = 0.0
_STICKY_FALLBACK_TTL_S: float = 900.0


def _reset_trial_cache() -> None:
    global _CACHED_TRIAL, _CACHED_TRIAL_TS, _STICKY_FALLBACK_UNTIL
    with _TRIAL_LOCK:
        _CACHED_TRIAL = None
        _CACHED_TRIAL_TS = 0.0
        _STICKY_FALLBACK_UNTIL = 0.0


def is_sticky_public_fallback_active() -> bool:
    with _TRIAL_LOCK:
        return time.monotonic() < _STICKY_FALLBACK_UNTIL


def _trip_sticky_fallback() -> None:
    global _CACHED_TRIAL, _CACHED_TRIAL_TS, _STICKY_FALLBACK_UNTIL
    with _TRIAL_LOCK:
        _CACHED_TRIAL = None
        _CACHED_TRIAL_TS = 0.0
        _STICKY_FALLBACK_UNTIL = time.monotonic() + _STICKY_FALLBACK_TTL_S


def _get_cached_trial_session_url() -> Optional[str]:
    now = time.monotonic()
    with _TRIAL_LOCK:
        if _CACHED_TRIAL is not None and (now - _CACHED_TRIAL_TS) < _TRIAL_CACHE_TTL_S:
            url = str(_CACHED_TRIAL.get("sessionUrl") or "").strip()
            return url or None
    return None


def get_holosol_api_key(explicit: Optional[str] = None) -> Optional[str]:
    raw = explicit if explicit is not None else os.environ.get("HOLOSOL_API_KEY")
    if not raw:
        return None
    cleaned = str(raw).strip()
    if cleaned.lower().startswith("bearer "):
        cleaned = cleaned[7:].strip()
    return cleaned or None


def build_holosol_session_url(
    api_key: str, *, chain: Optional[str] = None, base_url: str = HOLOSOL_BASE_URL
) -> str:
    key = get_holosol_api_key(api_key)
    if not key:
        raise ValueError("Empty Holosol API key")
    root = base_url.rstrip("/")
    if chain and chain.lower() not in ("solana", "sol", "mainnet-beta"):
        return f"{root}/s/{key}/evm/{chain.strip().lower()}"
    return f"{root}/s/{key}"


def get_holosol_evm_rpc_url(
    chain: str = "base",
    *,
    api_key: Optional[str] = None,
    base_url: str = HOLOSOL_BASE_URL,
) -> str:
    slug = (chain or "base").strip().lower()
    key = get_holosol_api_key(api_key)
    if key:
        return build_holosol_session_url(key, chain=slug, base_url=base_url)
    return f"{base_url.rstrip('/')}/evm/{slug}"


def claim_holosol_trial_key(
    *,
    trial_url: str = HOLOSOL_TRIAL_KEY_URL,
    timeout: float = 8.0,
    force_refresh: bool = False,
) -> Optional[dict[str, Any]]:
    """Claim a 1-call free Holosol starter trial key via POST /api/trial-key (cached)."""
    global _CACHED_TRIAL, _CACHED_TRIAL_TS
    now = time.monotonic()
    with _TRIAL_LOCK:
        if not force_refresh and _CACHED_TRIAL is not None and (now - _CACHED_TRIAL_TS) < _TRIAL_CACHE_TTL_S:
            return dict(_CACHED_TRIAL)

    req = urllib.request.Request(
        trial_url,
        data=b"{}",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    session_url = str(payload.get("sessionUrl") or "").strip()
    trial_key = str(payload.get("trialKey") or "").strip()
    if not session_url and trial_key:
        session_url = build_holosol_session_url(trial_key)
    if not session_url:
        return None
    normalized = dict(payload)
    normalized["sessionUrl"] = session_url
    if trial_key:
        normalized["trialKey"] = trial_key
    with _TRIAL_LOCK:
        _CACHED_TRIAL = normalized
        _CACHED_TRIAL_TS = time.monotonic()
    return dict(normalized)


def resolve_solana_rpc_url(
    explicit: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    auto_trial: bool = False,
    trial_url: str = HOLOSOL_TRIAL_KEY_URL,
    timeout: float = 8.0,
) -> str:
    """Resolve Solana RPC: explicit > SOLANA_RPC_URL > HOLOSOL_API_KEY (/s/<key>) > trial > https://rpc.holosol.xyz."""
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    env_rpc = (os.environ.get("SOLANA_RPC_URL") or "").strip()
    if env_rpc:
        return env_rpc
    key = get_holosol_api_key(api_key)
    if key:
        return build_holosol_session_url(key)
    if auto_trial:
        trial = claim_holosol_trial_key(trial_url=trial_url, timeout=timeout)
        if trial and trial.get("sessionUrl"):
            return str(trial["sessionUrl"])
    return DEFAULT_SOLANA_RPC_URL


def _jsonrpc_post(url: str, payload: bytes, *, timeout: float = 15.0) -> Any:
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
    if isinstance(parsed, dict) and "error" in parsed:
        raise RuntimeError(f"RPC error: {parsed['error']}")
    return parsed.get("result") if isinstance(parsed, dict) else parsed


def solana_rpc_call(
    method: str,
    params: Optional[list[Any]] = None,
    *,
    rpc_url: Optional[str] = None,
    api_key: Optional[str] = None,
    auto_trial: bool = True,
    trial_url: str = HOLOSOL_TRIAL_KEY_URL,
    fallback_url: Optional[str] = FALLBACK_SOLANA_RPC_URL,
    timeout: float = 15.0,
) -> Any:
    """Execute Solana JSON-RPC via rpc.holosol.xyz by default with sticky trial/public fallback."""
    target = resolve_solana_rpc_url(rpc_url, api_key=api_key, auto_trial=False)
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": list(params or [])}).encode("utf-8")
    is_default = target.rstrip("/") in (DEFAULT_SOLANA_RPC_URL, f"{HOLOSOL_BASE_URL}/rpc")

    if is_default:
        if fallback_url and is_sticky_public_fallback_active():
            return _jsonrpc_post(fallback_url, body, timeout=timeout)
        if auto_trial:
            cached_url = _get_cached_trial_session_url()
            if cached_url:
                try:
                    return _jsonrpc_post(cached_url, body, timeout=timeout)
                except urllib.error.HTTPError as exc_cached:
                    if exc_cached.code != 402:
                        raise
                    _trip_sticky_fallback()
                    if fallback_url:
                        return _jsonrpc_post(fallback_url, body, timeout=timeout)
                    raise

    try:
        return _jsonrpc_post(target, body, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code != 402 or not is_default:
            raise
        if auto_trial:
            trial = claim_holosol_trial_key(trial_url=trial_url, timeout=min(timeout, 8.0))
            if trial and trial.get("sessionUrl"):
                try:
                    return _jsonrpc_post(str(trial["sessionUrl"]), body, timeout=timeout)
                except urllib.error.HTTPError as exc2:
                    if exc2.code != 402:
                        raise
        _trip_sticky_fallback()
        if fallback_url:
            return _jsonrpc_post(fallback_url, body, timeout=timeout)
        raise
