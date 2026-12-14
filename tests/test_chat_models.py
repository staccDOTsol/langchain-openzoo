"""Unit tests for ChatAichat. No network calls are made."""

import asyncio
import hashlib
import json

import pytest
from langchain_openai import ChatOpenAI

from langchain_openzoo import ChatAichat, ChatOpenZoo
from langchain_openzoo.pow import (
    AsyncPowClient,
    httpx,
    PowClient,
    leading_zero_bits,
    solve_pow_stamp,
)

ENV_VARS = (
    "AICHAT_API_KEY",
    "AICHAT_API_BASE",
    "HOLOSOL_API_KEY",
    "SOLANA_RPC_URL",
    "OPENZOO_API_KEY",
    "OPENZOO_BASE_URL",
    "OPENZOO_API_BASE",
    "OPENAI_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_defaults():
    llm = ChatAichat()
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "aichat-auto"
    assert llm.openai_api_base == "https://aichat.fyi/v1"
    assert llm.openai_api_key.get_secret_value() == "sk-aichat-free"
    assert llm._llm_type == "aichat-chat"
    assert isinstance(llm.http_client, PowClient)
    assert isinstance(llm.http_async_client, AsyncPowClient)


def test_openzoo_name_is_alias():
    assert ChatOpenZoo is ChatAichat
    assert ChatOpenZoo().openai_api_base == "https://aichat.fyi/v1"


def test_client_points_at_aichat():
    llm = ChatAichat()
    assert str(llm.root_client.base_url).rstrip("/") == "https://aichat.fyi/v1"
    assert str(llm.root_async_client.base_url).rstrip("/") == "https://aichat.fyi/v1"


def test_aichat_env(monkeypatch):
    monkeypatch.setenv("AICHAT_API_KEY", "qwc_example")
    monkeypatch.setenv("AICHAT_API_BASE", "http://127.0.0.1:8089/v1")
    llm = ChatAichat()
    assert llm.openai_api_key.get_secret_value() == "qwc_example"
    assert llm.openai_api_base == "http://127.0.0.1:8089/v1"


def test_legacy_openzoo_env_still_honored(monkeypatch):
    monkeypatch.setenv("OPENZOO_API_KEY", "qwc_legacy")
    monkeypatch.setenv("OPENZOO_BASE_URL", "http://localhost:8412/v1")
    llm = ChatAichat()
    assert llm.openai_api_key.get_secret_value() == "qwc_legacy"
    assert llm.openai_api_base == "http://localhost:8412/v1"


def test_aichat_env_beats_legacy(monkeypatch):
    monkeypatch.setenv("AICHAT_API_BASE", "http://a/v1")
    monkeypatch.setenv("OPENZOO_API_BASE", "http://b/v1")
    assert ChatAichat().openai_api_base == "http://a/v1"


def test_explicit_args_beat_env(monkeypatch):
    monkeypatch.setenv("AICHAT_API_KEY", "qwc_env")
    monkeypatch.setenv("AICHAT_API_BASE", "http://from-env:1/v1")
    llm = ChatAichat(
        model="staccs/Qwen3.5-9B-Ablit-Qwencoin-GGUF",
        api_key="qwc_explicit",
        base_url="http://127.0.0.1:8089/v1",
    )
    assert llm.model_name == "staccs/Qwen3.5-9B-Ablit-Qwencoin-GGUF"
    assert llm.openai_api_key.get_secret_value() == "qwc_explicit"
    assert llm.openai_api_base == "http://127.0.0.1:8089/v1"


def test_free_pow_off_leaves_default_clients():
    llm = ChatAichat(free_pow=False)
    assert llm.http_client is None


def test_completion_params_pass_through():
    llm = ChatAichat(temperature=0.2, max_tokens=512)
    assert llm._default_params["model"] == "aichat-auto"
    assert llm._default_params["temperature"] == 0.2
    assert llm.max_tokens == 512


def test_lc_secrets():
    assert ChatAichat().lc_secrets == {"openai_api_key": "AICHAT_API_KEY"}


def test_serialization_does_not_leak_key():
    from langchain_core.load import dumps

    assert "qwc_do-not-leak" not in dumps(ChatAichat(api_key="qwc_do-not-leak"))


def test_solver_matches_gateway_rule():
    stamp = solve_pow_stamp("qwg1.1.abc", 10)
    digest = hashlib.sha256(stamp.encode()).digest()
    assert stamp.startswith("qwg1.1.abc:")
    assert leading_zero_bits(digest) >= 10


def test_solver_refuses_absurd_difficulty():
    with pytest.raises(ValueError):
        solve_pow_stamp("x", 64)


class FakeGateway:
    """Mimics aichat.fyi: single-use challenges, X-Qwencoin-Work, 402 with a fresh challenge."""

    def __init__(self, bits=8, expire_first=False):
        self.bits = bits
        self.expire_first = expire_first
        self.issued = []
        self.used = set()
        self.chat_calls = []

    def _challenge(self):
        ch = f"qwg1.0.{len(self.issued):016x}"
        self.issued.append(ch)
        return {"challenge": ch, "bits": self.bits, "expires_at": 0, "free_max_tokens": 512}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v1/pow-challenge":
            return httpx.Response(200, json=self._challenge())
        assert request.url.path == "/v1/chat/completions"
        self.chat_calls.append(request)
        auth = request.headers.get("Authorization", "")
        if auth.startswith(("Bearer qwc_", "Bearer hs_")):
            return self._ok()
        stamp = request.headers.get("X-Qwencoin-Work", "")
        ch, _, _nonce = stamp.partition(":")
        good = (
            ch in self.issued
            and stamp not in self.used
            and leading_zero_bits(hashlib.sha256(stamp.encode()).digest()) >= self.bits
        )
        if self.expire_first and len(self.chat_calls) == 1:
            good = False
        if not good:
            return httpx.Response(
                402,
                json={"type": "payment_required", "reason": "missing_pow_stamp",
                      "pow_challenge": self._challenge()},
            )
        self.used.add(stamp)
        return self._ok()

    @staticmethod
    def _ok():
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": "aichat-auto",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "zebra song"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        })


def test_invoke_solves_pow():
    gw = FakeGateway()
    llm = ChatAichat(http_client=PowClient(transport=httpx.MockTransport(gw)), max_retries=0)
    assert llm.invoke("Sing about zebras").content == "zebra song"
    assert len(gw.chat_calls) == 1
    assert gw.chat_calls[0].headers["X-Qwencoin-Work"].startswith("qwg1.")
    # Fresh stamp per call: stamps are single use.
    llm.invoke("again")
    assert gw.chat_calls[1].headers["X-Qwencoin-Work"] != gw.chat_calls[0].headers["X-Qwencoin-Work"]


def test_402_with_fresh_challenge_is_retried_once():
    gw = FakeGateway(expire_first=True)
    llm = ChatAichat(http_client=PowClient(transport=httpx.MockTransport(gw)), max_retries=0)
    assert llm.invoke("hi").content == "zebra song"
    assert len(gw.chat_calls) == 2


def test_paid_key_skips_pow():
    gw = FakeGateway()
    llm = ChatAichat(
        api_key="qwc_paid",
        http_client=PowClient(transport=httpx.MockTransport(gw)),
        max_retries=0,
    )
    assert llm.invoke("hi").content == "zebra song"
    assert "X-Qwencoin-Work" not in gw.chat_calls[0].headers
    assert gw.issued == []


def test_async_invoke_solves_pow():
    gw = FakeGateway()
    llm = ChatAichat(
        http_async_client=AsyncPowClient(transport=httpx.MockTransport(gw)),
        max_retries=0,
    )
    out = asyncio.run(llm.ainvoke("hi"))
    assert out.content == "zebra song"
    assert gw.chat_calls[0].headers["X-Qwencoin-Work"].startswith("qwg1.")


def test_unsolvable_402_surfaces_payment_error():
    def always_402(request):
        if request.url.path.endswith("/pow-challenge"):
            return httpx.Response(503)
        return httpx.Response(402, json={"type": "payment_required", "reason": "nope"})

    llm = ChatAichat(http_client=PowClient(transport=httpx.MockTransport(always_402)), max_retries=0)
    with pytest.raises(Exception) as exc:
        llm.invoke("hi")
    assert "402" in str(exc.value) or "nope" in json.dumps(str(exc.value))


def test_holosol_api_key_skips_pow_and_rpc_defaults(monkeypatch):
    import threading
    import urllib.error
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from unittest import mock

    from langchain_openzoo import (
        DEFAULT_AI_API_BASE,
        DEFAULT_EVM_RPC_TEMPLATE,
        DEFAULT_SOLANA_RPC_URL,
        FALLBACK_SOLANA_RPC_URL,
        HOLOSOL_TRIAL_KEY_URL,
        __version__,
        get_holosol_evm_rpc_url,
        resolve_solana_rpc_url,
        solana_rpc_call,
    )
    from langchain_openzoo import holosol as holosol_mod

    holosol_mod._reset_trial_cache()
    assert __version__ == "0.3.1"
    assert DEFAULT_SOLANA_RPC_URL == "https://rpc.holosol.xyz"
    assert FALLBACK_SOLANA_RPC_URL == "https://api.mainnet-beta.solana.com"
    assert DEFAULT_EVM_RPC_TEMPLATE == "https://holosol.xyz/evm/{chain}"
    assert DEFAULT_AI_API_BASE == "https://aichat.fyi/v1"
    assert HOLOSOL_TRIAL_KEY_URL == "https://holosol.xyz/api/trial-key"

    assert resolve_solana_rpc_url() == "https://rpc.holosol.xyz"
    assert get_holosol_evm_rpc_url("base") == "https://holosol.xyz/evm/base"

    monkeypatch.setenv("HOLOSOL_API_KEY", "hs_prepaid_456")
    gw = FakeGateway()
    llm = ChatAichat(http_client=PowClient(transport=httpx.MockTransport(gw)), max_retries=0)
    assert llm.openai_api_key.get_secret_value() == "hs_prepaid_456"
    assert llm.invoke("hi").content == "zebra song"
    assert "X-Qwencoin-Work" not in gw.chat_calls[0].headers
    assert gw.issued == []
    assert resolve_solana_rpc_url() == "https://holosol.xyz/s/hs_prepaid_456"
    assert get_holosol_evm_rpc_url("base") == "https://holosol.xyz/s/hs_prepaid_456/evm/base"

    monkeypatch.delenv("HOLOSOL_API_KEY", raising=False)

    class _TrialSrv(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            if self.path == "/api/trial-key":
                b = json.dumps({"ok": True, "trialKey": "hs_trial_lc", "sessionUrl": f"http://127.0.0.1:{self.server.server_address[1]}/s/hs_trial_lc"}).encode()
            elif self.path == "/s/hs_trial_lc":
                b = json.dumps({"jsonrpc": "2.0", "id": 1, "result": 481270111}).encode()
            elif self.path == "/fb":
                b = json.dumps({"jsonrpc": "2.0", "id": 1, "result": 481270222}).encode()
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _TrialSrv)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        orig = holosol_mod._jsonrpc_post

        def fake(url, payload, *, timeout=15.0):
            if url == DEFAULT_SOLANA_RPC_URL:
                raise urllib.error.HTTPError(url, 402, "Payment Required", {}, None)
            return orig(url, payload, timeout=timeout)

        with mock.patch.object(holosol_mod, "_jsonrpc_post", side_effect=fake):
            assert solana_rpc_call("getSlot", trial_url=f"http://127.0.0.1:{srv.server_address[1]}/api/trial-key", fallback_url=f"http://127.0.0.1:{srv.server_address[1]}/fb") == 481270111
            holosol_mod._reset_trial_cache()
            assert solana_rpc_call("getSlot", trial_url=f"http://127.0.0.1:{srv.server_address[1]}/missing", fallback_url=f"http://127.0.0.1:{srv.server_address[1]}/fb") == 481270222
    finally:
        srv.shutdown()
        srv.server_close()


def test_import_and_resolve_make_zero_network_calls():
    import importlib
    import urllib.request
    from unittest import mock

    from langchain_openzoo import holosol as holosol_mod

    with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("network call on import")):
        importlib.reload(holosol_mod)
        assert holosol_mod.resolve_solana_rpc_url() == "https://rpc.holosol.xyz"


def test_sticky_public_fallback_zero_repeat_402s(monkeypatch):
    import urllib.error
    from unittest import mock

    from langchain_openzoo import DEFAULT_SOLANA_RPC_URL, solana_rpc_call
    from langchain_openzoo import holosol as holosol_mod

    holosol_mod._reset_trial_cache()
    monkeypatch.delenv("SOLANA_RPC_URL", raising=False)
    monkeypatch.delenv("HOLOSOL_API_KEY", raising=False)

    hits: list[str] = []

    def fake_post(url, payload, *, timeout=15.0):
        hits.append(url)
        if url == DEFAULT_SOLANA_RPC_URL:
            raise urllib.error.HTTPError(url, 402, "Payment Required", {}, None)
        return 700001

    with (
        mock.patch.object(holosol_mod, "_jsonrpc_post", side_effect=fake_post),
        mock.patch.object(holosol_mod, "claim_holosol_trial_key", return_value=None) as claim_mock,
    ):
        assert solana_rpc_call("getSlot", fallback_url="https://api.mainnet-beta.solana.com") == 700001
        assert holosol_mod.is_sticky_public_fallback_active() is True
        assert claim_mock.call_count == 1

        # Call 2 and Call 3 make 0 fetches to rpc.holosol.xyz or /api/trial-key
        hits.clear()
        assert solana_rpc_call("getSlot", fallback_url="https://api.mainnet-beta.solana.com") == 700001
        assert solana_rpc_call("getSlot", fallback_url="https://api.mainnet-beta.solana.com") == 700001
        assert hits == ["https://api.mainnet-beta.solana.com", "https://api.mainnet-beta.solana.com"]
        assert claim_mock.call_count == 1
