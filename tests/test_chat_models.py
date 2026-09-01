"""Unit tests for ChatOpenZoo. No network calls are made."""

import pytest
from langchain_openai import ChatOpenAI

from langchain_openzoo import ChatOpenZoo


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("OPENZOO_API_KEY", raising=False)
    monkeypatch.delenv("OPENZOO_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_defaults():
    llm = ChatOpenZoo()
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "z-ai/glm-5.3-flash"
    assert llm.openai_api_base == "https://api.openzoo.fun/v1"
    assert llm.openai_api_key.get_secret_value() == "sk-openzoo"
    assert llm._llm_type == "openzoo-chat"


def test_client_configured_with_openzoo_base_url():
    llm = ChatOpenZoo(model="z-ai/glm-5.3-flash")
    assert str(llm.root_client.base_url).rstrip("/") == "https://api.openzoo.fun/v1"
    assert llm.root_client.api_key == "sk-openzoo"
    assert str(llm.root_async_client.base_url).rstrip("/") == (
        "https://api.openzoo.fun/v1"
    )


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("OPENZOO_API_KEY", "sk-my-tag")
    monkeypatch.setenv("OPENZOO_BASE_URL", "http://localhost:8402/v1")
    llm = ChatOpenZoo()
    assert llm.openai_api_key.get_secret_value() == "sk-my-tag"
    assert llm.openai_api_base == "http://localhost:8402/v1"
    assert str(llm.root_client.base_url).rstrip("/") == "http://localhost:8402/v1"


def test_explicit_args_beat_env(monkeypatch):
    monkeypatch.setenv("OPENZOO_API_KEY", "sk-from-env")
    monkeypatch.setenv("OPENZOO_BASE_URL", "http://from-env:1/v1")
    llm = ChatOpenZoo(
        model="qwen/qwen3.8-flash",
        api_key="sk-explicit",
        base_url="http://localhost:8402/v1",
    )
    assert llm.model_name == "qwen/qwen3.8-flash"
    assert llm.openai_api_key.get_secret_value() == "sk-explicit"
    assert llm.openai_api_base == "http://localhost:8402/v1"


def test_completion_params_pass_through():
    llm = ChatOpenZoo(model="z-ai/glm-5.3-flash", temperature=0.2, max_tokens=512)
    params = llm._default_params
    assert params["model"] == "z-ai/glm-5.3-flash"
    assert params["temperature"] == 0.2
    assert llm.max_tokens == 512


def test_lc_secrets_points_at_openzoo_env_var():
    llm = ChatOpenZoo()
    assert llm.lc_secrets == {"openai_api_key": "OPENZOO_API_KEY"}


def test_serialization_does_not_leak_key():
    from langchain_core.load import dumps

    llm = ChatOpenZoo(api_key="sk-do-not-leak")
    assert "sk-do-not-leak" not in dumps(llm)
