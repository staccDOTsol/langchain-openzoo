"""aichat.fyi chat models (formerly OpenZoo)."""

from typing import Any, Optional

from langchain_core.utils import from_env, secret_from_env
from langchain_openai import ChatOpenAI
from pydantic import Field, SecretStr, model_validator

from langchain_openzoo.pow import AsyncPowClient, PowClient

# aichat.fyi hosted gateway: OpenAI-compatible /v1/chat/completions and
# /v1/models. Free turns pay with a SHA-256 micro-PoW stamp (X-Qwencoin-Work,
# <=512 output tokens); paid turns send a prepaid ``qwc_...`` key, a ``qwd1.``
# delegation token or an L402 credential as the API key.
DEFAULT_API_BASE = "https://aichat.fyi/v1"
# Local ``qwencoin run`` node, $0 and unmetered.
LOCAL_API_BASE = "http://127.0.0.1:8089/v1"
# Placeholder sent when no key is set; the gateway then uses the free PoW rail.
DEFAULT_API_KEY = "sk-aichat-free"
# Router alias: the gateway picks the fastest model with a live worker.
DEFAULT_MODEL = "aichat-auto"


class ChatAichat(ChatOpenAI):
    """aichat.fyi chat model integration.

    aichat.fyi (https://aichat.fyi) is an OpenAI-compatible gateway over the
    Qwencoin model fleet. No account is needed: with no key set, each call
    fetches ``GET /v1/pow-challenge``, solves a small SHA-256 proof of work
    and sends it as ``X-Qwencoin-Work`` (free tier, up to 512 output tokens).

    Setup:
        .. code-block:: bash

            pip install -U langchain-openzoo

        Optional: ``AICHAT_API_KEY`` set to a prepaid ``qwc_...`` key or a
        ``qwd1.`` delegation token for paid turns (up to 4096 tokens), and
        ``AICHAT_API_BASE`` to point at another gateway or a local
        ``qwencoin run`` node (``http://127.0.0.1:8089/v1``).

    Instantiate:
        .. code-block:: python

            from langchain_openzoo import ChatAichat

            llm = ChatAichat()  # model="aichat-auto"

    Invoke:
        .. code-block:: python

            llm.invoke("Sing about zebras")

    The model catalog is free to read at ``https://aichat.fyi/v1/models``;
    ids look like ``staccs/Qwen3.5-9B-Ablit-Qwencoin-GGUF``.
    """

    model_name: str = Field(alias="model", default=DEFAULT_MODEL)
    """Model id, e.g. ``aichat-auto`` or ``staccs/Qwen3.5-9B-Ablit-Qwencoin-GGUF``."""

    openai_api_key: Optional[SecretStr] = Field(
        alias="api_key",
        default_factory=secret_from_env(
            ["AICHAT_API_KEY", "HOLOSOL_API_KEY", "OPENZOO_API_KEY"], default=DEFAULT_API_KEY
        ),
    )
    """API key. Unset means the free PoW rail. Set ``AICHAT_API_KEY`` or
    ``HOLOSOL_API_KEY`` (legacy alias ``OPENZOO_API_KEY``) to an ``hs_...``
    Holosol prepaid/trial key, a ``qwc_...`` key, or a ``qwd1.`` token."""

    openai_api_base: Optional[str] = Field(
        alias="base_url",
        default_factory=from_env(
            ["AICHAT_API_BASE", "OPENZOO_API_BASE", "OPENZOO_BASE_URL"],
            default=DEFAULT_API_BASE,
        ),
    )
    """Base URL. Defaults to ``AICHAT_API_BASE`` (legacy aliases
    ``OPENZOO_API_BASE``, ``OPENZOO_BASE_URL``) or ``https://aichat.fyi/v1``."""

    free_pow: bool = True
    """Solve the gateway's micro-PoW for unpaid calls. Ignored when the key is
    a paid credential or a custom ``http_client`` is passed."""

    @model_validator(mode="before")
    @classmethod
    def _install_pow_clients(cls, values: Any) -> Any:
        if not isinstance(values, dict) or values.get("free_pow") is False:
            return values
        if values.get("http_client") is None:
            values["http_client"] = PowClient()
        if values.get("http_async_client") is None:
            values["http_async_client"] = AsyncPowClient()
        return values

    @property
    def _llm_type(self) -> str:
        """Return type of chat model."""
        return "aichat-chat"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Map constructor arg names to secret env var names."""
        return {"openai_api_key": "AICHAT_API_KEY"}

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """Get the namespace of the langchain object."""
        return ["langchain_openzoo", "chat_models"]


# Back-compat: existing code imports ChatOpenZoo. openzoo.fun is retired, so
# it is now the same aichat.fyi client.
ChatOpenZoo = ChatAichat
