"""OpenZoo chat models."""

from typing import Optional

from langchain_core.utils import from_env, secret_from_env
from langchain_openai import ChatOpenAI
from pydantic import Field, SecretStr

# The local `npx openzoo` proxy: OpenAI-compatible, pays each call over x402
# from a local burner wallet, ignores the API key. This is the key-free path.
DEFAULT_API_BASE = "http://localhost:8402/v1"
# The hosted gateway answers 402 unless the caller pays x402 or presents an
# OpenZoo subscription key (``ozk_live_...``).
HOSTED_API_BASE = "https://api.openzoo.fun/v1"
DEFAULT_API_KEY = "sk-openzoo"


class ChatOpenZoo(ChatOpenAI):
    """OpenZoo chat model integration.

    OpenZoo (https://openzoo.fun) is pay-per-call, OpenAI-compatible inference.
    The key-free path is the local proxy: ``npx openzoo`` listens on
    ``http://localhost:8402/v1`` and pays for each call over x402 from a local
    burner wallet (fund it with USDC on Solana or Base: ``npx openzoo address``).
    No account, no API key - the proxy ignores the key, so ``sk-openzoo`` is
    sent as a placeholder.

    The hosted gateway ``https://api.openzoo.fun/v1`` answers HTTP 402 unless
    the caller pays x402 or presents an OpenZoo subscription key
    (``ozk_live_...``).

    Setup:
        Install ``langchain-openzoo`` and start the proxy:

        .. code-block:: bash

            pip install -U langchain-openzoo
            npx openzoo

        Optionally set ``OPENZOO_API_BASE`` (alias: ``OPENZOO_BASE_URL``) to
        point at the hosted gateway and ``OPENZOO_API_KEY`` to your
        ``ozk_live_...`` subscription key.

    Instantiate:
        .. code-block:: python

            from langchain_openzoo import ChatOpenZoo

            llm = ChatOpenZoo(model="z-ai/glm-5.3-flash")

    Invoke:
        .. code-block:: python

            llm.invoke("Sing about zebras")

    The model catalog is free to read at ``<base>/models`` (also at
    https://api.openzoo.fun/v1/models) - model ids look like
    ``z-ai/glm-5.3-flash``.
    """

    model_name: str = Field(alias="model", default="z-ai/glm-5.3-flash")
    """Model name to use, e.g. ``z-ai/glm-5.3-flash``."""

    openai_api_key: Optional[SecretStr] = Field(
        alias="api_key",
        default_factory=secret_from_env("OPENZOO_API_KEY", default=DEFAULT_API_KEY),
    )
    """OpenZoo API key. The local proxy ignores it, so it defaults to the
    ``OPENZOO_API_KEY`` environment variable or the placeholder ``sk-openzoo``.
    Set it to an ``ozk_live_...`` subscription key when targeting the hosted
    gateway."""

    openai_api_base: Optional[str] = Field(
        alias="base_url",
        default_factory=from_env(
            ["OPENZOO_API_BASE", "OPENZOO_BASE_URL"], default=DEFAULT_API_BASE
        ),
    )
    """Base URL for API requests. Defaults to the ``OPENZOO_API_BASE``
    environment variable (alias ``OPENZOO_BASE_URL``) or the local
    ``npx openzoo`` proxy ``http://localhost:8402/v1``. Point it at
    ``https://api.openzoo.fun/v1`` only with a subscription key."""

    @property
    def _llm_type(self) -> str:
        """Return type of chat model."""
        return "openzoo-chat"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Map constructor arg names to secret env var names."""
        return {"openai_api_key": "OPENZOO_API_KEY"}

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """Get the namespace of the langchain object."""
        return ["langchain_openzoo", "chat_models"]
