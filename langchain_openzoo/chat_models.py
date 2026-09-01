"""OpenZoo chat models."""

from typing import Optional

from langchain_core.utils import from_env, secret_from_env
from langchain_openai import ChatOpenAI
from pydantic import Field, SecretStr

DEFAULT_API_BASE = "https://api.openzoo.fun/v1"
DEFAULT_API_KEY = "sk-openzoo"


class ChatOpenZoo(ChatOpenAI):
    """OpenZoo chat model integration.

    OpenZoo (https://openzoo.fun) is an OpenAI-compatible inference endpoint
    with no signup: any API key value works (conventionally ``sk-openzoo``)
    and usage is billed per call via x402 or card.

    Setup:
        Install ``langchain-openzoo``:

        .. code-block:: bash

            pip install -U langchain-openzoo

        No API key is required. Optionally set ``OPENZOO_API_KEY`` to any
        value (useful for tagging your calls), and ``OPENZOO_BASE_URL`` to
        route through a local ``npx openzoo`` gateway
        (``http://localhost:8402/v1``).

    Instantiate:
        .. code-block:: python

            from langchain_openzoo import ChatOpenZoo

            llm = ChatOpenZoo(model="z-ai/glm-5.3-flash")

    Invoke:
        .. code-block:: python

            llm.invoke("Sing about zebras")

    The free model catalog lives at https://api.openzoo.fun/v1/models -
    model ids look like ``z-ai/glm-5.3-flash``.
    """

    model_name: str = Field(alias="model", default="z-ai/glm-5.3-flash")
    """Model name to use, e.g. ``z-ai/glm-5.3-flash``."""

    openai_api_key: Optional[SecretStr] = Field(
        alias="api_key",
        default_factory=secret_from_env("OPENZOO_API_KEY", default=DEFAULT_API_KEY),
    )
    """OpenZoo API key. No signup exists so any value works; defaults to the
    ``OPENZOO_API_KEY`` environment variable or ``sk-openzoo``."""

    openai_api_base: Optional[str] = Field(
        alias="base_url",
        default_factory=from_env("OPENZOO_BASE_URL", default=DEFAULT_API_BASE),
    )
    """Base URL for API requests. Defaults to the ``OPENZOO_BASE_URL``
    environment variable or the hosted endpoint ``https://api.openzoo.fun/v1``.
    Point it at ``http://localhost:8402/v1`` to use a local ``npx openzoo``
    gateway."""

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
