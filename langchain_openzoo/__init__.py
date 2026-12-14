"""LangChain integration for aichat.fyi (formerly OpenZoo) and Holosol SuperRPC."""

from langchain_openzoo.chat_models import ChatAichat, ChatOpenZoo
from langchain_openzoo.holosol import (
    DEFAULT_AI_API_BASE,
    DEFAULT_EVM_RPC_TEMPLATE,
    DEFAULT_SOLANA_RPC_URL,
    FALLBACK_SOLANA_RPC_URL,
    HOLOSOL_TRIAL_KEY_URL,
    build_holosol_session_url,
    claim_holosol_trial_key,
    get_holosol_api_key,
    get_holosol_evm_rpc_url,
    resolve_solana_rpc_url,
    solana_rpc_call,
)

__version__ = "0.3.1"

__all__ = [
    "ChatAichat",
    "ChatOpenZoo",
    "__version__",
    "DEFAULT_SOLANA_RPC_URL",
    "FALLBACK_SOLANA_RPC_URL",
    "DEFAULT_EVM_RPC_TEMPLATE",
    "DEFAULT_AI_API_BASE",
    "HOLOSOL_TRIAL_KEY_URL",
    "get_holosol_api_key",
    "build_holosol_session_url",
    "get_holosol_evm_rpc_url",
    "claim_holosol_trial_key",
    "resolve_solana_rpc_url",
    "solana_rpc_call",
]
