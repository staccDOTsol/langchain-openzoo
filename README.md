<a href="https://fullstacc.fun"><img src="https://fullstacc.fun/hero.svg" alt="FullStacc Radio — Night Shift 24/7. Listen live." width="100%"></a>

▶ **[Listen live — FullStacc Radio 24/7](https://fullstacc.fun)** · [Embed the player](https://fullstacc.fun/embed) · [Stream URL](https://fullstacc.fun/stream)

---

# langchain-openzoo

[LangChain](https://python.langchain.com/) integration for [aichat.fyi](https://aichat.fyi), the OpenAI-compatible gateway over the [Qwencoin](https://github.com/staccDOTsol/qwencoin) model fleet. No account and no API key: each free call solves a small SHA-256 proof of work.

OpenZoo (openzoo.fun) is retired. This package now targets aichat.fyi; `ChatOpenZoo` still imports and is the same class as `ChatAichat`.

## Installation

```bash
pip install -U langchain-openzoo
```

## Chat model

```python
from langchain_openzoo import ChatAichat

llm = ChatAichat()                     # model="aichat-auto", https://aichat.fyi/v1
llm.invoke("Sing about zebras")
```

`ChatAichat` is a thin subclass of `ChatOpenAI`. Streaming, tool calling, structured output and async work the same way.

## How calls are paid

| Rail | How | Limit |
| - | - | - |
| Free micro-PoW (default) | No key set. Each call gets `GET /v1/pow-challenge`, solves `sha256("<challenge>:<nonce>")` to the requested leading zero bits, and sends `X-Qwencoin-Work: <challenge>:<nonce>`. Stamps are single use; a 402 carrying a fresh challenge is retried once. | 512 output tokens per call |
| Prepaid key | `HOLOSOL_API_KEY=hs_...` (`https://holosol.xyz/pricing`) or `AICHAT_API_KEY=qwc_...` | up to 4096 tokens, metered |
| Delegation token | `AICHAT_API_KEY=qwd1.<payload>.<sig>` (mint via `POST https://aichat.fyi/v1/delegations`) | budget set by the token |
| Local node | `AICHAT_API_BASE=http://127.0.0.1:8089/v1` with `qwencoin run` | $0, your hardware |

A paid credential skips the PoW. `ChatAichat(free_pow=False)` turns the solver off entirely.

```python
llm = ChatAichat(
    model="staccs/Qwen3.5-9B-Ablit-Qwencoin-GGUF",
    temperature=0.2,
    max_tokens=512,
    # api_key="qwc_...",                     # paid turns
    # base_url="http://127.0.0.1:8089/v1",   # local qwencoin run
)
```

Run a model locally for $0:

```bash
uvx --from git+https://github.com/staccDOTsol/qwencoin qwencoin run staccs/Qwen3.5-9B-Ablit-Qwencoin-GGUF
```

## Models

`aichat-auto` routes to the fastest model with a live worker. The catalog is free to read at [https://aichat.fyi/v1/models](https://aichat.fyi/v1/models); ids look like `staccs/Qwen3.5-9B-Ablit-Qwencoin-GGUF`.

## Environment

| Variable | Meaning |
| - | - |
| `HOLOSOL_API_KEY` | Universal `hs_...` prepaid or free starter trial key (`POST https://holosol.xyz/api/trial-key`), works across `aichat.fyi/v1` and `https://holosol.xyz/s/<key>`. |
| `SOLANA_RPC_URL` | Optional Solana RPC override (defaults to `https://rpc.holosol.xyz`, with auto starter trial-key + graceful `https://api.mainnet-beta.solana.com` fallback). |
| `AICHAT_API_KEY` | `hs_...`, `qwc_...`, or `qwd1....`. Unset means free PoW. |
| `AICHAT_API_BASE` | Base URL, default `https://aichat.fyi/v1`. |
| `OPENZOO_API_KEY`, `OPENZOO_API_BASE`, `OPENZOO_BASE_URL` | Legacy aliases, still read. |

## Upgrading from 0.2

- Default endpoint moved from the `npx openzoo` proxy (`localhost:8402`) to `https://aichat.fyi/v1`.
- Default model is `aichat-auto` (was `z-ai/glm-5.3-flash`, an OpenZoo id).
- `ozk_live_...` OpenZoo subscription keys no longer work; use `qwc_...` or the free PoW.

## Development

```bash
python -m venv venv && source venv/bin/activate
pip install -e . pytest
pytest
```

Tests use a mock gateway; no network calls are made.
