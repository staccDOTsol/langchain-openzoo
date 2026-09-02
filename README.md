# langchain-openzoo

[LangChain](https://python.langchain.com/) integration for [OpenZoo](https://openzoo.fun) — pay-per-call, OpenAI-compatible inference. The key-free path is the **local x402-paying proxy**: `npx openzoo` listens on `http://localhost:8402/v1` and pays for each call on chain from a local burner wallet. No account, no API key.

## Installation

```bash
pip install -U langchain-openzoo
npx openzoo            # OpenAI-compatible endpoint on http://localhost:8402/v1
npx openzoo address    # the burner wallet to fund (USDC on Solana or Base)
```

`ChatOpenZoo` defaults to the local proxy. The proxy ignores the API key, so the placeholder `sk-openzoo` is sent when none is configured.

### Hosted gateway

`https://api.openzoo.fun/v1` answers HTTP 402 unless the caller pays x402 (which a plain client cannot do) or presents an OpenZoo subscription key (`ozk_live_...`). If you hold one:

```bash
export OPENZOO_API_BASE=https://api.openzoo.fun/v1   # alias: OPENZOO_BASE_URL
export OPENZOO_API_KEY=ozk_live_...
```

## Chat model

`ChatOpenZoo` is a thin subclass of `ChatOpenAI` pointed at `http://localhost:8402/v1`. Everything `ChatOpenAI` supports (streaming, tool calling, structured output, async) works the same way.

```python
from langchain_openzoo import ChatOpenZoo

llm = ChatOpenZoo(model="z-ai/glm-5.3-flash")
llm.invoke("Sing about zebras")   # the proxy pays for this call from its wallet
```

With parameters:

```python
llm = ChatOpenZoo(
    model="z-ai/glm-5.3-flash",
    temperature=0.2,
    max_tokens=512,
    # base_url="https://api.openzoo.fun/v1",  # hosted gateway - needs a subscription key
    # api_key="ozk_live_...",
)
```

Browse the model catalog (free to read) at `http://localhost:8402/v1/models` or [https://api.openzoo.fun/v1/models](https://api.openzoo.fun/v1/models) — model ids look like `z-ai/glm-5.3-flash`.

## Development

```bash
python -m venv venv && source venv/bin/activate
pip install -e . pytest
pytest
```

The tests only cover instantiation and configuration — no network calls are made.
