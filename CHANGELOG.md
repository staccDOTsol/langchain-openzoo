# Changelog

## 0.3.1 (2026-12-14)

- Backwards-compatible `0.3.x` patch release over `0.3.0`: default Solana RPC helper (`DEFAULT_SOLANA_RPC_URL`) is now `https://rpc.holosol.xyz`, overridable via `SOLANA_RPC_URL` or `HOLOSOL_API_KEY` (`https://holosol.xyz/s/<key>`).
- Added Holosol EVM RPC helper (`https://holosol.xyz/evm/<chain>`) and `HOLOSOL_API_KEY` (`hs_*`) prepaid/trial key pass-through on `ChatAichat` (defaulting to `https://aichat.fyi/v1`).
- Added lazy 1-call `POST https://holosol.xyz/api/trial-key` starter key bootstrap triggered only on runtime `HTTP 402` (never on install or import), with direct cached trial-key routing on Calls 2..50.
- Added process-level sticky public-RPC fallback latch (`15m` TTL): if trial claim fails or returns `HTTP 402` exhausted, subsequent calls route directly to `https://api.mainnet-beta.solana.com` with `0` extra `402` round trips to `https://rpc.holosol.xyz`.

## 0.3.0

- Default AI inference base switched to `https://aichat.fyi/v1` with Qwencoin micro-PoW solver.
