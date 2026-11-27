# PEXXORAA Multi-Model Gateway

A local FastAPI gateway that exposes an Anthropic Messages-compatible endpoint to Claude Desktop and translates requests to NVIDIA's OpenAI-compatible chat-completions API.

## Runtime architecture

Claude Desktop (3P custom gateway) -> `http://127.0.0.1:4001/v1/messages` -> FastAPI (`gateway.py`) -> NVIDIA API -> Anthropic-compatible response/SSE stream.

Current model routes are defined in `gateway.py` (`MODEL_ALIASES`). Nemotron, MiniMax, and Kimi K3.1 Pro are routed through NVIDIA's OpenAI-compatible API endpoint. The Kimi picker entry uses the valid Claude-compatible ID `claude-haiku-4-5`, displayed as **Kimi K3.1 Pro** in Claude Desktop. NVIDIA account entitlement for this model must be confirmed with a live request; catalog/API-reference availability does not guarantee that every API key is authorized.

A separate Node.js MCP server lives in `integrations/nemotron-mcp/`. Claude Desktop launches it as an MCP tool provider (`ask_nemotron`); it is distinct from the Python inference gateway and reads its private `.env` from that integration directory.

## Project layout

- `gateway.py` — active FastAPI application and model routing.
- `.env` — private Python gateway credentials; never commit or share.
- `.venv/` — active Python virtual environment used by systemd.
- `requirements.txt` — installed Python dependency snapshot.
- `integrations/nemotron-mcp/` — Claude MCP server, Node package files and private `.env`.
- `deploy/systemd/` — project-managed copy of the active systemd unit.
- `backups/python/` — historical gateway revisions; not loaded at runtime.
- `logs/` — archived local gateway log.

## Runtime locations intentionally outside the project

- Active systemd unit: `/etc/systemd/system/pexxoraa-nemotron-gateway.service` (managed copy in `deploy/systemd/`).
- Claude Desktop profile and model picker: `~/.config/Claude-3p/`.

These are application/OS-owned runtime configuration locations. Their live files must remain there; project documentation and managed copies belong here.

## Service operations

```bash
systemctl status pexxoraa-nemotron-gateway.service
systemctl restart pexxoraa-nemotron-gateway.service
journalctl -u pexxoraa-nemotron-gateway.service -f
curl -fsS http://127.0.0.1:4001/health
```

The service runs as `prem-macharla`, with working directory at this project root, using `.venv/bin/python -m uvicorn gateway:app --host 127.0.0.1 --port 4001` and `.env` as its environment file.

## Claude Desktop integration

The active custom 3P profile points to `http://127.0.0.1:4001`. Its model picker maps Anthropic-compatible picker IDs to labels; the gateway maps those IDs to upstream provider model IDs. Claude Desktop's live configuration remains in `~/.config/Claude-3p/` and should not be committed.

After changing the MCP server path in Claude's configuration, fully restart Claude Desktop so it launches the consolidated server path.

## Security

Never commit `.env`, API keys, gateway keys, Claude profile data, cookies, tokens, or logs containing sensitive request content. Do not expose port 4001 to the public internet without authentication, TLS, and an explicit network security design.
