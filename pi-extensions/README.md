# pi-extensions

Pi extensions of this repository. A role loads the ones it lists into its Pi threads (`roles/*.role.md`, `harness.pi-bare.extensions`).

## Terminal Pi and gigachad's tool server

Terminal Pi reaches gigachad's MCP tool server (`terminal`, `web_search`, `web_fetch`, `intercom`, `request_secret`, `list_secrets`) with the fixed token of role `supervisor`.

**Environment of terminal Pi**
- `GIGACHAD_TOOLS_TOKEN`: the same value as in genai-host's environment
- `GIGACHAD_TOOLS_PORT`: only when genai-host's differs from `development.tools` in `deploy/addresses.json` (8320)

**`~/.pi/agent/mcp.json`** (installed through `~/.os`)

```json
{
  "mcpServers": {
    "gigachad": {
      "url": "http://127.0.0.1:8320/mcp",
      "headers": {
        "Authorization": "Bearer ${GIGACHAD_TOOLS_TOKEN}",
        "Harness-Bridge-Session": "${GIGACHAD_TOOLS_SESSION}"
      }
    }
  }
}
```

- Pi expands `${NAME}` in `headers` only, not in `url`: with another `GIGACHAD_TOOLS_PORT`, write that port into `url`
- `GIGACHAD_TOOLS_SESSION` is set by `tool-server-wake.ts` to the current Pi session id at every session start, before `builtin:mcp` connects; Pi reconnects MCP servers per session, so `/new` and `/resume` send the new id
- Without `tool-server-wake.ts` loaded the variable is unset and Pi reports the `gigachad` server as failed

**`tool-server-wake.ts`** (install it as a user extension of terminal Pi: a link in `~/.pi/agent/extensions/`, not a copy, because it reads `deploy/addresses.json` of this checkout)
- Follows the server's event stream of its session: a wake line (a process exited, an intercom message) starts a turn as a follow-up message; a UI-only part (e.g. a process's last lines) shows as a transcript entry the model never sees
- Replaces the waking of `~/.pi/agent/extensions/agent-proc.ts` (its follow-up messages and its tail entry): once the `terminal` tool is used instead of `agent_terminal`, that extension can go
