# `pi-extensions/README.md`

Guide to the repository's Pi extensions, mainly how to connect terminal Pi to gigachad's tool server.

Provides:
- The environment variables and the `~/.pi/agent/mcp.json` entry terminal Pi needs for the tool server

Facts:
- In the tool server's `mcp.json` entry Pi expands variables in the headers, not in the URL: another tool server port must be written into `mcp.json` by hand
- Without the wake extension loaded the session variable is unset and Pi reports the `gigachad` server as failed
- Terminal Pi uses the fixed token of role `supervisor`

## Directory

- [`pi-extensions/`](../pi-extensions.md)
