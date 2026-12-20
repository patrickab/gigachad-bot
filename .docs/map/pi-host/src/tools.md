# `pi-host/src/tools`

?

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                  | Description |
| ------------------------------------- | --- |
| [`backend.ts`](tools/backend.ts.md)   | pi-host's side of the backend's secrets and UI-only parts (contract gigachad-tool-server, "Backend internal API for… |
| [`childEnv.ts`](tools/childEnv.ts.md) | The environment a tool process or pi-host's `pi --version` inherits: an allowlist over pi-host's own environment. |
| [`deps.ts`](tools/deps.ts.md)         | The seam of gigachad's MCP tool server (contract gigachad-tool-server, "Seam types"): what every tool module… |
| [`host.ts`](tools/host.ts.md)         | pi-host's tool server: one harness-bridge kit server named `gigachad` for pi-host's lifetime, serving the tools of… |
| [`index.ts`](tools/index.ts.md)       | The registry of gigachad's tool modules (contract gigachad-tool-server): every `ToolFactory` listed here serves its… |
| [`intercom.ts`](tools/intercom.ts.md) | The `intercom` tool of gigachad's MCP tool server (contract gigachad-tool-server): sessions of any harness message each… |
| [`process.ts`](tools/process.ts.md)   | The `terminal` tool of gigachad's MCP tool server (contract gigachad-tool-server): long-running and interactive… |
| [`secrets.ts`](tools/secrets.ts.md)   | The `request_secret` and `list_secrets` tools of gigachad's MCP tool server (contract gigachad-tool-server), over… |
| [`web.ts`](tools/web.ts.md)           | The `web_search` and `web_fetch` tools of gigachad's MCP tool server (contract gigachad-tool-server), ported from the… |

## Imports from

- [`pi-host/src/`](../src.md)
- [`pi-host/src/engine/`](engine.md)

## Imported by

- [`pi-host/src/`](../src.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolHost`](tools/host.ts.md#interface-ToolHost) | type | ×1 | ×2 |  | `pi-host/src/tools/host.ts:54-59` |
| [`childEnv`](tools/childEnv.ts.md#interface-childEnv) | function | ×1 | ×1 | The allowlisted environment a child gets. Pi's own update check is off. | `pi-host/src/tools/childEnv.ts:40-49` |
| [`startToolHost`](tools/host.ts.md#interface-startToolHost) | function | ×1 | ×1 |  | `pi-host/src/tools/host.ts:61-102` |

**`ToolHost`** · `pi-host/src/tools/host.ts:54-59` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

**`childEnv`** · `pi-host/src/tools/childEnv.ts:40-49` · function · ×1 files · ×1 uses

```ts
export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

The allowlisted environment a child gets. Pi's own update check is off.

**`startToolHost`** · `pi-host/src/tools/host.ts:61-102` · function · ×1 files · ×1 uses

```ts
export async function startToolHost({
  engine,
  backendToken,
  backendUrl,
  factories = TOOL_FACTORIES,
  port = Number(process.env.GIGACHAD_TOOLS_PORT || DEFAULT_TOOLS_PORT),
  statePath = `${toolsStateDir}/tool-server.json`,
  fixedToken = process.env.GIGACHAD_TOOLS_TOKEN,
  rolesDirectory = ROLES_DIRECTORY,
}: ToolHostOptions): Promise<ToolHost>
```
