# `pi-host/src/tools/index.ts`

Registry of the tool factories served by gigachad's MCP tool server; a role may list only tools from these.

Process, web, intercom, secret, browser and memory tool modules. Which of them a thread gets is decided by the role's serverTools.gigachad list, enforced as a per-thread grant.

Consumes:
- tool modules of pi-host/src/tools

Provides:
- TOOL_FACTORIES

## Directory

- [`pi-host/src/tools/`](../tools.md)

## Imports

- [`pi-host/src/tools/browser.ts`](browser.ts.md)
- [`pi-host/src/tools/deps.ts`](deps.ts.md)
- [`pi-host/src/tools/intercom.ts`](intercom.ts.md)
- [`pi-host/src/tools/memory.ts`](memory.ts.md)
- [`pi-host/src/tools/plugins.ts`](plugins.ts.md)
- [`pi-host/src/tools/preview.ts`](preview.ts.md)
- [`pi-host/src/tools/process.ts`](process.ts.md)
- [`pi-host/src/tools/secrets.ts`](secrets.ts.md)
- [`pi-host/src/tools/web.ts`](web.ts.md)
- [`pi-host/src/tools/widget.ts`](widget.ts.md)
- [`pi-host/src/tools/workspace.ts`](workspace.ts.md)

## Imported by

- [`pi-host/src/tools/host.ts`](host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TOOL_FACTORIES`](#interface-TOOL_FACTORIES) | constant | ×1 | ×1 |  | `pi-host/src/tools/index.ts:15` |

<a id="interface-TOOL_FACTORIES"></a>

**`TOOL_FACTORIES`** · `pi-host/src/tools/index.ts:15` · constant · ×1 files · ×1 uses

```ts
export const TOOL_FACTORIES: readonly ToolFactory[]
```
