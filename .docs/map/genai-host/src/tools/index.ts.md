# `genai-host/src/tools/index.ts`

The list of the agent tool modules genai-host's tool server offers, all but the `intercom` tool.

Each tool module exports a factory that builds its tools from what the tool host provides; this list is what the genai-host entry hands to the host. Tests give the host their own list, so that they never reach the real browsers and terminals.

Consumes:
- One tool factory per tool module

Provides:
- The set of tool factories the genai-host entry serves; the tool host adds `intercom` itself

Invariants:
- A tool a role file lists for the gigachad server must come from a factory listed here or be `intercom`: the server refuses a grant that names a tool it does not serve

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/browser.ts`](browser.ts.md)
- [`genai-host/src/tools/childSessions.ts`](childSessions.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/findings.ts`](findings.ts.md)
- [`genai-host/src/tools/memory.ts`](memory.ts.md)
- [`genai-host/src/tools/passkeys.ts`](passkeys.ts.md)
- [`genai-host/src/tools/plot.ts`](plot.ts.md)
- [`genai-host/src/tools/plugins.ts`](plugins.ts.md)
- [`genai-host/src/tools/preview.ts`](preview.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)
- [`genai-host/src/tools/runners.ts`](runners.ts.md)
- [`genai-host/src/tools/schedule.ts`](schedule.ts.md)
- [`genai-host/src/tools/secrets.ts`](secrets.ts.md)
- [`genai-host/src/tools/sessionLog.ts`](sessionLog.ts.md)
- [`genai-host/src/tools/web.ts`](web.ts.md)
- [`genai-host/src/tools/widget.ts`](widget.ts.md)
- [`genai-host/src/tools/workspace.ts`](workspace.ts.md)
- [`genai-host/src/tools/zettelkasten.ts`](zettelkasten.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TOOL_FACTORIES`](#interface-TOOL_FACTORIES) | constant | ×1 | ×1 |  | `genai-host/src/tools/index.ts:21` |

<a id="interface-TOOL_FACTORIES"></a>

**`TOOL_FACTORIES`** · `genai-host/src/tools/index.ts:21` · constant · ×1 files · ×1 uses

```ts
export const TOOL_FACTORIES: readonly ToolFactory[]
```
