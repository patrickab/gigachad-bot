# `genai-host/src/tools/index.ts`

The list of the agent tool modules genai-host's tool server offers, all but the `intercom` tool.

Consumes:
- One factory per tool module

Provides:
- The set of tools the tool host serves by default, to which the host adds `intercom`

Invariants:
- A tool that a role names under the server `gigachad` must come from a module listed here or be `intercom`, otherwise the tool server refuses the grant and a new thread of that role does not start

Facts:
- `intercom` is not listed because its message pool has to be opened and closed, which the tool host does

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/browser.ts`](browser.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/findings.ts`](findings.ts.md)
- [`genai-host/src/tools/memory.ts`](memory.ts.md)
- [`genai-host/src/tools/plot.ts`](plot.ts.md)
- [`genai-host/src/tools/plugins.ts`](plugins.ts.md)
- [`genai-host/src/tools/preview.ts`](preview.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)
- [`genai-host/src/tools/runners.ts`](runners.ts.md)
- [`genai-host/src/tools/schedule.ts`](schedule.ts.md)
- [`genai-host/src/tools/secrets.ts`](secrets.ts.md)
- [`genai-host/src/tools/web.ts`](web.ts.md)
- [`genai-host/src/tools/widget.ts`](widget.ts.md)
- [`genai-host/src/tools/workspace.ts`](workspace.ts.md)
- [`genai-host/src/tools/zettelkasten.ts`](zettelkasten.ts.md)

## Imported by

- [`genai-host/src/tools/host.ts`](host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TOOL_FACTORIES`](#interface-TOOL_FACTORIES) | constant | ×1 | ×1 |  | `genai-host/src/tools/index.ts:20` |

<a id="interface-TOOL_FACTORIES"></a>

**`TOOL_FACTORIES`** · `genai-host/src/tools/index.ts:20` · constant · ×1 files · ×1 uses

```ts
export const TOOL_FACTORIES: readonly ToolFactory[]
```
