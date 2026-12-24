# `genai-host/src/tools/memory.ts`

The user-memory MCP tools (tree, read, remember, edit) as a thin adapter over memory-store.

One host-wide user memory (default ~/.pi/memory_store or MEMORY_STORE_ROOT), not per project; every change records actor thread:<session>.

Consumes:
- memory-store/user-memory

Provides:
- memoryTools factory

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`memoryTools`](#interface-memoryTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/memory.ts:11-19` |

<a id="interface-memoryTools"></a>

**`memoryTools`** · `genai-host/src/tools/memory.ts:11-19` · constant · ×1 files · ×1 uses

```ts
export const memoryTools: ToolFactory
```
