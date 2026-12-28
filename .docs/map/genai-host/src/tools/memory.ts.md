# `genai-host/src/tools/memory.ts`

The agent tools for the user's long-term memory: browse, read, remember and edit topics.

It exposes the memory-store package's ready-made tools through gigachad's tool server. Agents and the app's Memory window thereby work on the same store.

Consumes:
- memory-store's tool definitions and their implementation

Provides:
- The memory tools with names, descriptions and input shapes exactly as the package defines them

Invariants:
- It passes no `root` on purpose: the library default (~/.pi/memory_store or MEMORY_STORE_ROOT) stays the host's one user memory
- Arguments go to the library unchanged, without validation or memory rules of gigachad's own

Facts:
- Every change records the caller as actor: `thread:<session>`, or `chat:<session>` for a chat

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/tools/chatTools.ts`](chatTools.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`memoryTools`](#interface-memoryTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/memory.ts:12-20` |

<a id="interface-memoryTools"></a>

**`memoryTools`** · `genai-host/src/tools/memory.ts:12-20` · constant · ×1 files · ×1 uses

```ts
export const memoryTools: ToolFactory
```
