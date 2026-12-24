# `src/frontend/lib/domain/memoryTool.ts`

Turns an agent's memory tool call into the readable summary and change lines shown in a transcript

The agent tab shows a call that listed, read or changed stored memories as a row with the text from here. The chat takes only the tool names, to label such calls in old saved chats: it no longer offers these tools.

Consumes:
- Raw tool call arguments, which are unchecked model output
- The naming of the memory tools, bare in the chat and with the prefix `mcp__memory__` from Pi

Provides:
- The names of the memory tools
- One summary line per call and one line per change, for display only

Facts:
- Null means another tool or arguments that cannot be read: the caller has to show the call some other way
- An empty list of paths or operations counts as unreadable
- An operation it does not know is still listed under its own name
- These tools work on stores, paths and docs, a different model from the topics and facts of the user memory types

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/utils.ts`](../utils.ts.md)

## Imported by

- [`src/frontend/features/chat/tools.ts`](../../features/chat/tools.ts.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](../../features/pi/MemoryTool.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MEMORY_TOOL_NAMES`](#interface-MEMORY_TOOL_NAMES) | constant | ×2 | ×2 | The memory tools' names; the backend expands the chat's `memory` toggle into these. | `src/frontend/lib/domain/memoryTool.ts:7` |
| [`MEMORY_MCP_PREFIX`](#interface-MEMORY_MCP_PREFIX) | constant | ×1 | ×1 | How Pi names the memory MCP server's tools: `mcp__&lt;server>__&lt;tool>`. | `src/frontend/lib/domain/memoryTool.ts:10` |
| [`MemoryOpLine`](#interface-MemoryOpLine) | interface | ×1 | ×1 | One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names. | `src/frontend/lib/domain/memoryTool.ts:15-19` |
| [`memoryToolView`](#interface-memoryToolView) | function | ×1 | ×1 | The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read. | `src/frontend/lib/domain/memoryTool.ts:51-70` |
| [`MemoryToolKind`](#interface-MemoryToolKind) | type | ×0 | ×0 |  | `src/frontend/lib/domain/memoryTool.ts:12` |
| [`MemoryToolView`](#interface-MemoryToolView) | interface | ×0 | ×0 |  | `src/frontend/lib/domain/memoryTool.ts:21-25` |
| [`memoryToolKind`](#interface-memoryToolKind) | function | ×0 | ×0 | The kind of a memory tool, by its bare or `mcp__memory__` name; null for any other tool. | `src/frontend/lib/domain/memoryTool.ts:30-33` |

<a id="interface-MEMORY_TOOL_NAMES"></a>

**`MEMORY_TOOL_NAMES`** · `src/frontend/lib/domain/memoryTool.ts:7` · constant · ×2 files · ×2 uses

```ts
export const MEMORY_TOOL_NAMES
```

The memory tools' names; the backend expands the chat's `memory` toggle into these.

<a id="interface-MEMORY_MCP_PREFIX"></a>

**`MEMORY_MCP_PREFIX`** · `src/frontend/lib/domain/memoryTool.ts:10` · constant · ×1 files · ×1 uses

```ts
export const MEMORY_MCP_PREFIX
```

How Pi names the memory MCP server's tools: `mcp__<server>__<tool>`.

<a id="interface-MemoryOpLine"></a>

**`MemoryOpLine`** · `src/frontend/lib/domain/memoryTool.ts:15-19` · interface · ×1 files · ×1 uses

```ts
export interface MemoryOpLine
```

One op of an `apply_memory_ops` call: `marker` (`+`, `~`, `−`, `write_doc`, `describe`), `ref` the id or path it names.

<a id="interface-memoryToolView"></a>

**`memoryToolView`** · `src/frontend/lib/domain/memoryTool.ts:51-70` · function · ×1 files · ×1 uses

```ts
export function memoryToolView(name: string, args: unknown): MemoryToolView | null
```

The summary and op lines of a memory tool call; null for another tool or arguments that cannot be read.

<a id="interface-MemoryToolKind"></a>

**`MemoryToolKind`** · `src/frontend/lib/domain/memoryTool.ts:12` · type · ×0 files · ×0 uses

```ts
export type MemoryToolKind
```

<a id="interface-MemoryToolView"></a>

**`MemoryToolView`** · `src/frontend/lib/domain/memoryTool.ts:21-25` · interface · ×0 files · ×0 uses

```ts
export interface MemoryToolView
```

<a id="interface-memoryToolKind"></a>

**`memoryToolKind`** · `src/frontend/lib/domain/memoryTool.ts:30-33` · function · ×0 files · ×0 uses

```ts
export function memoryToolKind(name: string): MemoryToolKind | null
```

The kind of a memory tool, by its bare or `mcp__memory__` name; null for any other tool.
