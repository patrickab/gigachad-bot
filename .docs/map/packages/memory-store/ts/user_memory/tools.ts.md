# `packages/memory-store/ts/user_memory/tools.ts`

Defines the four tools through which agents list, read, save and edit the user memory, and runs their calls.

Sits between a tool server and the memory: it checks the model's arguments, calls the reads or the editor and turns the answer into text. It holds no memory logic itself.

Consumes:
- A call's context: the store root and the `actor` recorded as author of each change
- The reads and the editor of user memory

Provides:
- Tool definitions with JSON schemas, usable for MCP
- One call function answering text and an error flag

Invariants:
- A bad call, unknown topic, conflict or busy store is answered as a `failed` line; only a corrupt log or an unexpected error rejects
- The validator supports only the schema keywords declared here: a new keyword in a tool schema is not checked until added to it

Facts:
- The error flag is true as soon as one line failed, even when other edits of the call were applied
- The tool's `create_topic` op is the editor's `create`; all other ops pass through unchanged
- Which fields each edit needs is checked by the editor, the tool schema only knows the union of all fields
- Saving a fact to a named topic answers the topic's facts; a save that names no topic, and so goes to the inbox, or that fails answers only the result line

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/user_memory/edit.ts`](edit.ts.md)
- [`packages/memory-store/ts/user_memory/lines.ts`](lines.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md)

## Imported by

- [`packages/memory-store/ts/user_memory/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`USER_MEMORY_TOOLS`](#interface-USER_MEMORY_TOOLS) | constant | ×1 | ×0 |  | `packages/memory-store/ts/user_memory/tools.ts:69-93` |
| [`UserMemoryToolContext`](#interface-UserMemoryToolContext) | type | ×1 | ×0 |  | `packages/memory-store/ts/user_memory/tools.ts:17` |
| [`UserMemoryToolName`](#interface-UserMemoryToolName) | type | ×1 | ×0 |  | `packages/memory-store/ts/user_memory/tools.ts:16` |
| [`callUserMemoryTool`](#interface-callUserMemoryTool) | function | ×1 | ×0 | Runs tool `name` with the model's `args`; edits record `context.actor` as who made them. | `packages/memory-store/ts/user_memory/tools.ts:105-112` |

<a id="interface-USER_MEMORY_TOOLS"></a>

**`USER_MEMORY_TOOLS`** · `packages/memory-store/ts/user_memory/tools.ts:69-93` · constant · ×1 files · ×0 uses

```ts
export const USER_MEMORY_TOOLS: readonly ToolDefinition[]
```

<a id="interface-UserMemoryToolContext"></a>

**`UserMemoryToolContext`** · `packages/memory-store/ts/user_memory/tools.ts:17` · type · ×1 files · ×0 uses

```ts
export type UserMemoryToolContext
```

<a id="interface-UserMemoryToolName"></a>

**`UserMemoryToolName`** · `packages/memory-store/ts/user_memory/tools.ts:16` · type · ×1 files · ×0 uses

```ts
export type UserMemoryToolName
```

<a id="interface-callUserMemoryTool"></a>

**`callUserMemoryTool`** · `packages/memory-store/ts/user_memory/tools.ts:105-112` · function · ×1 files · ×0 uses

```ts
export async function callUserMemoryTool(
  name: UserMemoryToolName,
  args: unknown,
  context: UserMemoryToolContext,
): Promise<{ text: string; isError: boolean }>
```

Runs tool `name` with the model's `args`; edits record `context.actor` as who made them.
