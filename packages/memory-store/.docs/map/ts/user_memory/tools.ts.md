# `ts/user_memory/tools.ts`

The user_memory plugin's four agent tools: definitions for MCP and one call entry (contracts user-memory-plugin and…

## Directory

- [`ts/user_memory/`](../user_memory.md)

## Imports

- [`ts/user_memory/edit.ts`](edit.ts.md)
- [`ts/user_memory/lines.ts`](lines.ts.md)
- [`ts/user_memory/topics.ts`](topics.ts.md)

## Imported by

- [`ts/user_memory/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`USER_MEMORY_TOOLS`](#interface-USER_MEMORY_TOOLS) | constant | ×1 | ×0 |  | `ts/user_memory/tools.ts:69-93` |
| [`UserMemoryToolContext`](#interface-UserMemoryToolContext) | type | ×1 | ×0 |  | `ts/user_memory/tools.ts:17` |
| [`UserMemoryToolName`](#interface-UserMemoryToolName) | type | ×1 | ×0 |  | `ts/user_memory/tools.ts:16` |
| [`callUserMemoryTool`](#interface-callUserMemoryTool) | function | ×1 | ×0 | Runs tool `name` with the model's `args`; edits record `context.actor` as who made them. | `ts/user_memory/tools.ts:105-112` |

<a id="interface-USER_MEMORY_TOOLS"></a>

**`USER_MEMORY_TOOLS`** · `ts/user_memory/tools.ts:69-93` · constant · ×1 files · ×0 uses

```ts
export const USER_MEMORY_TOOLS: readonly ToolDefinition[]
```

<a id="interface-UserMemoryToolContext"></a>

**`UserMemoryToolContext`** · `ts/user_memory/tools.ts:17` · type · ×1 files · ×0 uses

```ts
export type UserMemoryToolContext
```

<a id="interface-UserMemoryToolName"></a>

**`UserMemoryToolName`** · `ts/user_memory/tools.ts:16` · type · ×1 files · ×0 uses

```ts
export type UserMemoryToolName
```

<a id="interface-callUserMemoryTool"></a>

**`callUserMemoryTool`** · `ts/user_memory/tools.ts:105-112` · function · ×1 files · ×0 uses

```ts
export async function callUserMemoryTool(
  name: UserMemoryToolName,
  args: unknown,
  context: UserMemoryToolContext,
): Promise<{ text: string; isError: boolean }>
```

Runs tool `name` with the model's `args`; edits record `context.actor` as who made them.
