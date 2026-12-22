# `ts/user_memory/prompt.ts`

The memory rules and a thread's prompt block of the user_memory plugin (contracts user-memory-plugin and…

## Directory

- [`ts/user_memory/`](../user_memory.md)

## Imports

- [`ts/user_memory/lines.ts`](lines.ts.md)
- [`ts/user_memory/topics.ts`](topics.ts.md)

## Imported by

- [`ts/user_memory/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`USER_MEMORY_RULES`](#interface-USER_MEMORY_RULES) | constant | ×1 | ×0 |  | `ts/user_memory/prompt.ts:11-57` |
| [`userMemoryPromptBlock`](#interface-userMemoryPromptBlock) | function | ×1 | ×0 | The rules, every pinned topic in full in tree order, then the whole tree index. | `ts/user_memory/prompt.ts:63-71` |

<a id="interface-USER_MEMORY_RULES"></a>

**`USER_MEMORY_RULES`** · `ts/user_memory/prompt.ts:11-57` · constant · ×1 files · ×0 uses

```ts
export const USER_MEMORY_RULES
```

<a id="interface-userMemoryPromptBlock"></a>

**`userMemoryPromptBlock`** · `ts/user_memory/prompt.ts:63-71` · function · ×1 files · ×0 uses

```ts
export async function userMemoryPromptBlock(options: UserMemoryOptions): Promise<string>
```

The rules, every pinned topic in full in tree order, then the whole tree index.
