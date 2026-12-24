# `packages/memory-store/ts/user_memory/prompt.ts`

Holds the rules telling agents when and how to remember, and builds the memory part of a thread's prompt.

The prompt part gives an agent the rules, every pinned topic in full and an index of all topics, so it knows what it can look up with the memory tools.

Consumes:
- The topic tree and the pinned topics, read fresh on each call

Provides:
- The only copy of the memory rules text
- The prompt block, ending in exactly one newline

Invariants:
- The rules name the memory tools and their ops (`memory_read`, `memory_edit`, `purge`, `remove`): they must match the tool definitions

Facts:
- The pinned section is left out when no topic is pinned; the tree section is always there
- Every pinned topic is shown in full, so pinning adds to the size of each prompt

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/user_memory/lines.ts`](lines.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md)

## Imported by

- [`packages/memory-store/ts/user_memory/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`USER_MEMORY_RULES`](#interface-USER_MEMORY_RULES) | constant | ×1 | ×0 |  | `packages/memory-store/ts/user_memory/prompt.ts:11-60` |
| [`userMemoryPromptBlock`](#interface-userMemoryPromptBlock) | function | ×1 | ×0 | The rules, every pinned topic in full in tree order, then the whole tree index. | `packages/memory-store/ts/user_memory/prompt.ts:66-74` |

<a id="interface-USER_MEMORY_RULES"></a>

**`USER_MEMORY_RULES`** · `packages/memory-store/ts/user_memory/prompt.ts:11-60` · constant · ×1 files · ×0 uses

```ts
export const USER_MEMORY_RULES
```

<a id="interface-userMemoryPromptBlock"></a>

**`userMemoryPromptBlock`** · `packages/memory-store/ts/user_memory/prompt.ts:66-74` · function · ×1 files · ×0 uses

```ts
export async function userMemoryPromptBlock(options: UserMemoryOptions): Promise<string>
```

The rules, every pinned topic in full in tree order, then the whole tree index.
