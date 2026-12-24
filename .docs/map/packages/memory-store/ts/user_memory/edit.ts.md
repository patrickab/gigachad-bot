# `packages/memory-store/ts/user_memory/edit.ts`

Applies every change to the user's memory topics: adding, changing, moving, removing and purging facts and topics.

User memory is a tree of topics, each stored as an append-only log of facts. A call's edits are first checked in memory against a plan, then written log by log, so that a topic with a failing edit is left untouched.

Consumes:
- The topic logs and their reduced state, read by the topics module
- The store library's lock, used here with the plugin's own lock file

Provides:
- All-or-nothing per topic: the failing edit reports its cause, the topic's other edits report `aborted`
- One result per edit in call order; beyond a bad `actor` or edit list the call rejects only with `busy` or `corrupt`

Invariants:
- All writes run under `<root>/.locks/user_memory.lock`, waited for up to 10 seconds
- A moved fact is written to its target before it is removed from its source, so a crash can duplicate but never lose it
- Fact ids are predicted while checking and must match how the log numbers them; a log changed since it was read refuses the batch as `busy`

State:
- No state between calls; the plan and the read topic states live for one call

Facts:
- Moving a topic is not crash-safe: a crash between renaming its log and its child folder hides the children until the folder is renamed by hand
- Whenever an edit fails, its topic is taken out and the whole call is checked again from the start
- Fact moves in both directions between two topics are refused in one call, because no write order would be safe
- After a topic move, its old path answers `not_found` for the rest of the call
- Purge also accepts facts already removed, as long as the log still holds their add line
- The inbox topic is created by the first fact added to it; every other topic must be created first
- Error messages reach agents unchanged, so they must not name internal op names, which differ from the tool's

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md)

## Imported by

- [`packages/memory-store/ts/user_memory/index.ts`](index.ts.md)
- [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`editTopics`](#interface-editTopics) | function | ×2 | ×2 | Applies `edits` in order, all-or-nothing per topic; one result per edit, in order. Rejects only with `busy` (lock not… | `packages/memory-store/ts/user_memory/edit.ts:87-97` |

<a id="interface-editTopics"></a>

**`editTopics`** · `packages/memory-store/ts/user_memory/edit.ts:87-97` · function · ×2 files · ×2 uses

```ts
export async function editTopics(edits: TopicEdit[], options: UserMemoryOptions & { actor: string }): Promise<EditResult[]>
```

Applies `edits` in order, all-or-nothing per topic; one result per edit, in order.
Rejects only with `busy` (lock not obtained) or `corrupt` (a topic log that does not parse).
