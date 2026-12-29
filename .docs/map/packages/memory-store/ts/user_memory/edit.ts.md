# `packages/memory-store/ts/user_memory/edit.ts`

Applies every change to user memory: creates, describes and moves topics, and adds, changes, moves and erases facts.

User memory is a tree of topics, each stored as a log of facts that edits append to and a purge rewrites. A call's edits are first checked in memory against a plan, then written log by log, so that a failing edit also holds back the call's other edits that name the same topic.

Consumes:
- The topic logs and their reduced state, read by the topics module
- The store library's lock, used here with the plugin's own lock file

Provides:
- All-or-nothing per topic: the failing edit reports its cause, the topic's other edits report `aborted`
- One result per edit in call order; beyond a bad `actor` or edit list the call rejects with `busy`, `corrupt` or an unexpected file-system error

Invariants:
- All writes run under `<root>/.locks/user_memory.lock`, waited for up to 10 seconds once the process's earlier calls are done
- A moved fact is written to its target before it is removed from its source, so a crash can duplicate but never lose it
- Fact ids are predicted while checking and must match how the log numbers them; a log changed since it was read refuses the batch as `busy`
- A topic move is recorded in `<root>/user/.pending_topic_move` before its first change and removed after its last; the next `editTopics` finishes it under the writer lock before its own edits

State:
- No state between calls in memory; the plan and the read topic states live for one call
- `<root>/user/.pending_topic_move`, only while a topic move is under way; older releases ignore it because of the leading dot

Facts:
- A move finished after a crash leaves the topic where it is when the target path was taken or the target's parent is gone since
- Whenever an edit fails, its topic is taken out and the whole call is checked again from the start
- Of fact moves in both directions between two topics in one call the later one is refused, because no write order would be safe
- After a topic move, its old path answers `not_found` for the rest of the call
- Purge also accepts facts already removed, as long as the log still holds their add line
- The inbox topic is created by the first fact added to it; every other topic must be created first
- Error messages reach agents unchanged, so they must not name the op `create`, which the tool calls `create_topic`
- A call's batches are written in phases split by its topic moves: a topic created at a disk path an earlier move emptied, reachable only through a later move of a parent, is written after that earlier move's rename
- Only the move under way is finished after a crash: the other edits of that call are not replayed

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
| [`editTopics`](#interface-editTopics) | function | ×2 | ×2 | Applies `edits` in order and answers one result per edit; when an edit fails, no edit naming the same `topic` applies.… | `packages/memory-store/ts/user_memory/edit.ts:75-88` |

<a id="interface-editTopics"></a>

**`editTopics`** · `packages/memory-store/ts/user_memory/edit.ts:75-88` · function · ×2 files · ×2 uses

```ts
export async function editTopics(edits: TopicEdit[], options: UserMemoryOptions & { actor: string }): Promise<EditResult[]>
```

Applies `edits` in order and answers one result per edit; when an edit fails, no edit naming the same `topic` applies.
Rejects with `invalid` (no actor or no list), `busy` (another writer holds the memory) or `corrupt` (a damaged file).
