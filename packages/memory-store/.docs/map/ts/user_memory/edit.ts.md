# `ts/user_memory/edit.ts`

Every write of the user_memory plugin: `editTopics` (contracts user-memory-plugin and user-memory-storage).

## Directory

- [`ts/user_memory/`](../user_memory.md)

## Imports

- [`ts/lock.ts`](../lock.ts.md)
- [`ts/log/records.ts`](../log/records.ts.md)
- [`ts/store/paths.ts`](../store/paths.ts.md)
- [`ts/store/write.ts`](../store/write.ts.md)
- [`ts/user_memory/topics.ts`](topics.ts.md)
- [`ts/util.ts`](../util.ts.md)

## Imported by

- [`ts/user_memory/index.ts`](index.ts.md)
- [`ts/user_memory/tools.ts`](tools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`editTopics`](#interface-editTopics) | function | ×2 | ×2 | Applies `edits` in order, all-or-nothing per topic; one result per edit, in order. Rejects only with `busy` (lock not… | `ts/user_memory/edit.ts:81-91` |

<a id="interface-editTopics"></a>

**`editTopics`** · `ts/user_memory/edit.ts:81-91` · function · ×2 files · ×2 uses

```ts
export async function editTopics(edits: TopicEdit[], options: UserMemoryOptions & { actor: string }): Promise<EditResult[]>
```

Applies `edits` in order, all-or-nothing per topic; one result per edit, in order.
Rejects only with `busy` (lock not obtained) or `corrupt` (a topic log that does not parse).
