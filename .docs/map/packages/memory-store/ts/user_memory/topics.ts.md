# `packages/memory-store/ts/user_memory/topics.ts`

Topics of the user_memory plugin: the entry's data types, its error, where topics live and the reads (contract…

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/log/records.ts`](../log/records.ts.md)
- [`packages/memory-store/ts/store/paths.ts`](../store/paths.ts.md)
- [`packages/memory-store/ts/util.ts`](../util.ts.md)

## Imported by

- [`packages/memory-store/ts/user_memory/edit.ts`](edit.ts.md)
- [`packages/memory-store/ts/user_memory/index.ts`](index.ts.md)
- [`packages/memory-store/ts/user_memory/lines.ts`](lines.ts.md)
- [`packages/memory-store/ts/user_memory/pages.ts`](pages.ts.md)
- [`packages/memory-store/ts/user_memory/prompt.ts`](prompt.ts.md)
- [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UserMemoryOptions`](#interface-UserMemoryOptions) | type | ×5 | ×6 | The memory-store root; same meaning and default as `StoreOptions`. | `packages/memory-store/ts/user_memory/topics.ts:19` |
| [`readTopic`](#interface-readTopic) | function | ×4 | ×5 |  | `packages/memory-store/ts/user_memory/topics.ts:191-196` |
| [`topicTree`](#interface-topicTree) | function | ×4 | ×5 | The children of `path` (the top level without it), all levels below. | `packages/memory-store/ts/user_memory/topics.ts:182-189` |
| [`EditResult`](#interface-EditResult) | type | ×3 | ×4 |  | `packages/memory-store/ts/user_memory/topics.ts:37` |
| [`Topic`](#interface-Topic) | type | ×3 | ×2 | `facts` in the order they were added. | `packages/memory-store/ts/user_memory/topics.ts:25` |
| [`TopicEdit`](#interface-TopicEdit) | type | ×3 | ×2 |  | `packages/memory-store/ts/user_memory/topics.ts:27-34` |
| [`TopicFact`](#interface-TopicFact) | type | ×3 | ×2 | `at`, `by` and `why` of the fact's last change. | `packages/memory-store/ts/user_memory/topics.ts:23` |
| [`TopicNode`](#interface-TopicNode) | type | ×3 | ×8 |  | `packages/memory-store/ts/user_memory/topics.ts:21` |
| [`UserMemoryError`](#interface-UserMemoryError) | class | ×3 | ×31 |  | `packages/memory-store/ts/user_memory/topics.ts:39-46` |
| [`INBOX`](#interface-INBOX) | constant | ×2 | ×3 | The top-level topic `memory_remember` files a fact under when it names none. | `packages/memory-store/ts/user_memory/topics.ts:51` |
| [`UserMemoryErrorCode`](#interface-UserMemoryErrorCode) | type | ×2 | ×1 |  | `packages/memory-store/ts/user_memory/topics.ts:36` |
| [`INBOX_DESCRIPTOR`](#interface-INBOX_DESCRIPTOR) | constant | ×1 | ×1 |  | `packages/memory-store/ts/user_memory/topics.ts:52` |
| [`TopicState`](#interface-TopicState) | type | ×1 | ×4 | A topic's log reduced: what the reads answer, plus what the edits check against. | `packages/memory-store/ts/user_memory/topics.ts:62-74` |
| [`factRecord`](#interface-factRecord) | constant | ×1 | ×2 | A topic's log: the one-field record `fact`, no schemas, no fold. | `packages/memory-store/ts/user_memory/topics.ts:58` |
| [`isExistingTopic`](#interface-isExistingTopic) | function | ×1 | ×6 |  | `packages/memory-store/ts/user_memory/topics.ts:170-172` |
| [`readTopicState`](#interface-readTopicState) | function | ×1 | ×1 | The reduced state of the log `file`; a missing file is a topic that does not exist. | `packages/memory-store/ts/user_memory/topics.ts:120-128` |
| [`reduceTopic`](#interface-reduceTopic) | function | ×1 | ×1 | The topic's state after `actions`, in seq order (contract user-memory-storage, reduction). | `packages/memory-store/ts/user_memory/topics.ts:131-148` |
| [`topicFile`](#interface-topicFile) | function | ×1 | ×3 | The topic's log file; rejects with `invalid` when a symlink takes it out of the root. | `packages/memory-store/ts/user_memory/topics.ts:96-99` |
| [`topicFolder`](#interface-topicFolder) | function | ×1 | ×3 | The folder of the topic's children. | `packages/memory-store/ts/user_memory/topics.ts:102-104` |
| [`topicLog`](#interface-topicLog) | function | ×1 | ×1 |  | `packages/memory-store/ts/user_memory/topics.ts:115-117` |
| [`topicSegments`](#interface-topicSegments) | function | ×1 | ×2 | The segments of topic `path`; rejects a bad path with `invalid`. | `packages/memory-store/ts/user_memory/topics.ts:77-88` |
| [`userStoreDir`](#interface-userStoreDir) | function | ×1 | ×1 | `&lt;root>/user`. | `packages/memory-store/ts/user_memory/topics.ts:91-93` |
| [`TopicLog`](#interface-TopicLog) | type | ×0 | ×0 |  | `packages/memory-store/ts/user_memory/topics.ts:59` |
| [`USER_STORE`](#interface-USER_STORE) | constant | ×0 | ×0 | The memory_store that holds the topics. | `packages/memory-store/ts/user_memory/topics.ts:49` |

<a id="interface-UserMemoryOptions"></a>

**`UserMemoryOptions`** · `packages/memory-store/ts/user_memory/topics.ts:19` · type · ×5 files · ×6 uses

```ts
export type UserMemoryOptions
```

The memory-store root; same meaning and default as `StoreOptions`.

<a id="interface-readTopic"></a>

**`readTopic`** · `packages/memory-store/ts/user_memory/topics.ts:191-196` · function · ×4 files · ×5 uses

```ts
export async function readTopic(path: string, options: UserMemoryOptions): Promise<Topic>
```

<a id="interface-topicTree"></a>

**`topicTree`** · `packages/memory-store/ts/user_memory/topics.ts:182-189` · function · ×4 files · ×5 uses

```ts
export async function topicTree(path: string | undefined, options: UserMemoryOptions): Promise<TopicNode[]>
```

The children of `path` (the top level without it), all levels below.

<a id="interface-EditResult"></a>

**`EditResult`** · `packages/memory-store/ts/user_memory/topics.ts:37` · type · ×3 files · ×4 uses

```ts
export type EditResult
```

<a id="interface-Topic"></a>

**`Topic`** · `packages/memory-store/ts/user_memory/topics.ts:25` · type · ×3 files · ×2 uses

```ts
export type Topic
```

`facts` in the order they were added.

<a id="interface-TopicEdit"></a>

**`TopicEdit`** · `packages/memory-store/ts/user_memory/topics.ts:27-34` · type · ×3 files · ×2 uses

```ts
export type TopicEdit
```

<a id="interface-TopicFact"></a>

**`TopicFact`** · `packages/memory-store/ts/user_memory/topics.ts:23` · type · ×3 files · ×2 uses

```ts
export type TopicFact
```

`at`, `by` and `why` of the fact's last change.

<a id="interface-TopicNode"></a>

**`TopicNode`** · `packages/memory-store/ts/user_memory/topics.ts:21` · type · ×3 files · ×8 uses

```ts
export type TopicNode
```

<a id="interface-UserMemoryError"></a>

**`UserMemoryError`** · `packages/memory-store/ts/user_memory/topics.ts:39-46` · class · ×3 files · ×31 uses

```ts
export class UserMemoryError extends Error
```

<a id="interface-INBOX"></a>

**`INBOX`** · `packages/memory-store/ts/user_memory/topics.ts:51` · constant · ×2 files · ×3 uses

```ts
export const INBOX
```

The top-level topic `memory_remember` files a fact under when it names none.

<a id="interface-UserMemoryErrorCode"></a>

**`UserMemoryErrorCode`** · `packages/memory-store/ts/user_memory/topics.ts:36` · type · ×2 files · ×1 uses

```ts
export type UserMemoryErrorCode
```

<a id="interface-INBOX_DESCRIPTOR"></a>

**`INBOX_DESCRIPTOR`** · `packages/memory-store/ts/user_memory/topics.ts:52` · constant · ×1 files · ×1 uses

```ts
export const INBOX_DESCRIPTOR
```

<a id="interface-TopicState"></a>

**`TopicState`** · `packages/memory-store/ts/user_memory/topics.ts:62-74` · type · ×1 files · ×4 uses

```ts
export type TopicState
```

A topic's log reduced: what the reads answer, plus what the edits check against.

<a id="interface-factRecord"></a>

**`factRecord`** · `packages/memory-store/ts/user_memory/topics.ts:58` · constant · ×1 files · ×2 uses

```ts
export const factRecord
```

A topic's log: the one-field record `fact`, no schemas, no fold.

<a id="interface-isExistingTopic"></a>

**`isExistingTopic`** · `packages/memory-store/ts/user_memory/topics.ts:170-172` · function · ×1 files · ×6 uses

```ts
export function isExistingTopic(state: TopicState): boolean
```

<a id="interface-readTopicState"></a>

**`readTopicState`** · `packages/memory-store/ts/user_memory/topics.ts:120-128` · function · ×1 files · ×1 uses

```ts
export async function readTopicState(file: string): Promise<TopicState>
```

The reduced state of the log `file`; a missing file is a topic that does not exist.

<a id="interface-reduceTopic"></a>

**`reduceTopic`** · `packages/memory-store/ts/user_memory/topics.ts:131-148` · function · ×1 files · ×1 uses

```ts
export function reduceTopic(actions: readonly Action[]): TopicState
```

The topic's state after `actions`, in seq order (contract user-memory-storage, reduction).

<a id="interface-topicFile"></a>

**`topicFile`** · `packages/memory-store/ts/user_memory/topics.ts:96-99` · function · ×1 files · ×3 uses

```ts
export async function topicFile(root: string, segments: readonly string[]): Promise<string>
```

The topic's log file; rejects with `invalid` when a symlink takes it out of the root.

<a id="interface-topicFolder"></a>

**`topicFolder`** · `packages/memory-store/ts/user_memory/topics.ts:102-104` · function · ×1 files · ×3 uses

```ts
export function topicFolder(root: string, segments: readonly string[]): string
```

The folder of the topic's children.

<a id="interface-topicLog"></a>

**`topicLog`** · `packages/memory-store/ts/user_memory/topics.ts:115-117` · function · ×1 files · ×1 uses

```ts
export function topicLog(file: string): TopicLog
```

<a id="interface-topicSegments"></a>

**`topicSegments`** · `packages/memory-store/ts/user_memory/topics.ts:77-88` · function · ×1 files · ×2 uses

```ts
export function topicSegments(path: unknown): string[]
```

The segments of topic `path`; rejects a bad path with `invalid`.

<a id="interface-userStoreDir"></a>

**`userStoreDir`** · `packages/memory-store/ts/user_memory/topics.ts:91-93` · function · ×1 files · ×1 uses

```ts
export function userStoreDir(root: string): string
```

`<root>/user`.

<a id="interface-TopicLog"></a>

**`TopicLog`** · `packages/memory-store/ts/user_memory/topics.ts:59` · type · ×0 files · ×0 uses

```ts
export type TopicLog
```

<a id="interface-USER_STORE"></a>

**`USER_STORE`** · `packages/memory-store/ts/user_memory/topics.ts:49` · constant · ×0 files · ×0 uses

```ts
export const USER_STORE
```

The memory_store that holds the topics.
