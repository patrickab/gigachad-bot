# `packages/memory-store/ts/user_memory/topics.ts`

Defines what a user memory topic is, where it lies on disk and how it is read from its log.

Topics form a tree; each is a log, appended to and rewritten by a purge, whose replay gives the topic's description, pin and live facts. Reads for tools, prompt and pages come from here, and the editor builds on the same paths and replay.

Consumes:
- Logs at `<root>/user/<path>.jsonl`; a topic's children lie in the folder of the same name
- The store library's path rules and log implementation

Provides:
- The topic tree and single topics, with the plugin's data types and error codes
- The replayed state the editor checks against, including the number of the next fact id

Invariants:
- A topic exists only when its log holds a descriptor event; the reads ignore anything else under `user/` except a corrupt log, and the editor refuses to move a topic onto it
- No path segment may end in `.lock`: the topic's folder would collide with a sibling log's lock file
- Reads take no lock

Facts:
- The tree walk enters a folder only below an existing topic, so topics under a missing parent are left out of the tree, though reading one by its path still works
- The tree walk skips every symlink it finds in a folder; the folder it starts in may be one itself
- An event with any key other than descriptor and pinned is ignored when replaying, which is how move records stay harmless
- One corrupt log makes the whole tree read fail with `corrupt`
- Fact times and authors describe the last change, not the creation

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/user_memory/edit.ts`](edit.ts.md)
- [`packages/memory-store/ts/user_memory/index.ts`](index.ts.md)
- [`packages/memory-store/ts/user_memory/lines.ts`](lines.ts.md)
- [`packages/memory-store/ts/user_memory/prompt.ts`](prompt.ts.md)
- [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UserMemoryOptions`](#interface-UserMemoryOptions) | type | ×4 | ×3 | The memory-store root; same meaning and default as `StoreOptions`. | `packages/memory-store/ts/user_memory/topics.ts:19` |
| [`EditResult`](#interface-EditResult) | type | ×3 | ×4 |  | `packages/memory-store/ts/user_memory/topics.ts:37` |
| [`TopicEdit`](#interface-TopicEdit) | type | ×3 | ×2 |  | `packages/memory-store/ts/user_memory/topics.ts:27-34` |
| [`UserMemoryError`](#interface-UserMemoryError) | class | ×3 | ×35 |  | `packages/memory-store/ts/user_memory/topics.ts:39-46` |
| [`readTopic`](#interface-readTopic) | function | ×3 | ×3 | The topic at `path` with its facts; an unknown one rejects with `not_found`. | `packages/memory-store/ts/user_memory/topics.ts:186-191` |
| [`topicTree`](#interface-topicTree) | function | ×3 | ×2 | The topics below `path`, or the whole tree without it; an unknown `path` rejects with `not_found`. | `packages/memory-store/ts/user_memory/topics.ts:176-183` |
| [`INBOX`](#interface-INBOX) | constant | ×2 | ×3 | The topic of facts that name none; the first fact added creates it. | `packages/memory-store/ts/user_memory/topics.ts:51` |
| [`Topic`](#interface-Topic) | type | ×2 | ×1 | `facts` in the order they were added. | `packages/memory-store/ts/user_memory/topics.ts:25` |
| [`TopicFact`](#interface-TopicFact) | type | ×2 | ×1 | `at`, `by` and `why` of the fact's last change. | `packages/memory-store/ts/user_memory/topics.ts:23` |
| [`TopicNode`](#interface-TopicNode) | type | ×2 | ×3 |  | `packages/memory-store/ts/user_memory/topics.ts:21` |
| [`UserMemoryErrorCode`](#interface-UserMemoryErrorCode) | type | ×2 | ×1 |  | `packages/memory-store/ts/user_memory/topics.ts:36` |
| [`INBOX_DESCRIPTOR`](#interface-INBOX_DESCRIPTOR) | constant | ×1 | ×1 |  | `packages/memory-store/ts/user_memory/topics.ts:52` |
| [`TopicState`](#interface-TopicState) | type | ×1 | ×4 |  | `packages/memory-store/ts/user_memory/topics.ts:60-71` |
| [`checkTopicExists`](#interface-checkTopicExists) | function | ×1 | ×1 | Rejects with `not_found` when no topic lies at `path`, with `invalid` for a bad path. | `packages/memory-store/ts/user_memory/topics.ts:171-173` |
| [`factRecord`](#interface-factRecord) | constant | ×1 | ×2 |  | `packages/memory-store/ts/user_memory/topics.ts:57` |
| [`isExistingTopic`](#interface-isExistingTopic) | function | ×1 | ×7 |  | `packages/memory-store/ts/user_memory/topics.ts:160-162` |
| [`readTopicState`](#interface-readTopicState) | function | ×1 | ×4 | The state of the topic whose log is `file`; a missing file is a topic that does not exist. | `packages/memory-store/ts/user_memory/topics.ts:116-124` |
| [`reduceTopic`](#interface-reduceTopic) | function | ×1 | ×1 |  | `packages/memory-store/ts/user_memory/topics.ts:126-142` |
| [`topicFile`](#interface-topicFile) | function | ×1 | ×7 | The topic's log file; rejects with `invalid` when a symlink takes it out of the root. | `packages/memory-store/ts/user_memory/topics.ts:92-95` |
| [`topicFolder`](#interface-topicFolder) | function | ×1 | ×3 | The folder of the topic's children. | `packages/memory-store/ts/user_memory/topics.ts:98-100` |
| [`topicLog`](#interface-topicLog) | function | ×1 | ×3 |  | `packages/memory-store/ts/user_memory/topics.ts:111-113` |
| [`topicSegments`](#interface-topicSegments) | function | ×1 | ×4 | The segments of topic `path`; rejects a bad path with `invalid`. | `packages/memory-store/ts/user_memory/topics.ts:74-85` |
| [`userStoreDir`](#interface-userStoreDir) | function | ×1 | ×2 |  | `packages/memory-store/ts/user_memory/topics.ts:87-89` |
| [`TopicLog`](#interface-TopicLog) | type | ×0 | ×0 |  | `packages/memory-store/ts/user_memory/topics.ts:58` |
| [`USER_STORE`](#interface-USER_STORE) | constant | ×0 | ×0 | The memory_store that holds the topics. | `packages/memory-store/ts/user_memory/topics.ts:49` |

<a id="interface-UserMemoryOptions"></a>

**`UserMemoryOptions`** · `packages/memory-store/ts/user_memory/topics.ts:19` · type · ×4 files · ×3 uses

```ts
export type UserMemoryOptions
```

The memory-store root; same meaning and default as `StoreOptions`.

<a id="interface-EditResult"></a>

**`EditResult`** · `packages/memory-store/ts/user_memory/topics.ts:37` · type · ×3 files · ×4 uses

```ts
export type EditResult
```

<a id="interface-TopicEdit"></a>

**`TopicEdit`** · `packages/memory-store/ts/user_memory/topics.ts:27-34` · type · ×3 files · ×2 uses

```ts
export type TopicEdit
```

<a id="interface-UserMemoryError"></a>

**`UserMemoryError`** · `packages/memory-store/ts/user_memory/topics.ts:39-46` · class · ×3 files · ×35 uses

```ts
export class UserMemoryError extends Error
```

<a id="interface-readTopic"></a>

**`readTopic`** · `packages/memory-store/ts/user_memory/topics.ts:186-191` · function · ×3 files · ×3 uses

```ts
export async function readTopic(path: string, options: UserMemoryOptions): Promise<Topic>
```

The topic at `path` with its facts; an unknown one rejects with `not_found`.

<a id="interface-topicTree"></a>

**`topicTree`** · `packages/memory-store/ts/user_memory/topics.ts:176-183` · function · ×3 files · ×2 uses

```ts
export async function topicTree(path: string | undefined, options: UserMemoryOptions): Promise<TopicNode[]>
```

The topics below `path`, or the whole tree without it; an unknown `path` rejects with `not_found`.

<a id="interface-INBOX"></a>

**`INBOX`** · `packages/memory-store/ts/user_memory/topics.ts:51` · constant · ×2 files · ×3 uses

```ts
export const INBOX
```

The topic of facts that name none; the first fact added creates it.

<a id="interface-Topic"></a>

**`Topic`** · `packages/memory-store/ts/user_memory/topics.ts:25` · type · ×2 files · ×1 uses

```ts
export type Topic
```

`facts` in the order they were added.

<a id="interface-TopicFact"></a>

**`TopicFact`** · `packages/memory-store/ts/user_memory/topics.ts:23` · type · ×2 files · ×1 uses

```ts
export type TopicFact
```

`at`, `by` and `why` of the fact's last change.

<a id="interface-TopicNode"></a>

**`TopicNode`** · `packages/memory-store/ts/user_memory/topics.ts:21` · type · ×2 files · ×3 uses

```ts
export type TopicNode
```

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

**`TopicState`** · `packages/memory-store/ts/user_memory/topics.ts:60-71` · type · ×1 files · ×4 uses

```ts
export type TopicState
```

<a id="interface-checkTopicExists"></a>

**`checkTopicExists`** · `packages/memory-store/ts/user_memory/topics.ts:171-173` · function · ×1 files · ×1 uses

```ts
export async function checkTopicExists(path: string, options: UserMemoryOptions): Promise<void>
```

Rejects with `not_found` when no topic lies at `path`, with `invalid` for a bad path.

<a id="interface-factRecord"></a>

**`factRecord`** · `packages/memory-store/ts/user_memory/topics.ts:57` · constant · ×1 files · ×2 uses

```ts
export const factRecord
```

<a id="interface-isExistingTopic"></a>

**`isExistingTopic`** · `packages/memory-store/ts/user_memory/topics.ts:160-162` · function · ×1 files · ×7 uses

```ts
export function isExistingTopic(state: TopicState): boolean
```

<a id="interface-readTopicState"></a>

**`readTopicState`** · `packages/memory-store/ts/user_memory/topics.ts:116-124` · function · ×1 files · ×4 uses

```ts
export async function readTopicState(file: string): Promise<TopicState>
```

The state of the topic whose log is `file`; a missing file is a topic that does not exist.

<a id="interface-reduceTopic"></a>

**`reduceTopic`** · `packages/memory-store/ts/user_memory/topics.ts:126-142` · function · ×1 files · ×1 uses

```ts
export function reduceTopic(actions: readonly Action[]): TopicState
```

<a id="interface-topicFile"></a>

**`topicFile`** · `packages/memory-store/ts/user_memory/topics.ts:92-95` · function · ×1 files · ×7 uses

```ts
export async function topicFile(root: string, segments: readonly string[]): Promise<string>
```

The topic's log file; rejects with `invalid` when a symlink takes it out of the root.

<a id="interface-topicFolder"></a>

**`topicFolder`** · `packages/memory-store/ts/user_memory/topics.ts:98-100` · function · ×1 files · ×3 uses

```ts
export function topicFolder(root: string, segments: readonly string[]): string
```

The folder of the topic's children.

<a id="interface-topicLog"></a>

**`topicLog`** · `packages/memory-store/ts/user_memory/topics.ts:111-113` · function · ×1 files · ×3 uses

```ts
export function topicLog(file: string): TopicLog
```

<a id="interface-topicSegments"></a>

**`topicSegments`** · `packages/memory-store/ts/user_memory/topics.ts:74-85` · function · ×1 files · ×4 uses

```ts
export function topicSegments(path: unknown): string[]
```

The segments of topic `path`; rejects a bad path with `invalid`.

<a id="interface-userStoreDir"></a>

**`userStoreDir`** · `packages/memory-store/ts/user_memory/topics.ts:87-89` · function · ×1 files · ×2 uses

```ts
export function userStoreDir(root: string): string
```

<a id="interface-TopicLog"></a>

**`TopicLog`** · `packages/memory-store/ts/user_memory/topics.ts:58` · type · ×0 files · ×0 uses

```ts
export type TopicLog
```

<a id="interface-USER_STORE"></a>

**`USER_STORE`** · `packages/memory-store/ts/user_memory/topics.ts:49` · constant · ×0 files · ×0 uses

```ts
export const USER_STORE
```

The memory_store that holds the topics.
