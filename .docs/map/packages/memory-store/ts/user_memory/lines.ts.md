# `packages/memory-store/ts/user_memory/lines.ts`

Formats what agents see of the user memory: the topic tree, a topic's facts and the result line of each edit.

The agent tools and the prompt block both format through this file, so an agent meets one notation everywhere.

Consumes:
- The package's tree renderer, whose line shape the topic and fact lines follow

Provides:
- Texts without trailing newline
- Result lines that start with `ok ` or `failed `

Invariants:
- Pure, no I/O
- A failure's message is folded to one line, since failures are recognised by line start; a line break in the topic or id the caller sent is not folded

Facts:
- The `failed ` prefix is a contract: the tools derive their error flag from it
- Further lines of a multi-line fact are indented by four spaces, so a fact text starting with `failed ` on a later line is not taken for a failure

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md)

## Imported by

- [`packages/memory-store/ts/user_memory/prompt.ts`](prompt.ts.md)
- [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`flattenTopics`](#interface-flattenTopics) | function | ×2 | ×2 | Every topic of `nodes` and below, in tree order: each topic before its children. | `packages/memory-store/ts/user_memory/lines.ts:21-23` |
| [`topicText`](#interface-topicText) | function | ×2 | ×3 | The topic's line with its full path, then one line per fact: its id and text, further text lines indented. | `packages/memory-store/ts/user_memory/lines.ts:46-53` |
| [`treeText`](#interface-treeText) | function | ×2 | ×2 | The tree of the top-level `nodes`; with `under` narrowed to that topic, its ancestors and everything below it. | `packages/memory-store/ts/user_memory/lines.ts:36-43` |
| [`failedLine`](#interface-failedLine) | function | ×1 | ×4 | A failure of a whole call, or of one part of it: `failed &lt;subject>: &lt;code>: &lt;message>`. | `packages/memory-store/ts/user_memory/lines.ts:64-66` |
| [`hasFailedLine`](#interface-hasFailedLine) | function | ×1 | ×1 | Whether `text` holds a failure line. | `packages/memory-store/ts/user_memory/lines.ts:69-71` |
| [`writeResultLine`](#interface-writeResultLine) | function | ×1 | ×2 | `ok &lt;op> &lt;topic>[ &lt;id>][ to &lt;to>][ &lt;new id>]`, or `failed &lt;op> &lt;topic>[ &lt;id>]: &lt;code>: &lt;message>`. | `packages/memory-store/ts/user_memory/lines.ts:56-61` |
| [`NO_TOPICS`](#interface-NO_TOPICS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/user_memory/lines.ts:10` |
| [`WriteOutcome`](#interface-WriteOutcome) | type | ×0 | ×0 | One write as its result line names it: `op` is the tool's op name. | `packages/memory-store/ts/user_memory/lines.ts:18` |

<a id="interface-flattenTopics"></a>

**`flattenTopics`** · `packages/memory-store/ts/user_memory/lines.ts:21-23` · function · ×2 files · ×2 uses

```ts
export function flattenTopics(nodes: readonly TopicNode[]): TopicNode[]
```

Every topic of `nodes` and below, in tree order: each topic before its children.

<a id="interface-topicText"></a>

**`topicText`** · `packages/memory-store/ts/user_memory/lines.ts:46-53` · function · ×2 files · ×3 uses

```ts
export function topicText(topic: Topic): string
```

The topic's line with its full path, then one line per fact: its id and text, further text lines indented.

<a id="interface-treeText"></a>

**`treeText`** · `packages/memory-store/ts/user_memory/lines.ts:36-43` · function · ×2 files · ×2 uses

```ts
export function treeText(nodes: readonly TopicNode[], under?: string): string
```

The tree of the top-level `nodes`; with `under` narrowed to that topic, its ancestors and everything below it.

<a id="interface-failedLine"></a>

**`failedLine`** · `packages/memory-store/ts/user_memory/lines.ts:64-66` · function · ×1 files · ×4 uses

```ts
export function failedLine(subject: string, code: UserMemoryErrorCode, message: string): string
```

A failure of a whole call, or of one part of it: `failed <subject>: <code>: <message>`.

<a id="interface-hasFailedLine"></a>

**`hasFailedLine`** · `packages/memory-store/ts/user_memory/lines.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function hasFailedLine(text: string): boolean
```

Whether `text` holds a failure line.

<a id="interface-writeResultLine"></a>

**`writeResultLine`** · `packages/memory-store/ts/user_memory/lines.ts:56-61` · function · ×1 files · ×2 uses

```ts
export function writeResultLine({ op, topic, id, to, result }: WriteOutcome): string
```

`ok <op> <topic>[ <id>][ to <to>][ <new id>]`, or `failed <op> <topic>[ <id>]: <code>: <message>`.

<a id="interface-NO_TOPICS"></a>

**`NO_TOPICS`** · `packages/memory-store/ts/user_memory/lines.ts:10` · constant · ×0 files · ×0 uses

```ts
export const NO_TOPICS
```

<a id="interface-WriteOutcome"></a>

**`WriteOutcome`** · `packages/memory-store/ts/user_memory/lines.ts:18` · type · ×0 files · ×0 uses

```ts
export type WriteOutcome
```

One write as its result line names it: `op` is the tool's op name.
