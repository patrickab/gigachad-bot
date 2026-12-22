# `packages/memory-store/ts/user_memory/pages.ts`

Markdown pages of user memory (contract user-memory-plugin, section Markdown pages): one page per topic, for a person…

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/render/sync.ts`](../render/sync.ts.md)
- [`packages/memory-store/ts/render/tree.ts`](../render/tree.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md)

## Imported by

- [`packages/memory-store/ts/user_memory/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderTopicPages`](#interface-renderTopicPages) | function | ×1 | ×0 | One page per topic: the topic `path` and every topic below it, the whole tree without `path`. Key: `&lt;topic path>.md`,… | `packages/memory-store/ts/user_memory/pages.ts:17-22` |
| [`syncTopicPages`](#interface-syncTopicPages) | function | ×1 | ×0 | Makes the folder `dir` (absolute) hold exactly the pages of the whole tree, through the library's `syncPages`. | `packages/memory-store/ts/user_memory/pages.ts:25-27` |

<a id="interface-renderTopicPages"></a>

**`renderTopicPages`** · `packages/memory-store/ts/user_memory/pages.ts:17-22` · function · ×1 files · ×0 uses

```ts
export async function renderTopicPages(path: string | undefined, options: UserMemoryOptions): Promise<Map<string, string>>
```

One page per topic: the topic `path` and every topic below it, the whole tree without `path`. Key: `<topic path>.md`, value: the page's markdown.

<a id="interface-syncTopicPages"></a>

**`syncTopicPages`** · `packages/memory-store/ts/user_memory/pages.ts:25-27` · function · ×1 files · ×0 uses

```ts
export async function syncTopicPages(dir: string, options: UserMemoryOptions): Promise<SyncResult>
```

Makes the folder `dir` (absolute) hold exactly the pages of the whole tree, through the library's `syncPages`.
