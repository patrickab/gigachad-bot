# `packages/memory-store/ts/user_memory/pages.ts`

Renders the user memory as markdown pages for a person to read, one page per topic, and syncs them to a folder.

Rendering happens only on call: editing the memory does not refresh the pages.

Consumes:
- The topic tree and topic reads
- The package's page sync, which writes the folder

Provides:
- A map from `<topic path>.md` to the page text, for the whole tree or one subtree
- A folder made to hold exactly the pages of the whole tree

Invariants:
- The same store gives the same bytes: a page holds nothing that changes between two renders
- Links are relative to the page, so the folder can be moved whole

Facts:
- Fact texts are inserted verbatim, so markdown inside a fact is rendered as markdown

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md)

## Imported by

- [`packages/memory-store/ts/user_memory/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderTopicPages`](#interface-renderTopicPages) | function | ×1 | ×0 | One page per topic: the topic `path` and every topic below it, the whole tree without `path`. Key: `&lt;topic path>.md`,… | `packages/memory-store/ts/user_memory/pages.ts:16-21` |
| [`syncTopicPages`](#interface-syncTopicPages) | function | ×1 | ×0 | Makes the folder `dir` (absolute) hold exactly the pages of the whole tree, through the library's `syncPages`. | `packages/memory-store/ts/user_memory/pages.ts:24-26` |

<a id="interface-renderTopicPages"></a>

**`renderTopicPages`** · `packages/memory-store/ts/user_memory/pages.ts:16-21` · function · ×1 files · ×0 uses

```ts
export async function renderTopicPages(path: string | undefined, options: UserMemoryOptions): Promise<Map<string, string>>
```

One page per topic: the topic `path` and every topic below it, the whole tree without `path`. Key: `<topic path>.md`, value: the page's markdown.

<a id="interface-syncTopicPages"></a>

**`syncTopicPages`** · `packages/memory-store/ts/user_memory/pages.ts:24-26` · function · ×1 files · ×0 uses

```ts
export async function syncTopicPages(dir: string, options: UserMemoryOptions): Promise<SyncResult>
```

Makes the folder `dir` (absolute) hold exactly the pages of the whole tree, through the library's `syncPages`.
