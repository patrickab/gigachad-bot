# `packages/memory-store/ts/changelog/index.ts`

Changelog library: records what each merge into a repository changed, as a log and as a markdown file.
Entry: Library import `memory-store/changelog`

A landing is one merge onto a repository's branch. The agent factory's merge step hands in the texts and commits; this library keeps them in an append-only log for viewing and inserts them into the text of the repository's committed changelog file. It calls no model and knows nothing of git.

Consumes:
- Landing titles, texts, origins and commits from the caller
- The append-only log and store creation of the memory-store core

Provides:
- A repository's newest landings as markdown, grouped by day, newest first
- The text of a changelog file with new landings on top of today's section; the caller writes the file
- Cleaning of a model-written text: a line starting with `#` or `##` becomes a `###` heading, an open code fence or `<details>` is closed, an HTML comment shows as text; indented or underlined headings and other unclosed HTML pass unchanged

Invariants:
- The changelog file is only added to, never rebuilt from the log: a fresh clone has the file without the log
- A file that does not start with the marker line belongs to someone else and is refused
- Callers pass landings oldest first

State:
- `changelog.jsonl` in the repository's store under the memory-store root

Facts:
- Neither recording nor inserting cleans a text: the caller must run it through `entryText` first
- A text over 6000 characters is dropped whole, not shortened
- Days are calendar days in the machine's local time zone
- Only the log's rendering shows a landing's commit; the changelog file's entries carry none
- Changing the marker line would make every existing changelog file refused

## Directory

- [`packages/memory-store/ts/changelog/`](../changelog.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ENTRY_MAX_CHARS`](#interface-ENTRY_MAX_CHARS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/changelog/index.ts:13` |
| [`LandedEntry`](#interface-LandedEntry) | type | ×0 | ×0 | A landing in the log, with the commit it landed as. | `packages/memory-store/ts/changelog/index.ts:11` |
| [`Landing`](#interface-Landing) | type | ×0 | ×0 | One landing: `title` its commit's title, `text` markdown (may be empty), `origin` what made it, for a reader. | `packages/memory-store/ts/changelog/index.ts:9` |
| [`entryText`](#interface-entryText) | function | ×0 | ×0 | A model's text as an entry's body, "" when blank or longer than `ENTRY_MAX_CHARS`. Headings, comments and open blocks… | `packages/memory-store/ts/changelog/index.ts:34-55` |
| [`recordLandings`](#interface-recordLandings) | function | ×0 | ×0 | Appends `entries` (oldest first) to the log of the repository's store, created when missing. | `packages/memory-store/ts/changelog/index.ts:88-92` |
| [`renderChangelog`](#interface-renderChangelog) | function | ×0 | ×0 | The newest `limit` landings of the log as markdown; "" for a repository without any. | `packages/memory-store/ts/changelog/index.ts:95-104` |
| [`withLandings`](#interface-withLandings) | function | ×0 | ×0 | `file` (a changelog file's text, null: none yet) with `landings` (oldest first) on top of the day `at`. Throws… | `packages/memory-store/ts/changelog/index.ts:72-81` |

<a id="interface-ENTRY_MAX_CHARS"></a>

**`ENTRY_MAX_CHARS`** · `packages/memory-store/ts/changelog/index.ts:13` · constant · ×0 files · ×0 uses

```ts
export const ENTRY_MAX_CHARS
```

<a id="interface-LandedEntry"></a>

**`LandedEntry`** · `packages/memory-store/ts/changelog/index.ts:11` · type · ×0 files · ×0 uses

```ts
export type LandedEntry
```

A landing in the log, with the commit it landed as.

<a id="interface-Landing"></a>

**`Landing`** · `packages/memory-store/ts/changelog/index.ts:9` · type · ×0 files · ×0 uses

```ts
export type Landing
```

One landing: `title` its commit's title, `text` markdown (may be empty), `origin` what made it, for a reader.

<a id="interface-entryText"></a>

**`entryText`** · `packages/memory-store/ts/changelog/index.ts:34-55` · function · ×0 files · ×0 uses

```ts
export function entryText(raw: string): string
```

A model's text as an entry's body, "" when blank or longer than `ENTRY_MAX_CHARS`. Headings, comments and open
blocks outside code are defused so that they cannot break or hide the entries below.

<a id="interface-recordLandings"></a>

**`recordLandings`** · `packages/memory-store/ts/changelog/index.ts:88-92` · function · ×0 files · ×0 uses

```ts
export async function recordLandings(store: string, entries: readonly LandedEntry[], options: StoreOptions = {}): Promise<void>
```

Appends `entries` (oldest first) to the log of the repository's store, created when missing.

<a id="interface-renderChangelog"></a>

**`renderChangelog`** · `packages/memory-store/ts/changelog/index.ts:95-104` · function · ×0 files · ×0 uses

```ts
export async function renderChangelog(store: string, limit: number, options: StoreOptions = {}): Promise<string>
```

The newest `limit` landings of the log as markdown; "" for a repository without any.

<a id="interface-withLandings"></a>

**`withLandings`** · `packages/memory-store/ts/changelog/index.ts:72-81` · function · ×0 files · ×0 uses

```ts
export function withLandings(file: string | null, landings: readonly Landing[], at = new Date()): string
```

`file` (a changelog file's text, null: none yet) with `landings` (oldest first) on top of the day `at`. Throws
`refused` for a file the changelog did not start.
