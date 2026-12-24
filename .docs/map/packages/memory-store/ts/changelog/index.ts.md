# `packages/memory-store/ts/changelog/index.ts`

Library entry of the changelog plugin, published as `memory-store/changelog`: what each landing of a repository…

## Directory

- [`packages/memory-store/ts/changelog/`](../changelog.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ENTRY_MAX_CHARS`](#interface-ENTRY_MAX_CHARS) | constant | ×0 | ×0 | The longest text taken: an entry is a few bullets with details folded. | `packages/memory-store/ts/changelog/index.ts:20` |
| [`LandedEntry`](#interface-LandedEntry) | type | ×0 | ×0 | A landing in the log, with the commit it landed as. | `packages/memory-store/ts/changelog/index.ts:17` |
| [`Landing`](#interface-Landing) | type | ×0 | ×0 | One landing: `title` its commit's title, `text` markdown (may be empty), `origin` what made it, for a reader. | `packages/memory-store/ts/changelog/index.ts:15` |
| [`entryText`](#interface-entryText) | function | ×0 | ×0 | A model's text as an entry's body, "" for one that is blank or longer than `ENTRY_MAX_CHARS`. Headings of the levels… | `packages/memory-store/ts/changelog/index.ts:43-64` |
| [`recordLandings`](#interface-recordLandings) | function | ×0 | ×0 | Appends `entries` (oldest first) to the log of the repository's store, created when missing. | `packages/memory-store/ts/changelog/index.ts:97-101` |
| [`renderChangelog`](#interface-renderChangelog) | function | ×0 | ×0 | The newest `limit` landings of the log as markdown; "" for a repository without any. | `packages/memory-store/ts/changelog/index.ts:104-113` |
| [`withLandings`](#interface-withLandings) | function | ×0 | ×0 | `file` (a changelog file's text, null: none yet) with `landings` (oldest first) on top of the day `at`. Throws… | `packages/memory-store/ts/changelog/index.ts:81-90` |

<a id="interface-ENTRY_MAX_CHARS"></a>

**`ENTRY_MAX_CHARS`** · `packages/memory-store/ts/changelog/index.ts:20` · constant · ×0 files · ×0 uses

```ts
export const ENTRY_MAX_CHARS
```

The longest text taken: an entry is a few bullets with details folded.

<a id="interface-LandedEntry"></a>

**`LandedEntry`** · `packages/memory-store/ts/changelog/index.ts:17` · type · ×0 files · ×0 uses

```ts
export type LandedEntry
```

A landing in the log, with the commit it landed as.

<a id="interface-Landing"></a>

**`Landing`** · `packages/memory-store/ts/changelog/index.ts:15` · type · ×0 files · ×0 uses

```ts
export type Landing
```

One landing: `title` its commit's title, `text` markdown (may be empty), `origin` what made it, for a reader.

<a id="interface-entryText"></a>

**`entryText`** · `packages/memory-store/ts/changelog/index.ts:43-64` · function · ×0 files · ×0 uses

```ts
export function entryText(raw: string): string
```

A model's text as an entry's body, "" for one that is blank or longer than `ENTRY_MAX_CHARS`. Headings of the
levels the changelog uses become `###`; a code fence or `<details>` left open is closed;
an HTML comment, which left open hides all below it, shows as text. Code keeps its text.

<a id="interface-recordLandings"></a>

**`recordLandings`** · `packages/memory-store/ts/changelog/index.ts:97-101` · function · ×0 files · ×0 uses

```ts
export async function recordLandings(store: string, entries: readonly LandedEntry[], options: StoreOptions = {}): Promise<void>
```

Appends `entries` (oldest first) to the log of the repository's store, created when missing.

<a id="interface-renderChangelog"></a>

**`renderChangelog`** · `packages/memory-store/ts/changelog/index.ts:104-113` · function · ×0 files · ×0 uses

```ts
export async function renderChangelog(store: string, limit: number, options: StoreOptions = {}): Promise<string>
```

The newest `limit` landings of the log as markdown; "" for a repository without any.

<a id="interface-withLandings"></a>

**`withLandings`** · `packages/memory-store/ts/changelog/index.ts:81-90` · function · ×0 files · ×0 uses

```ts
export function withLandings(file: string | null, landings: readonly Landing[], at = new Date()): string
```

`file` (a changelog file's text, null: none yet) with `landings` (oldest first) on top of the day `at`. Throws
`refused` for a file this plugin did not start.
