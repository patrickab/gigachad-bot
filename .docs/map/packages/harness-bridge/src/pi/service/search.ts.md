# `packages/harness-bridge/src/pi/service/search.ts`

Finds the sessions whose conversation contains a text, newest first.

Consumes:
- The catalogue's list of session files, terminal sessions included
- The conversation as the transcript shows it, so abandoned branches and internal records never match

Provides:
- At most one match per session: its first matching user or assistant text, with a snippet and the item's id

Invariants:
- The raw text check must fold case as the item match does and look for the query as JSON writes it, else it would drop matches

Facts:
- Nothing is indexed: every search reads the files again and parses only those whose raw text holds the query
- Eight whole files at a time are held as text, whatever their size, so memory peaks with the largest session files
- A file whose raw text matches is read a second time through the shared cache of parsed files, so a search can push files in use out of it
- A raw match in a tool output still costs a full parse, although only user and assistant texts count
- A search for a text no session holds took about 2.5 s over 4135 files of 2.3 GB, by the file's own measurement
- A session running a turn here skips the raw check, because its live conversation can be ahead of the file
- A file that vanishes during the search is no match; any other read error fails the whole search
- The query is literal, 2 to 200 characters, and at most 50 matches are returned

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SEARCH_METHODS`](#interface-SEARCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/search.ts:27-29` |
| [`SearchInput`](#interface-SearchInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/search.ts:31` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/search.ts:49` |

<a id="interface-SEARCH_METHODS"></a>

**`SEARCH_METHODS`** · `packages/harness-bridge/src/pi/service/search.ts:27-29` · constant · ×1 files · ×1 uses

```ts
export const SEARCH_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-SearchInput"></a>

**`SearchInput`** · `packages/harness-bridge/src/pi/service/search.ts:31` · type · ×1 files · ×1 uses

```ts
export type SearchInput
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/search.ts:49` · unknown · ×1 files · ×1 uses
