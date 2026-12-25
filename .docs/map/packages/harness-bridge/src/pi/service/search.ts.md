# `packages/harness-bridge/src/pi/service/search.ts`

Finds the sessions whose conversation contains a text, newest first.

Consumes:
- The catalogue's list of session files, terminal sessions included
- Pi's session files, read and parsed here instead of through the service's shared cache of parsed files, so a search evicts nothing sessions in use need
- The live conversation of a session running a turn here, because it can be ahead of the file

Provides:
- At most one match per session: its first matching user or assistant text on the active branch, with a snippet and the item's id
- A search restricted to a workspace or to named sessions, narrowed before the match limit applies; an empty list of sessions matches nothing
- Memory of one search bounded by the largest file that passes the raw check plus about 64 Mi characters of parsed text awaiting collection, not by the number of files or matches

Invariants:
- The raw text check must fold case as the item match does and look for the query as JSON writes it, else it would drop matches
- Read windows must overlap by the most UTF-8 bytes a match can take, which can exceed the query's own bytes: `k` also matches the 3-byte Kelvin sign
- Files of one search that pass the raw check are parsed one after another, never at once

State:
- A process-wide count of the text parsed since the last forced garbage collection

Facts:
- A caller that filters the matches itself loses older sessions to the limit: it has to name the wanted sessions in the search
- The forced garbage collection is needed: without it parsed files pile up to over 1 GB before the runtime frees them
- The collection blocks the service, so it runs only after more than 64 Mi characters of parsed text
- Nothing is indexed: every search reads the files again
- A raw match in a tool output still costs a parse of the file, but not the building of its transcript items
- A file that vanishes during the search is no match; any other read error fails the whole search
- The query is literal, 2 to 200 characters, and at most 50 matches are returned

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SEARCH_METHODS`](#interface-SEARCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/search.ts:34-36` |
| [`SearchInput`](#interface-SearchInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/search.ts:38` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/search.ts:65` |
| [`SCAN_WINDOW_BYTES`](#interface-SCAN_WINDOW_BYTES) | constant | ×0 | ×0 | The part of a file checked at once. | `packages/harness-bridge/src/pi/service/search.ts:48` |

<a id="interface-SEARCH_METHODS"></a>

**`SEARCH_METHODS`** · `packages/harness-bridge/src/pi/service/search.ts:34-36` · constant · ×1 files · ×1 uses

```ts
export const SEARCH_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-SearchInput"></a>

**`SearchInput`** · `packages/harness-bridge/src/pi/service/search.ts:38` · type · ×1 files · ×1 uses

```ts
export type SearchInput
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/search.ts:65` · unknown · ×1 files · ×1 uses

<a id="interface-SCAN_WINDOW_BYTES"></a>

**`SCAN_WINDOW_BYTES`** · `packages/harness-bridge/src/pi/service/search.ts:48` · constant · ×0 files · ×0 uses

```ts
export const SCAN_WINDOW_BYTES
```

The part of a file checked at once.
