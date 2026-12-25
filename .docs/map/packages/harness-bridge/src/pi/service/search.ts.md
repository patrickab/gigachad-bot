# `packages/harness-bridge/src/pi/service/search.ts`

Finds the sessions whose conversation contains a text, newest first.

Consumes:
- The catalogue's list of session files, terminal sessions included
- ripgrep (`rg`) on the service's PATH, which names the session files whose raw text holds the query
- Pi's session files, parsed here instead of through the service's shared cache of parsed files, so a search evicts nothing sessions in use need
- The live conversation of a session running a turn here, because it can be ahead of the file

Provides:
- At most one match per session: its first matching user or assistant text on the active branch, with a snippet and the item's id
- A search restricted to a workspace or to named sessions, narrowed before the match limit applies; an empty list of sessions matches nothing
- A search error `unavailable` naming rg when rg is missing or fails on anything but a vanished file

Invariants:
- The rg check must never drop a file the item match would find: files passed by name, --text, --no-config, case-folded fixed string as JSON writes it, after `--`
- rg is never run without files, else it searches the working directory
- Which sessions run a turn is asked once before rg runs, so a turn ending meanwhile drops no session
- Files that pass the raw check are parsed one after another, never at once

State:
- A process-wide count of the text parsed since the last forced garbage collection

Facts:
- rg exits with status 2 for a vanished file too: the search accepts it only when every error line ends in `(os error 2)`
- rg 16.0.0 folds no case for 56 letters of Unicode 16 and 17, which the JavaScript match does: accepted gap
- The forced garbage collection is needed: without it parsed files pile up to over 1 GB before the runtime frees them; it blocks the service, so it runs only past 64 Mi characters
- A raw match in a tool output still costs a parse of the file, but not the building of its transcript items
- A caller that filters the matches itself loses older sessions to the limit: it has to name the wanted sessions in the search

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
| [`SEARCH_METHODS`](#interface-SEARCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/search.ts:39-41` |
| [`SearchInput`](#interface-SearchInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/search.ts:43` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/search.ts:71` |

<a id="interface-SEARCH_METHODS"></a>

**`SEARCH_METHODS`** · `packages/harness-bridge/src/pi/service/search.ts:39-41` · constant · ×1 files · ×1 uses

```ts
export const SEARCH_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-SearchInput"></a>

**`SearchInput`** · `packages/harness-bridge/src/pi/service/search.ts:43` · type · ×1 files · ×1 uses

```ts
export type SearchInput
```

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/search.ts:71` · unknown · ×1 files · ×1 uses
