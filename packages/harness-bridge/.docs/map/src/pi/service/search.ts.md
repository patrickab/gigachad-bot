# `src/pi/service/search.ts`

Operation group of session search: first matching user or assistant text per session, newest first, no index.

Reads every candidate file's raw text and parses a session's conversation only when the raw text holds the query as JSON writes it. A session running a turn here is read from its live conversation. Nothing is indexed in stateDir.

Consumes:
- Sessions.sessionsOnDisk (catalogue listing)
- Sessions.conversationOf and runningTurnOf

Provides:
- service method sessions.search (SearchInput {query, workspace?, limit?})
- capability search

Invariants:
- query trimmed, 2 to 200 chars, at most 50 matches, else invalid_input
- matches only user and assistant item text of the active branch
- a file that vanishes between listing and read is no match; other read errors reject

Facts:
- header states about 2.5 s on 4135 real files (2.3 GB) for a query nothing holds
- reads 8 files at a time, stops once limit sessions matched

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/catalogue.ts`](../catalogue.ts.md)
- [`src/pi/files.ts`](../files.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SEARCH_METHODS`](#interface-SEARCH_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `src/pi/service/search.ts:26-28` |
| [`SearchInput`](#interface-SearchInput) | type | ×1 | ×1 |  | `src/pi/service/search.ts:30` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/search.ts:48` |

<a id="interface-SEARCH_METHODS"></a>

**`SEARCH_METHODS`** · `src/pi/service/search.ts:26-28` · constant · ×1 files · ×1 uses

```ts
export const SEARCH_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-SearchInput"></a>

**`SearchInput`** · `src/pi/service/search.ts:30` · type · ×1 files · ×1 uses

```ts
export type SearchInput
```

<a id="interface-default"></a>

**`default`** · `src/pi/service/search.ts:48` · unknown · ×1 files · ×1 uses
