# `pi-host/src/catalog`

?

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                    | Description |
| --------------------------------------- | --- |
| [`cache.ts`](catalog/cache.ts.md)       | How long a provider likely keeps a session's prompt cached. Providers report no cache lifetime, and Pi sends a long… |
| [`entries.ts`](catalog/entries.ts.md)   | `GET /sessions/:id/entries`: a session file's entries for a transcript shown without attaching (the picker preview). |
| [`index.ts`](catalog/index.ts.md)       | Catalog HTTP routes: session listing, search, archive/restore, pin, persisted entries, search hits of one session, and… |
| [`sessions.ts`](catalog/sessions.ts.md) | Contract `SessionInfo` (C5): a Host's session metadata plus pin, profile (G5) and live status. |

## Imports from

- [`pi-host/src/`](../src.md)
- [`pi-host/src/host/`](host.md)
- [`pi-host/src/supervisor/`](supervisor.md)

## Imported by

- [`pi-host/src/`](../src.md)
- [`pi-host/src/supervisor/`](supervisor.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionInfo`](catalog/sessions.ts.md#interface-SessionInfo) | re-export | ×1 | ×1 | from pi-host/src/catalog/sessions.ts | `pi-host/src/catalog/index.ts:16` |
| [`SessionInfo`](catalog/sessions.ts.md#interface-SessionInfo) | type | ×1 | ×1 |  | `pi-host/src/catalog/sessions.ts:11-36` |
| [`forgetEntries`](catalog/entries.ts.md#interface-forgetEntries) | function | ×1 | ×1 | Drop a session file's cached answers (a rewrite must not leave removed entries in memory). | `pi-host/src/catalog/entries.ts:25-27` |
| [`handleCatalog`](catalog/index.ts.md#interface-handleCatalog) | function | ×1 | ×1 | Route a Catalog request, undefined when the route is not the Catalog's. | `pi-host/src/catalog/index.ts:142-156` |
| [`sessionInfo`](catalog/sessions.ts.md#interface-sessionInfo) | re-export | ×1 | ×1 | from pi-host/src/catalog/sessions.ts | `pi-host/src/catalog/index.ts:16` |
| [`sessionInfo`](catalog/sessions.ts.md#interface-sessionInfo) | function | ×1 | ×1 | `SessionInfo` of a session file, undefined when it is missing or not a Pi session. | `pi-host/src/catalog/sessions.ts:65-68` |

**`SessionInfo`** · `pi-host/src/catalog/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`pi-host/src/catalog/sessions.ts`](catalog/sessions.ts.md#interface-SessionInfo)

**`SessionInfo`** · `pi-host/src/catalog/sessions.ts:11-36` · type · ×1 files · ×1 uses

```ts
export type SessionInfo
```

**`forgetEntries`** · `pi-host/src/catalog/entries.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function forgetEntries(sessionPath: string): void
```

Drop a session file's cached answers (a rewrite must not leave removed entries in memory).

**`handleCatalog`** · `pi-host/src/catalog/index.ts:142-156` · function · ×1 files · ×1 uses

```ts
export async function handleCatalog(request: Request, url: URL, live: LiveSessions, host: Host): Promise<Response | undefined>
```

Route a Catalog request, undefined when the route is not the Catalog's.

**`sessionInfo`** · `pi-host/src/catalog/index.ts:16` · re-export · ×1 files · ×1 uses

Defined in [`pi-host/src/catalog/sessions.ts`](catalog/sessions.ts.md#interface-sessionInfo)

**`sessionInfo`** · `pi-host/src/catalog/sessions.ts:65-68` · function · ×1 files · ×1 uses

```ts
export async function sessionInfo(host: Host, sessionPath: string, live: LiveSessions): Promise<SessionInfo | undefined>
```

`SessionInfo` of a session file, undefined when it is missing or not a Pi session.
