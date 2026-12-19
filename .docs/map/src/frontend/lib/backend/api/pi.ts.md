# `src/frontend/lib/backend/api/pi.ts`

Pi agent routes: repositories and pi-host sessions (`backend/routes/pi.py`).

## Directory

- [`src/frontend/lib/backend/api/`](../api.md)

## Imports

- [`src/frontend/lib/backend/api/http.ts`](http.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../urls.ts.md)

## Imported by

- [`src/frontend/lib/backend/api/index.ts`](index.ts.md)
- [`src/frontend/lib/backend/api/workbench.ts`](workbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiSessionInfo`](#interface-PiSessionInfo) | interface | ×8 | ×43 | One Pi session file as pi-host reports it, ISO timestamps. | `src/frontend/lib/backend/api/pi.ts:18-39` |
| [`PiRepository`](#interface-PiRepository) | interface | ×5 | ×13 |  | `src/frontend/lib/backend/api/pi.ts:5-8` |
| [`PiSessionOptions`](#interface-PiSessionOptions) | interface | ×4 | ×6 | Model and thinking level a new session starts with, Pi's defaults when omitted. | `src/frontend/lib/backend/api/pi.ts:51-56` |
| [`fetchPiSessionEntries`](#interface-fetchPiSessionEntries) | function | ×3 | ×3 | The persisted entries of a session, read from its file: no child attaches. `turns` keeps only the active branch's last… | `src/frontend/lib/backend/api/pi.ts:201-204` |
| [`PiFileScope`](#interface-PiFileScope) | type | ×2 | ×4 | Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd). | `src/frontend/lib/backend/api/pi.ts:45` |
| [`PiSessionMatch`](#interface-PiSessionMatch) | interface | ×2 | ×8 | One hit in a session: the `ordinal`th match (text order) in the user or assistant text of entry `entryId`, with the… | `src/frontend/lib/backend/api/pi.ts:59-66` |
| [`archivePiSession`](#interface-archivePiSession) | function | ×2 | ×3 | Move a session file into the archive (M9). | `src/frontend/lib/backend/api/pi.ts:168-171` |
| [`closePiSession`](#interface-closePiSession) | function | ×2 | ×3 | Stop the session's Pi child, its file stays. | `src/frontend/lib/backend/api/pi.ts:145-147` |
| [`fetchPiSessions`](#interface-fetchPiSessions) | function | ×2 | ×3 | Sessions newest first: of `repo`, of every repo when omitted, the archived ones with `archived`. | `src/frontend/lib/backend/api/pi.ts:88-95` |
| [`PiLiveStatus`](#interface-PiLiveStatus) | interface | ×1 | ×1 | Live child of a session: whether a run streams, waits on a dialog, and how many clients watch. | `src/frontend/lib/backend/api/pi.ts:11-15` |
| [`PiProfile`](#interface-PiProfile) | type | ×1 | ×3 | What a session runs as: a coding agent in a repo, or a workbench chat about one document. | `src/frontend/lib/backend/api/pi.ts:42` |
| [`PiSearchHit`](#interface-PiSearchHit) | interface | ×1 | ×1 | A session matching a search, with the matched text and the entry it sits in, and its best few hits (pi-host `GET… | `src/frontend/lib/backend/api/pi.ts:69-74` |
| [`PiSessionEntries`](#interface-PiSessionEntries) | interface | ×1 | ×1 | Every entry of a session in append order, all branches, and the current leaf: pi's `get_entries` shape. | `src/frontend/lib/backend/api/pi.ts:195-198` |
| [`PiSessionEntry`](#interface-PiSessionEntry) | interface | ×1 | ×1 | A persisted session entry (pi docs `session-format.md`), its type-specific fields untyped. | `src/frontend/lib/backend/api/pi.ts:186-192` |
| [`deletePiSession`](#interface-deletePiSession) | function | ×1 | ×1 | Delete a session file for good. | `src/frontend/lib/backend/api/pi.ts:140-142` |
| [`deletePiTurn`](#interface-deletePiTurn) | function | ×1 | ×1 | Delete the turn that `entryId` (a user prompt) starts for good: `through: "turn"` that turn, `"end"` it and every later… | `src/frontend/lib/backend/api/pi.ts:154-165` |
| [`fetchPiFiles`](#interface-fetchPiFiles) | function | ×1 | ×1 | Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion. | `src/frontend/lib/backend/api/pi.ts:109-113` |
| [`fetchPiPackages`](#interface-fetchPiPackages) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/pi.ts:225-227` |
| [`fetchPiRepositories`](#interface-fetchPiRepositories) | function | ×1 | ×1 | Git checkouts directly under `~/git` a Pi session may start in. | `src/frontend/lib/backend/api/pi.ts:83-85` |
| [`fetchPiSessionMatches`](#interface-fetchPiSessionMatches) | function | ×1 | ×1 | The best `limit` hits of one session's transcript for `query`, best first. | `src/frontend/lib/backend/api/pi.ts:104-106` |
| [`fetchPiSettings`](#interface-fetchPiSettings) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/pi.ts:211-213` |
| [`openPiSession`](#interface-openPiSession) | function | ×1 | ×5 | Spawn a session in `repo`, or get the already-live one. A 409 rejects with an ApiError whose `code` and `message` are… | `src/frontend/lib/backend/api/pi.ts:128-137` |
| [`pastePiVideo`](#interface-pastePiVideo) | function | ×1 | ×1 | Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`). | `src/frontend/lib/backend/api/pi.ts:116-119` |
| [`pinPiSession`](#interface-pinPiSession) | function | ×1 | ×1 | Pin or unpin a session: pinned ones are never evicted or archived automatically (M20). | `src/frontend/lib/backend/api/pi.ts:180-183` |
| [`restorePiSession`](#interface-restorePiSession) | function | ×1 | ×1 | Move an archived session file back (M9). | `src/frontend/lib/backend/api/pi.ts:174-177` |
| [`savePiSettings`](#interface-savePiSettings) | function | ×1 | ×1 |  | `src/frontend/lib/backend/api/pi.ts:215-217` |
| [`searchPiSessions`](#interface-searchPiSessions) | function | ×1 | ×1 | Sessions of every repo whose entries match `query`, best first. | `src/frontend/lib/backend/api/pi.ts:98-101` |
| [`PiInstalledPackage`](#interface-PiInstalledPackage) | interface | ×0 | ×0 | A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source. | `src/frontend/lib/backend/api/pi.ts:220-223` |
| [`PiResume`](#interface-PiResume) | type | ×0 | ×0 | How a session opens: a fresh one, a given session file, or a fork of a file at an entry (D11). | `src/frontend/lib/backend/api/pi.ts:48` |
| [`PiSessionMatches`](#interface-PiSessionMatches) | interface | ×0 | ×0 | A session's ranked hits for a query, `total` counting those beyond the `limit` asked. | `src/frontend/lib/backend/api/pi.ts:77-80` |
| [`PiSettings`](#interface-PiSettings) | interface | ×0 | ×0 | pi-host's settings: reopen the runs a pi-host crash or reboot interrupted. | `src/frontend/lib/backend/api/pi.ts:207-209` |

<a id="interface-PiSessionInfo"></a>

**`PiSessionInfo`** · `src/frontend/lib/backend/api/pi.ts:18-39` · interface · ×8 files · ×43 uses

```ts
export interface PiSessionInfo
```

One Pi session file as pi-host reports it, ISO timestamps.

<a id="interface-PiRepository"></a>

**`PiRepository`** · `src/frontend/lib/backend/api/pi.ts:5-8` · interface · ×5 files · ×13 uses

```ts
export interface PiRepository
```

<a id="interface-PiSessionOptions"></a>

**`PiSessionOptions`** · `src/frontend/lib/backend/api/pi.ts:51-56` · interface · ×4 files · ×6 uses

```ts
export interface PiSessionOptions
```

Model and thinking level a new session starts with, Pi's defaults when omitted.

<a id="interface-fetchPiSessionEntries"></a>

**`fetchPiSessionEntries`** · `src/frontend/lib/backend/api/pi.ts:201-204` · function · ×3 files · ×3 uses

```ts
export async function fetchPiSessionEntries(sessionId: string, options: { turns?: number } = {}): Promise<PiSessionEntries>
```

The persisted entries of a session, read from its file: no child attaches. `turns` keeps only the active branch's last ones.

<a id="interface-PiFileScope"></a>

**`PiFileScope`** · `src/frontend/lib/backend/api/pi.ts:45` · type · ×2 files · ×4 uses

```ts
export type PiFileScope
```

Where `@` completion finds files: a checkout under `~/git` by name, or an absolute folder (a workbench chat's cwd).

<a id="interface-PiSessionMatch"></a>

**`PiSessionMatch`** · `src/frontend/lib/backend/api/pi.ts:59-66` · interface · ×2 files · ×8 uses

```ts
export interface PiSessionMatch
```

One hit in a session: the `ordinal`th match (text order) in the user or assistant text of entry `entryId`, with the text around it.

<a id="interface-archivePiSession"></a>

**`archivePiSession`** · `src/frontend/lib/backend/api/pi.ts:168-171` · function · ×2 files · ×3 uses

```ts
export async function archivePiSession(sessionId: string): Promise<PiSessionInfo>
```

Move a session file into the archive (M9).

<a id="interface-closePiSession"></a>

**`closePiSession`** · `src/frontend/lib/backend/api/pi.ts:145-147` · function · ×2 files · ×3 uses

```ts
export function closePiSession(sessionId: string): Promise<void>
```

Stop the session's Pi child, its file stays.

<a id="interface-fetchPiSessions"></a>

**`fetchPiSessions`** · `src/frontend/lib/backend/api/pi.ts:88-95` · function · ×2 files · ×3 uses

```ts
export async function fetchPiSessions(repo?: string, options: { archived?: boolean } = {}): Promise<PiSessionInfo[]>
```

Sessions newest first: of `repo`, of every repo when omitted, the archived ones with `archived`.

<a id="interface-PiLiveStatus"></a>

**`PiLiveStatus`** · `src/frontend/lib/backend/api/pi.ts:11-15` · interface · ×1 files · ×1 uses

```ts
export interface PiLiveStatus
```

Live child of a session: whether a run streams, waits on a dialog, and how many clients watch.

<a id="interface-PiProfile"></a>

**`PiProfile`** · `src/frontend/lib/backend/api/pi.ts:42` · type · ×1 files · ×3 uses

```ts
export type PiProfile
```

What a session runs as: a coding agent in a repo, or a workbench chat about one document.

<a id="interface-PiSearchHit"></a>

**`PiSearchHit`** · `src/frontend/lib/backend/api/pi.ts:69-74` · interface · ×1 files · ×1 uses

```ts
export interface PiSearchHit
```

A session matching a search, with the matched text and the entry it sits in, and its best few hits (pi-host `GET /search`, M24).

<a id="interface-PiSessionEntries"></a>

**`PiSessionEntries`** · `src/frontend/lib/backend/api/pi.ts:195-198` · interface · ×1 files · ×1 uses

```ts
export interface PiSessionEntries
```

Every entry of a session in append order, all branches, and the current leaf: pi's `get_entries` shape.

<a id="interface-PiSessionEntry"></a>

**`PiSessionEntry`** · `src/frontend/lib/backend/api/pi.ts:186-192` · interface · ×1 files · ×1 uses

```ts
export interface PiSessionEntry
```

A persisted session entry (pi docs `session-format.md`), its type-specific fields untyped.

<a id="interface-deletePiSession"></a>

**`deletePiSession`** · `src/frontend/lib/backend/api/pi.ts:140-142` · function · ×1 files · ×1 uses

```ts
export function deletePiSession(sessionId: string): Promise<void>
```

Delete a session file for good.

<a id="interface-deletePiTurn"></a>

**`deletePiTurn`** · `src/frontend/lib/backend/api/pi.ts:154-165` · function · ×1 files · ×1 uses

```ts
export async function deletePiTurn(sessionId: string, entryId: string, through: "turn" | "end"): Promise<{ removedEntries: number; notRemoved: string[] }>
```

Delete the turn that `entryId` (a user prompt) starts for good: `through: "turn"` that turn, `"end"` it and every later one.
`notRemoved`: the pastes and media files a cleanup after the rewrite could not remove, still on disk.
A 409 rejects with an ApiError whose `code` and `message` are the reason: `"running" | "compacted" | "locked" | "changed"`.

<a id="interface-fetchPiFiles"></a>

**`fetchPiFiles`** · `src/frontend/lib/backend/api/pi.ts:109-113` · function · ×1 files · ×1 uses

```ts
export async function fetchPiFiles(scope: PiFileScope): Promise<string[]>
```

Up to 500 files of `scope`, unranked (the UI ranks them, K6), for `@` completion.

<a id="interface-fetchPiPackages"></a>

**`fetchPiPackages`** · `src/frontend/lib/backend/api/pi.ts:225-227` · function · ×1 files · ×1 uses

```ts
export async function fetchPiPackages(signal?: AbortSignal): Promise<PiInstalledPackage[]>
```

<a id="interface-fetchPiRepositories"></a>

**`fetchPiRepositories`** · `src/frontend/lib/backend/api/pi.ts:83-85` · function · ×1 files · ×1 uses

```ts
export async function fetchPiRepositories(): Promise<PiRepository[]>
```

Git checkouts directly under `~/git` a Pi session may start in.

<a id="interface-fetchPiSessionMatches"></a>

**`fetchPiSessionMatches`** · `src/frontend/lib/backend/api/pi.ts:104-106` · function · ×1 files · ×1 uses

```ts
export async function fetchPiSessionMatches(sessionId: string, query: string, limit = 100, signal?: AbortSignal): Promise<PiSessionMatches>
```

The best `limit` hits of one session's transcript for `query`, best first.

<a id="interface-fetchPiSettings"></a>

**`fetchPiSettings`** · `src/frontend/lib/backend/api/pi.ts:211-213` · function · ×1 files · ×1 uses

```ts
export async function fetchPiSettings(signal?: AbortSignal): Promise<PiSettings>
```

<a id="interface-openPiSession"></a>

**`openPiSession`** · `src/frontend/lib/backend/api/pi.ts:128-137` · function · ×1 files · ×5 uses

```ts
export async function openPiSession(repo: string, resume: PiResume, options: PiSessionOptions = {}): Promise<PiSessionInfo>
```

Spawn a session in `repo`, or get the already-live one.
A 409 rejects with an ApiError whose `code` and `message` are pi-host's reason: `"held"` (another Pi process, e.g. a terminal, holds the
session; with `takeover` instead `"holder_running"` when it is in a turn, `"holder_unknown"` when it does not say,
`"holder_alive"` when it did not exit), `"locked"`, `"profile_mismatch"`, `"archived"`, `"factory"`.
Resuming a session file is safe to repeat, so it waits out a restarting backend. A new session or a fork is sent once.

<a id="interface-pastePiVideo"></a>

**`pastePiVideo`** · `src/frontend/lib/backend/api/pi.ts:116-119` · function · ×1 files · ×1 uses

```ts
export async function pastePiVideo(video: File, scope: PiFileScope): Promise<string>
```

Store `video` in `.pi/pastes/` of `scope`'s folder, resolves to its path relative to that folder (what follows `@`).

<a id="interface-pinPiSession"></a>

**`pinPiSession`** · `src/frontend/lib/backend/api/pi.ts:180-183` · function · ×1 files · ×1 uses

```ts
export async function pinPiSession(sessionId: string, pinned: boolean): Promise<PiSessionInfo>
```

Pin or unpin a session: pinned ones are never evicted or archived automatically (M20).

<a id="interface-restorePiSession"></a>

**`restorePiSession`** · `src/frontend/lib/backend/api/pi.ts:174-177` · function · ×1 files · ×1 uses

```ts
export async function restorePiSession(sessionId: string): Promise<PiSessionInfo>
```

Move an archived session file back (M9).

<a id="interface-savePiSettings"></a>

**`savePiSettings`** · `src/frontend/lib/backend/api/pi.ts:215-217` · function · ×1 files · ×1 uses

```ts
export async function savePiSettings(settings: PiSettings): Promise<void>
```

<a id="interface-searchPiSessions"></a>

**`searchPiSessions`** · `src/frontend/lib/backend/api/pi.ts:98-101` · function · ×1 files · ×1 uses

```ts
export async function searchPiSessions(query: string, signal?: AbortSignal): Promise<PiSearchHit[]>
```

Sessions of every repo whose entries match `query`, best first.

<a id="interface-PiInstalledPackage"></a>

**`PiInstalledPackage`** · `src/frontend/lib/backend/api/pi.ts:220-223` · interface · ×0 files · ×0 uses

```ts
export interface PiInstalledPackage
```

A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source.

<a id="interface-PiResume"></a>

**`PiResume`** · `src/frontend/lib/backend/api/pi.ts:48` · type · ×0 files · ×0 uses

```ts
export type PiResume
```

How a session opens: a fresh one, a given session file, or a fork of a file at an entry (D11).

<a id="interface-PiSessionMatches"></a>

**`PiSessionMatches`** · `src/frontend/lib/backend/api/pi.ts:77-80` · interface · ×0 files · ×0 uses

```ts
export interface PiSessionMatches
```

A session's ranked hits for a query, `total` counting those beyond the `limit` asked.

<a id="interface-PiSettings"></a>

**`PiSettings`** · `src/frontend/lib/backend/api/pi.ts:207-209` · interface · ×0 files · ×0 uses

```ts
export interface PiSettings
```

pi-host's settings: reopen the runs a pi-host crash or reboot interrupted.
