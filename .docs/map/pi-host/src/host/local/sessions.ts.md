# `pi-host/src/host/local/sessions.ts`

Pi's JSONL session files on this machine: metadata scan, listing per cwd or across cwds, lookup by id, archive and…

## Directory

- [`pi-host/src/host/local/`](../local.md)

## Imports

- [`pi-host/src/host/index.ts`](../index.ts.md)
- [`pi-host/src/host/local/lock.ts`](lock.ts.md)
- [`pi-host/src/host/local/paths.ts`](paths.ts.md)
- [`pi-host/src/host/local/state.ts`](state.ts.md)

## Imported by

- [`pi-host/src/host/local/delete-turn.ts`](delete-turn.ts.md)
- [`pi-host/src/host/local/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`deleteSession`](#interface-deleteSession) | function | ×1 | ×1 | Remove a session file and its sidecar. Like a move it holds the session's flock, so a spawn and a delete exclude each… | `pi-host/src/host/local/sessions.ts:364-381` |
| [`findSession`](#interface-findSession) | function | ×1 | ×1 | Path of the session file with Pi session id `sessionId` (`&lt;timestamp>_&lt;id>.jsonl`): live root first, then the factory… | `pi-host/src/host/local/sessions.ts:306-322` |
| [`forgetSummary`](#interface-forgetSummary) | function | ×1 | ×1 | Drop a session file's cached summary (a rewrite must not leave its old first message in memory). | `pi-host/src/host/local/sessions.ts:34-36` |
| [`listSessions`](#interface-listSessions) | function | ×1 | ×2 | Sessions of `cwd` (every cwd when null), newest first: live ones from the live root, archived ones from the archive… | `pi-host/src/host/local/sessions.ts:249-261` |
| [`moveSession`](#interface-moveSession) | function | ×1 | ×1 | Move a session file and its sidecar between the live and archive roots. The move holds the session's flock, the one… | `pi-host/src/host/local/sessions.ts:329-358` |
| [`readEntries`](#interface-readEntries) | function | ×1 | ×1 | Entries of a session file in append order (the header line excluded), the last one the leaf. | `pi-host/src/host/local/sessions.ts:384-402` |
| [`sessionMeta`](#interface-sessionMeta) | function | ×1 | ×1 | Metadata of a session file, undefined when it is missing or not a Pi session. | `pi-host/src/host/local/sessions.ts:226-238` |

<a id="interface-deleteSession"></a>

**`deleteSession`** · `pi-host/src/host/local/sessions.ts:364-381` · function · ×1 files · ×1 uses

```ts
export async function deleteSession(sessionPath: string): Promise<DeleteResult>
```

Remove a session file and its sidecar. Like a move it holds the session's flock, so a spawn and a delete exclude
each other.

<a id="interface-findSession"></a>

**`findSession`** · `pi-host/src/host/local/sessions.ts:306-322` · function · ×1 files · ×1 uses

```ts
export async function findSession(sessionId: string): Promise<string | undefined>
```

Path of the session file with Pi session id `sessionId` (`<timestamp>_<id>.jsonl`): live root first, then the factory
task sessions, the wave agents' sessions (two levels down) and the archive root.

<a id="interface-forgetSummary"></a>

**`forgetSummary`** · `pi-host/src/host/local/sessions.ts:34-36` · function · ×1 files · ×1 uses

```ts
export function forgetSummary(sessionPath: string): void
```

Drop a session file's cached summary (a rewrite must not leave its old first message in memory).

<a id="interface-listSessions"></a>

**`listSessions`** · `pi-host/src/host/local/sessions.ts:249-261` · function · ×1 files · ×2 uses

```ts
export async function listSessions(cwd: string | null, archived: boolean): Promise<SessionMeta[]>
```

Sessions of `cwd` (every cwd when null), newest first: live ones from the live root, archived ones from the archive
root. Never one of the factory root.

<a id="interface-moveSession"></a>

**`moveSession`** · `pi-host/src/host/local/sessions.ts:329-358` · function · ×1 files · ×1 uses

```ts
export async function moveSession(sessionPath: string, toArchive: boolean): Promise<MoveResult>
```

Move a session file and its sidecar between the live and archive roots. The move holds the session's flock, the
one taken before a child starts, so a spawn and an archive exclude each other. A factory-root session is never
archived (`factory`).

<a id="interface-readEntries"></a>

**`readEntries`** · `pi-host/src/host/local/sessions.ts:384-402` · function · ×1 files · ×1 uses

```ts
export async function readEntries(sessionPath: string): Promise<SessionEntries>
```

Entries of a session file in append order (the header line excluded), the last one the leaf.

<a id="interface-sessionMeta"></a>

**`sessionMeta`** · `pi-host/src/host/local/sessions.ts:226-238` · function · ×1 files · ×1 uses

```ts
export async function sessionMeta(sessionPath: string): Promise<SessionMeta | undefined>
```

Metadata of a session file, undefined when it is missing or not a Pi session.
