# `src/pi/marks.ts`

Stores a Pi session's archived and pinned marks in stateDir, with their read side, write side and forgetting.

The service reads the marks to lay them over the catalogue's summaries; the marks group writes them for archive and pin, and deleting a session forgets them.

Consumes:
- stateDir of the service: the file <stateDir>/marks.json

Provides:
- readMarks(stateDir): one read of the file, a lookup answering unmarked for unknown sessions
- markSession(stateDir, id, partial marks): sets the given marks, keeps the others
- forgetMarks(stateDir, id): drops every mark of one session

Invariants:
- Marks live in stateDir, never in session files
- The file holds only sessions with at least one mark set; written by rename, so readers see it whole
- Writes are serialized per stateDir inside one process: only the service (one per stateDir) may write marks

State:
- <stateDir>/marks.json: object of SessionId to { archived, pinned }

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/contract.ts`](../contract.ts.md)
- [`src/pi/files.ts`](files.ts.md)

## Imported by

- [`src/pi/service/marks.ts`](service/marks.ts.md)
- [`src/pi/service/sessionDeletion.ts`](service/sessionDeletion.ts.md)
- [`src/pi/service/sessions.ts`](service/sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`forgetMarks`](#interface-forgetMarks) | function | ×1 | ×1 | Drops every mark of `session`, as if it was never marked. | `src/pi/marks.ts:41-45` |
| [`markSession`](#interface-markSession) | function | ×1 | ×1 | Sets the given marks of `session`, keeping the others. | `src/pi/marks.ts:31-38` |
| [`readMarks`](#interface-readMarks) | function | ×1 | ×4 | Read the marks stored in `stateDir` once; the answer gives each session's marks, unmarked when none are known. | `src/pi/marks.ts:25-28` |
| [`SessionMarks`](#interface-SessionMarks) | type | ×0 | ×0 |  | `src/pi/marks.ts:14` |

<a id="interface-forgetMarks"></a>

**`forgetMarks`** · `src/pi/marks.ts:41-45` · function · ×1 files · ×1 uses

```ts
export function forgetMarks(stateDir: string, session: SessionId): Promise<void>
```

Drops every mark of `session`, as if it was never marked.

<a id="interface-markSession"></a>

**`markSession`** · `src/pi/marks.ts:31-38` · function · ×1 files · ×1 uses

```ts
export function markSession(stateDir: string, session: SessionId, marks: Partial<SessionMarks>): Promise<void>
```

Sets the given marks of `session`, keeping the others.

<a id="interface-readMarks"></a>

**`readMarks`** · `src/pi/marks.ts:25-28` · function · ×1 files · ×4 uses

```ts
export async function readMarks(stateDir: string): Promise<(session: SessionId) => SessionMarks>
```

Read the marks stored in `stateDir` once; the answer gives each session's marks, unmarked when none are known.

<a id="interface-SessionMarks"></a>

**`SessionMarks`** · `src/pi/marks.ts:14` · type · ×0 files · ×0 uses

```ts
export type SessionMarks
```
