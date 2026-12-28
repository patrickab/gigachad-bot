# `packages/harness-bridge/src/pi/marks.ts`

Stores which Pi sessions are archived, pinned or hidden, in one file of the service's state dir.

Marks are kept apart from the session files, so a session that is open in a terminal Pi can be marked too. The service lays them over the session listing and drops them when a session is deleted.

Consumes:
- The shared helpers for atomic writes and reads of missing files

Provides:
- Each session's marks, unmarked when none are stored
- Setting the given marks while keeping the others, and forgetting a session's marks

Invariants:
- Only one process per state dir may write marks: updates are serialized inside this process only

State:
- `<stateDir>/marks.json`, one entry per session with at least one mark set
- The last queued write per state dir, in memory

Facts:
- A failed write rejects to its own caller only; later writes still run
- A `marks.json` that is no valid JSON makes every read and write throw; there is no fallback
- The visibility of a session about to be created is stored before its file is written: a mark without a session is harmless, a half-written file must not show as listed

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](files.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/fork.ts`](service/fork.ts.md)
- [`packages/harness-bridge/src/pi/service/marks.ts`](service/marks.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](service/sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`markNewSession`](#interface-markNewSession) | function | ×2 | ×2 | Stores the `visibility` of a session about to be created; call it before its file is written. When that write fails the… | `packages/harness-bridge/src/pi/marks.ts:52-54` |
| [`SessionMarks`](#interface-SessionMarks) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/marks.ts:15` |
| [`forgetMarks`](#interface-forgetMarks) | function | ×1 | ×1 | Drops every mark of `session`, as if it was never marked. | `packages/harness-bridge/src/pi/marks.ts:42-46` |
| [`markSession`](#interface-markSession) | function | ×1 | ×1 | Sets the given marks of `session`, keeping the others. | `packages/harness-bridge/src/pi/marks.ts:32-39` |
| [`readMarks`](#interface-readMarks) | function | ×1 | ×4 | Read the marks stored in `stateDir` once; the answer gives each session's marks, unmarked when none are known. | `packages/harness-bridge/src/pi/marks.ts:26-29` |

<a id="interface-markNewSession"></a>

**`markNewSession`** · `packages/harness-bridge/src/pi/marks.ts:52-54` · function · ×2 files · ×2 uses

```ts
export async function markNewSession(stateDir: string, session: SessionId, visibility: SessionVisibility | undefined): Promise<void>
```

Stores the `visibility` of a session about to be created; call it before its file is written. When that write fails the
mark stays: one without a session is harmless, while a file left half written must not show as listed.

<a id="interface-SessionMarks"></a>

**`SessionMarks`** · `packages/harness-bridge/src/pi/marks.ts:15` · type · ×1 files · ×1 uses

```ts
export type SessionMarks
```

<a id="interface-forgetMarks"></a>

**`forgetMarks`** · `packages/harness-bridge/src/pi/marks.ts:42-46` · function · ×1 files · ×1 uses

```ts
export function forgetMarks(stateDir: string, session: SessionId): Promise<void>
```

Drops every mark of `session`, as if it was never marked.

<a id="interface-markSession"></a>

**`markSession`** · `packages/harness-bridge/src/pi/marks.ts:32-39` · function · ×1 files · ×1 uses

```ts
export function markSession(stateDir: string, session: SessionId, marks: Partial<SessionMarks>): Promise<void>
```

Sets the given marks of `session`, keeping the others.

<a id="interface-readMarks"></a>

**`readMarks`** · `packages/harness-bridge/src/pi/marks.ts:26-29` · function · ×1 files · ×4 uses

```ts
export async function readMarks(stateDir: string): Promise<(session: SessionId) => SessionMarks>
```

Read the marks stored in `stateDir` once; the answer gives each session's marks, unmarked when none are known.
