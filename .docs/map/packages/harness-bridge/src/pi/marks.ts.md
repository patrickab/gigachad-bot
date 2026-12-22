# `packages/harness-bridge/src/pi/marks.ts`

A session's marks (archived, pinned): their storage in `stateDir`, the read side the service lays over the catalogue's…

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](files.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/marks.ts`](service/marks.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionDeletion.ts`](service/sessionDeletion.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`forgetMarks`](#interface-forgetMarks) | function | ×1 | ×1 | Drops every mark of `session`, as if it was never marked. | `packages/harness-bridge/src/pi/marks.ts:41-45` |
| [`markSession`](#interface-markSession) | function | ×1 | ×1 | Sets the given marks of `session`, keeping the others. | `packages/harness-bridge/src/pi/marks.ts:31-38` |
| [`readMarks`](#interface-readMarks) | function | ×1 | ×4 | Read the marks stored in `stateDir` once; the answer gives each session's marks, unmarked when none are known. | `packages/harness-bridge/src/pi/marks.ts:25-28` |
| [`SessionMarks`](#interface-SessionMarks) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/marks.ts:14` |

<a id="interface-forgetMarks"></a>

**`forgetMarks`** · `packages/harness-bridge/src/pi/marks.ts:41-45` · function · ×1 files · ×1 uses

```ts
export function forgetMarks(stateDir: string, session: SessionId): Promise<void>
```

Drops every mark of `session`, as if it was never marked.

<a id="interface-markSession"></a>

**`markSession`** · `packages/harness-bridge/src/pi/marks.ts:31-38` · function · ×1 files · ×1 uses

```ts
export function markSession(stateDir: string, session: SessionId, marks: Partial<SessionMarks>): Promise<void>
```

Sets the given marks of `session`, keeping the others.

<a id="interface-readMarks"></a>

**`readMarks`** · `packages/harness-bridge/src/pi/marks.ts:25-28` · function · ×1 files · ×4 uses

```ts
export async function readMarks(stateDir: string): Promise<(session: SessionId) => SessionMarks>
```

Read the marks stored in `stateDir` once; the answer gives each session's marks, unmarked when none are known.

<a id="interface-SessionMarks"></a>

**`SessionMarks`** · `packages/harness-bridge/src/pi/marks.ts:14` · type · ×0 files · ×0 uses

```ts
export type SessionMarks
```
