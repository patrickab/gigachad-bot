# `packages/harness-bridge/src/tools/sessionEvents.ts`

Keeps and streams live events for agent clients that connect on their own and cannot be woken by the engine.

Clients such as a terminal Pi use the tool server with a fixed token and belong to no engine session. Wake lines, UI-only output, status lines and notices reach them through this server-sent event stream instead.

Consumes:
- Events the tool server appends per session

Provides:
- A stream per session that can resume after a given cursor

Invariants:
- A cursor resumes only while its entry is still kept in this run; otherwise the caller gets nothing to resume from and answers 410

State:
- The last 1000 entries per session, in memory only; a restart loses them and invalidates every cursor

Facts:
- A session's entry list is never dropped: memory grows with the number of session ids seen
- A stream opened without a cursor starts at now and replays nothing
- The first bytes are a comment, so the response headers reach the client before the first event

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/harness-bridge/src/tools/toolServer.ts`](toolServer.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionEvents`](#interface-SessionEvents) | class | ×1 | ×1 |  | `packages/harness-bridge/src/tools/sessionEvents.ts:21-75` |
| [`SessionEvent`](#interface-SessionEvent) | type | ×0 | ×0 |  | `packages/harness-bridge/src/tools/sessionEvents.ts:11-14` |

<a id="interface-SessionEvents"></a>

**`SessionEvents`** · `packages/harness-bridge/src/tools/sessionEvents.ts:21-75` · class · ×1 files · ×1 uses

```ts
export class SessionEvents
```

<a id="interface-SessionEvent"></a>

**`SessionEvent`** · `packages/harness-bridge/src/tools/sessionEvents.ts:11-14` · type · ×0 files · ×0 uses

```ts
export type SessionEvent
```
