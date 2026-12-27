# `packages/harness-bridge/src/pi/service/marks.ts`

Archives and pins sessions, or takes the mark off again.

Consumes:
- The marks store in the service's state directory

Provides:
- Stored archive and pin marks, each change announced with the session's new summary

Facts:
- No writer lock is taken, because marks never touch the session file: a running turn or a terminal Pi neither delays nor refuses them

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/marks.ts`](../marks.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/visibility.ts`](visibility.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/marks.ts:23` |
| [`markAndAnnounce`](#interface-markAndAnnounce) | function | ×1 | ×1 | Sets `change` on the session `id` and announces it as marked; also `setVisibility` of `visibility.ts`. | `packages/harness-bridge/src/pi/service/marks.ts:26-35` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/marks.ts:23` · unknown · ×1 files · ×1 uses

<a id="interface-markAndAnnounce"></a>

**`markAndAnnounce`** · `packages/harness-bridge/src/pi/service/marks.ts:26-35` · function · ×1 files · ×1 uses

```ts
export async function markAndAnnounce(
  service: ServiceApi,
  sessions: Sessions,
  id: SessionId,
  change: Partial<SessionMarks>,
): Promise<void>
```

Sets `change` on the session `id` and announces it as marked; also `setVisibility` of `visibility.ts`.
