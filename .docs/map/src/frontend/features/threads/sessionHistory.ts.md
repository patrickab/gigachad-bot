# `src/frontend/features/threads/sessionHistory.ts`

What a session's log becomes once it is read: a report is news until the user writes again or closes it, then its…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/OpenDecisions.tsx`](../pi/session-page/OpenDecisions.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../pi/session-page/SessionOverview.tsx.md)
- [`src/frontend/features/pi/session-page/useOverviewOnEntry.ts`](../pi/session-page/useOverviewOnEntry.ts.md)
- [`src/frontend/features/threads/SessionHistory.tsx`](SessionHistory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`newsOf`](#interface-newsOf) | constant | ×3 | ×3 | The reports the user has not seen, newest first. | `src/frontend/features/threads/sessionHistory.ts:18` |
| [`Handled`](#interface-Handled) | interface | ×2 | ×4 | What the user has seen and answered of a log, newest first. | `src/frontend/features/threads/sessionHistory.ts:5-8` |
| [`openDecisionsOf`](#interface-openDecisionsOf) | constant | ×2 | ×2 |  | `src/frontend/features/threads/sessionHistory.ts:20` |
| [`TopicHistory`](#interface-TopicHistory) | interface | ×1 | ×1 |  | `src/frontend/features/threads/sessionHistory.ts:10-15` |
| [`handledBetween`](#interface-handledBetween) | function | ×1 | ×1 | What was handled after `after`, a landing, and up to `until`, the next one. Without `after` from the start on, without… | `src/frontend/features/threads/sessionHistory.ts:26-33` |
| [`historyOf`](#interface-historyOf) | function | ×1 | ×1 | The topics with anything the user has seen since the landing at `landedAt`, the last reported on first; what has no… | `src/frontend/features/threads/sessionHistory.ts:36-45` |
| [`isWaiting`](#interface-isWaiting) | constant | ×1 | ×1 | Whether the session has news or an open decision for the user. | `src/frontend/features/threads/sessionHistory.ts:23` |

<a id="interface-newsOf"></a>

**`newsOf`** · `src/frontend/features/threads/sessionHistory.ts:18` · constant · ×3 files · ×3 uses

```ts
export const newsOf
```

The reports the user has not seen, newest first.

<a id="interface-Handled"></a>

**`Handled`** · `src/frontend/features/threads/sessionHistory.ts:5-8` · interface · ×2 files · ×4 uses

```ts
export interface Handled
```

What the user has seen and answered of a log, newest first.

<a id="interface-openDecisionsOf"></a>

**`openDecisionsOf`** · `src/frontend/features/threads/sessionHistory.ts:20` · constant · ×2 files · ×2 uses

```ts
export const openDecisionsOf
```

<a id="interface-TopicHistory"></a>

**`TopicHistory`** · `src/frontend/features/threads/sessionHistory.ts:10-15` · interface · ×1 files · ×1 uses

```ts
export interface TopicHistory extends Handled
```

<a id="interface-handledBetween"></a>

**`handledBetween`** · `src/frontend/features/threads/sessionHistory.ts:26-33` · function · ×1 files · ×1 uses

```ts
export function handledBetween({ entries, decisions }: Pick<SessionLog, "entries" | "decisions">, after?: string, until?: string): Handled
```

What was handled after `after`, a landing, and up to `until`, the next one. Without `after` from the start on, without `until` up to now.

<a id="interface-historyOf"></a>

**`historyOf`** · `src/frontend/features/threads/sessionHistory.ts:36-45` · function · ×1 files · ×1 uses

```ts
export function historyOf(log: SessionLog, landedAt?: string): TopicHistory[]
```

The topics with anything the user has seen since the landing at `landedAt`, the last reported on first; what has no topic comes last, without lines.

<a id="interface-isWaiting"></a>

**`isWaiting`** · `src/frontend/features/threads/sessionHistory.ts:23` · constant · ×1 files · ×1 uses

```ts
export const isWaiting
```

Whether the session has news or an open decision for the user.
