# `src/frontend/features/threads/sessionHistory.ts`

What a session's log becomes once it is read: a report is news until the user writes again or closes it, then its…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../pi/session-page/SessionOverview.tsx.md)
- [`src/frontend/features/threads/SessionHistory.tsx`](SessionHistory.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`newsOf`](#interface-newsOf) | constant | ×3 | ×4 | The reports the user has not seen, newest first. | `src/frontend/features/threads/sessionHistory.ts:15` |
| [`openDecisionsOf`](#interface-openDecisionsOf) | constant | ×2 | ×2 |  | `src/frontend/features/threads/sessionHistory.ts:17` |
| [`TopicHistory`](#interface-TopicHistory) | interface | ×1 | ×1 |  | `src/frontend/features/threads/sessionHistory.ts:4-12` |
| [`historyOf`](#interface-historyOf) | function | ×1 | ×1 | The topics with anything the user has seen, the last reported on first; what has no topic comes last, without lines. | `src/frontend/features/threads/sessionHistory.ts:20-29` |

<a id="interface-newsOf"></a>

**`newsOf`** · `src/frontend/features/threads/sessionHistory.ts:15` · constant · ×3 files · ×4 uses

```ts
export const newsOf
```

The reports the user has not seen, newest first.

<a id="interface-openDecisionsOf"></a>

**`openDecisionsOf`** · `src/frontend/features/threads/sessionHistory.ts:17` · constant · ×2 files · ×2 uses

```ts
export const openDecisionsOf
```

<a id="interface-TopicHistory"></a>

**`TopicHistory`** · `src/frontend/features/threads/sessionHistory.ts:4-12` · interface · ×1 files · ×1 uses

```ts
export interface TopicHistory
```

<a id="interface-historyOf"></a>

**`historyOf`** · `src/frontend/features/threads/sessionHistory.ts:20-29` · function · ×1 files · ×1 uses

```ts
export function historyOf({ entries, decisions, topics }: SessionLog): TopicHistory[]
```

The topics with anything the user has seen, the last reported on first; what has no topic comes last, without lines.
