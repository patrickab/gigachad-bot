# `src/frontend/features/threads/notificationRules.ts`

The rules of the system notifications: what counts as news of a session, when it is sent and how it is worded. Pure,…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/threads/notifications.ts`](notifications.ts.md)
- [`src/frontend/features/threads/sessionNews.ts`](sessionNews.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NewsKind`](#interface-NewsKind) | type | ×1 | ×1 |  | `src/frontend/features/threads/notificationRules.ts:4` |
| [`SessionNews`](#interface-SessionNews) | interface | ×1 | ×3 |  | `src/frontend/features/threads/notificationRules.ts:6-10` |
| [`isStillTrue`](#interface-isStillTrue) | function | ×1 | ×1 | Whether `news` still holds for a session that is now `status`: an answered question or a session at work again is none. | `src/frontend/features/threads/notificationRules.ts:39-42` |
| [`planNews`](#interface-planNews) | function | ×1 | ×1 | What of `pending` to send now, as one notification, and when to look again; null: not before more arrives. | `src/frontend/features/threads/notificationRules.ts:45-54` |
| [`runNews`](#interface-runNews) | function | ×1 | ×1 | What a run's change from `before` to `status` tells the user; null for a thread first seen and for a stop of his own. | `src/frontend/features/threads/notificationRules.ts:30-36` |
| [`wordNews`](#interface-wordNews) | function | ×1 | ×1 | The one notification that tells `due`, in the order given. | `src/frontend/features/threads/notificationRules.ts:57-65` |
| [`GATHER_MS`](#interface-GATHER_MS) | constant | ×0 | ×0 | News that come within this time of the first go out as one notification. | `src/frontend/features/threads/notificationRules.ts:13` |
| [`MAX_HOLD_MS`](#interface-MAX_HOLD_MS) | constant | ×0 | ×0 | How long typing holds news that need nothing from the user. | `src/frontend/features/threads/notificationRules.ts:15` |

<a id="interface-NewsKind"></a>

**`NewsKind`** · `src/frontend/features/threads/notificationRules.ts:4` · type · ×1 files · ×1 uses

```ts
export type NewsKind
```

<a id="interface-SessionNews"></a>

**`SessionNews`** · `src/frontend/features/threads/notificationRules.ts:6-10` · interface · ×1 files · ×3 uses

```ts
export interface SessionNews
```

<a id="interface-isStillTrue"></a>

**`isStillTrue`** · `src/frontend/features/threads/notificationRules.ts:39-42` · function · ×1 files · ×1 uses

```ts
export function isStillTrue({ kind }: SessionNews, status: ThreadStatus | undefined): boolean
```

Whether `news` still holds for a session that is now `status`: an answered question or a session at work again is none.

<a id="interface-planNews"></a>

**`planNews`** · `src/frontend/features/threads/notificationRules.ts:45-54` · function · ×1 files · ×1 uses

```ts
export function planNews(pending: readonly SessionNews[], nowMs: number, isTyping: boolean): { due: SessionNews[]; checkInMs: number | null }
```

What of `pending` to send now, as one notification, and when to look again; null: not before more arrives.

<a id="interface-runNews"></a>

**`runNews`** · `src/frontend/features/threads/notificationRules.ts:30-36` · function · ×1 files · ×1 uses

```ts
export function runNews(before: ThreadStatus | undefined, status: ThreadStatus, isStoppedByUser: boolean): NewsKind | null
```

What a run's change from `before` to `status` tells the user; null for a thread first seen and for a stop of his own.

<a id="interface-wordNews"></a>

**`wordNews`** · `src/frontend/features/threads/notificationRules.ts:57-65` · function · ×1 files · ×1 uses

```ts
export function wordNews(due: readonly SessionNews[], nameOf: (threadId: string) => string): { title: string; body: string }
```

The one notification that tells `due`, in the order given.

<a id="interface-GATHER_MS"></a>

**`GATHER_MS`** · `src/frontend/features/threads/notificationRules.ts:13` · constant · ×0 files · ×0 uses

```ts
export const GATHER_MS
```

News that come within this time of the first go out as one notification.

<a id="interface-MAX_HOLD_MS"></a>

**`MAX_HOLD_MS`** · `src/frontend/features/threads/notificationRules.ts:15` · constant · ×0 files · ×0 uses

```ts
export const MAX_HOLD_MS
```

How long typing holds news that need nothing from the user.
