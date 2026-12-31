# `src/frontend/features/pi/session-page/shownOverviews.ts`

The threads whose overview stands in place of their chat.

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadView.tsx`](../ThreadView.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/session-page/OpenCount.tsx`](OpenCount.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/useOverviewOnEntry.ts`](useOverviewOnEntry.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`leaveOverview`](#interface-leaveOverview) | function | ×4 | ×7 | From the overview to the chat below it. Tells whether the overview was shown. | `src/frontend/features/pi/session-page/shownOverviews.ts:11-15` |
| [`shownOverviews`](#interface-shownOverviews) | constant | ×3 | ×4 |  | `src/frontend/features/pi/session-page/shownOverviews.ts:4` |
| [`showOverview`](#interface-showOverview) | function | ×1 | ×1 |  | `src/frontend/features/pi/session-page/shownOverviews.ts:6-8` |

<a id="interface-leaveOverview"></a>

**`leaveOverview`** · `src/frontend/features/pi/session-page/shownOverviews.ts:11-15` · function · ×4 files · ×7 uses

```ts
export function leaveOverview(threadId: string): boolean
```

From the overview to the chat below it. Tells whether the overview was shown.

<a id="interface-shownOverviews"></a>

**`shownOverviews`** · `src/frontend/features/pi/session-page/shownOverviews.ts:4` · constant · ×3 files · ×4 uses

```ts
export const shownOverviews
```

<a id="interface-showOverview"></a>

**`showOverview`** · `src/frontend/features/pi/session-page/shownOverviews.ts:6-8` · function · ×1 files · ×1 uses

```ts
export function showOverview(threadId: string): void
```
