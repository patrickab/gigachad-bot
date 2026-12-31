# `src/frontend/features/pi/session-page`

?

## Parent

- [`src/frontend/features/pi/`](../pi.md)

## Contents

| Name                                                             | Description |
| ---------------------------------------------------------------- | --- |
| [`News.tsx`](session-page/News.tsx.md)                           | The news of a session: what was reported since the user last wrote, until they close it. |
| [`OpenCount.tsx`](session-page/OpenCount.tsx.md)                 | The way from a chat to what waits for the user's answer, in the composer's row. |
| [`OpenDecisions.tsx`](session-page/OpenDecisions.tsx.md)         | The open decisions of a session, on its overview and in its log. A picked answer waits as a chip in the session's… |
| [`Orchestrators.tsx`](session-page/Orchestrators.tsx.md)         | The running orchestrators of a session: one row per wave, unfolding to the specification it builds. |
| [`SessionLog.tsx`](session-page/SessionLog.tsx.md)               | Shows what one session works on and did: running orchestrators, then reports, decisions and landings by day. |
| [`SessionOverview.tsx`](session-page/SessionOverview.tsx.md)     | The calm view a session opens on while something waits for the user: only that, on the blank background. |
| [`sessionLog.ts`](session-page/sessionLog.ts.md)                 | Sorts a session's reports, decisions and landings into days, and builds the chip that answers a decision. |
| [`shownOverviews.ts`](session-page/shownOverviews.ts.md)         | The threads whose overview stands in place of their chat. |
| [`snapSessionLog.tsx`](session-page/snapSessionLog.tsx.md)       | Registers a session's work and log as views that open beside the chat. |
| [`useOverviewOnEntry.ts`](session-page/useOverviewOnEntry.ts.md) | When the overview of a session stands in place of its chat. |
| [`useSessionLandings.ts`](session-page/useSessionLandings.ts.md) | What landed of a session's work, read from the factory. |
| [`useSessionLog.ts`](session-page/useSessionLog.ts.md)           | The reports and decisions of a session, kept current. |

## Imports from

- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/features/conversation/composer/`](../conversation/composer.md)
- [`src/frontend/features/factory/panel/`](../factory/panel.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/pi/factory/`](factory.md)
- [`src/frontend/features/threads/`](../threads.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/domain/`](../../lib/domain.md)
- [`src/frontend/lib/factory-answers/`](../../lib/factory-answers.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/mobile/thread/`](../mobile/thread.md)
- [`src/frontend/features/pi/`](../pi.md)
- [`src/frontend/features/pi/factory/`](factory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`leaveOverview`](session-page/shownOverviews.ts.md#interface-leaveOverview) | function | ×2 | ×2 | From the overview to the chat below it. Tells whether the overview was shown. | `src/frontend/features/pi/session-page/shownOverviews.ts:16-20` |
| [`OpenCount`](session-page/OpenCount.tsx.md#interface-OpenCount) | function | ×1 | ×1 | How much waits for the user's answer while its list may be out of sight; a press shows it beside the chat. | `src/frontend/features/pi/session-page/OpenCount.tsx:10-15` |
| [`sessionWorkView`](session-page/snapSessionLog.tsx.md#interface-sessionWorkView) | constant | ×1 | ×2 | The factory's companion: follows the session in front, so its `path` is "". | `src/frontend/features/pi/session-page/snapSessionLog.tsx:33-40` |
| [`showSessionLog`](session-page/snapSessionLog.tsx.md#interface-showSessionLog) | constant | ×1 | ×1 |  | `src/frontend/features/pi/session-page/snapSessionLog.tsx:42` |
| [`showSessionWork`](session-page/snapSessionLog.tsx.md#interface-showSessionWork) | function | ×1 | ×3 | Show the work of the session in front beside its chat; other tabs keep theirs. | `src/frontend/features/pi/session-page/snapSessionLog.tsx:45-49` |
| [`shownOverviews`](session-page/shownOverviews.ts.md#interface-shownOverviews) | constant | ×1 | ×3 |  | `src/frontend/features/pi/session-page/shownOverviews.ts:5` |
| [`useIsOverviewShown`](session-page/shownOverviews.ts.md#interface-useIsOverviewShown) | function | ×1 | ×1 |  | `src/frontend/features/pi/session-page/shownOverviews.ts:7-9` |
| [`useOverviewOnEntry`](session-page/useOverviewOnEntry.ts.md#interface-useOverviewOnEntry) | function | ×1 | ×1 | Shows and leaves the overview. Entering a session where something waits for the user opens it. Enter leads to the chat… | `src/frontend/features/pi/session-page/useOverviewOnEntry.ts:19-53` |
| [`useSessionLog`](session-page/useSessionLog.ts.md#interface-useSessionLog) | function | ×1 | ×1 | Read when the thread changes while `isActive`, and at once when a message settled a decision. A failed read keeps the… | `src/frontend/features/pi/session-page/useSessionLog.ts:23-56` |

**`leaveOverview`** · `src/frontend/features/pi/session-page/shownOverviews.ts:16-20` · function · ×2 files · ×2 uses

```ts
export function leaveOverview(threadId: string): boolean
```

From the overview to the chat below it. Tells whether the overview was shown.

**`OpenCount`** · `src/frontend/features/pi/session-page/OpenCount.tsx:10-15` · function · ×1 files · ×1 uses

```tsx
export function OpenCount({ threadId }: { threadId: string })
```

How much waits for the user's answer while its list may be out of sight; a press shows it beside the chat.

**`sessionWorkView`** · `src/frontend/features/pi/session-page/snapSessionLog.tsx:33-40` · constant · ×1 files · ×2 uses

```tsx
export const sessionWorkView
```

The factory's companion: follows the session in front, so its `path` is "".

**`showSessionLog`** · `src/frontend/features/pi/session-page/snapSessionLog.tsx:42` · constant · ×1 files · ×1 uses

```tsx
export const showSessionLog
```

**`showSessionWork`** · `src/frontend/features/pi/session-page/snapSessionLog.tsx:45-49` · function · ×1 files · ×3 uses

```tsx
export function showSessionWork()
```

Show the work of the session in front beside its chat; other tabs keep theirs.

**`shownOverviews`** · `src/frontend/features/pi/session-page/shownOverviews.ts:5` · constant · ×1 files · ×3 uses

```ts
export const shownOverviews
```

**`useIsOverviewShown`** · `src/frontend/features/pi/session-page/shownOverviews.ts:7-9` · function · ×1 files · ×1 uses

```ts
export function useIsOverviewShown(threadId: string): boolean
```

**`useOverviewOnEntry`** · `src/frontend/features/pi/session-page/useOverviewOnEntry.ts:19-53` · function · ×1 files · ×1 uses

```ts
export function useOverviewOnEntry(threadId: string, isSearching: boolean): void
```

Shows and leaves the overview. Entering a session where something waits for the user opens it. Enter leads to the chat with its work beside it, Escape to the chat alone.
Once nothing waits any more the chat is back.
Not for a search hit (`isSearching`), which is in the chat, nor for the chat beside a file.

**`useSessionLog`** · `src/frontend/features/pi/session-page/useSessionLog.ts:23-56` · function · ×1 files · ×1 uses

```ts
export function useSessionLog(threadId: string, isActive: boolean): Omit<HeldLog, "threadId">
```

Read when the thread changes while `isActive`, and at once when a message settled a decision. A failed read keeps the value.
No log is shown for a thread that lists hide, whose changes the backend does not announce.
