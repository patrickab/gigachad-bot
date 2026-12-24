# `src/frontend/features/threads`

Gives desktop and phone views the live state of agent threads and the actions a user can take on them.

An agent thread is a conversation with a coding agent, run by one of several harnesses (agent programs). This directory holds what all views of a thread share, such as status dots, usage, workspace state and secret requests, so that desktop and phone behave alike and no view needs to know a particular harness. A view holds a thread live while it is mounted; actions go to the backend as requests, and their effect comes back as live events on the thread. Messages written while the agent works wait in a queue in the browser and go out one per ended turn, even after the user switches tabs, but are lost on a page reload. A message whose send got no answer is repeated only after the backend shows that it did not arrive.

## Boundaries

- Must not import the editor feature: the review target repeats the shape the diff viewer expects, and the caller hands it over
- Optional controls are decided by a harness's capabilities, never by its name
- Features that draw special transcript items register their renderers here; the registration runs only if something imports the feature's module

## Where to change

- Add a user action on a thread, such as another way to rewind or fork: `src/frontend/features/threads/useThread.ts`
- Change what a session's status dot means or which one a group shows: `src/frontend/features/threads/threadSessions.ts`
- Let a feature draw its own kind of transcript item: `src/frontend/features/threads/renderers.ts`
- Change when held messages are sent, repeated or taken back: `src/frontend/features/threads/useThreadFollowUps.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`SecretRequestCard.tsx`](threads/SecretRequestCard.tsx.md)       | The card in which a user answers or declines an agent's request for a secret such as a password or token. |
| [`renderers.ts`](threads/renderers.ts.md)                         | The registry through which features add their own rendering for special items in an agent thread's transcript. |
| [`threadLists.ts`](threads/threadLists.ts.md)                     | Gives components the user's live list of agent threads and the catalog of available agent harnesses. |
| [`threadSessions.ts`](threads/threadSessions.ts.md)               | Gives components the live session lists and works out each session's status dot, including unread and cache state. |
| [`threadUsage.ts`](threads/threadUsage.ts.md)                     | Gives components an agent thread's token and cost totals, refreshed after each turn. |
| [`threadWorkspace.ts`](threads/threadWorkspace.ts.md)             | Gives components the state of an agent thread's workspace and its preview, kept up to date by polling. |
| [`useThread.ts`](threads/useThread.ts.md)                         | Connects a view to one agent thread: its live transcript and status, and every action a user can take on it. |
| [`useThreadFollowUps.ts`](threads/useThreadFollowUps.ts.md)       | Queues messages written while an agent is still working and sends them one by one as its turns end. |
| [`useThreadReviewTarget.ts`](threads/useThreadReviewTarget.ts.md) | Lets a diff review be sent to an agent thread that works in the reviewed folder. |
| [`useThreadSecrets.ts`](threads/useThreadSecrets.ts.md)           | Keeps the list of secrets an agent thread is asking for and sends the user's answers. |
| [`useThreadShell.ts`](threads/useThreadShell.ts.md)               | Runs a shell command the user typed with `!` or `!!` in an agent thread's folder. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/app/m/thread/`](../app/m/thread.md)
- [`src/frontend/features/mobile/sessions/`](mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSelector`](threads/useThread.ts.md#interface-useThreadSelector) | function | ×14 | ×33 | Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes… | `src/frontend/features/threads/useThread.ts:60-65` |
| [`useSessionRows`](threads/threadSessions.ts.md#interface-useSessionRows) | function | ×6 | ×6 | The rows of `filter`, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:19-23` |
| [`useThreadActions`](threads/useThread.ts.md#interface-useThreadActions) | function | ×5 | ×5 | The actions on `threadId`, stable for the thread. | `src/frontend/features/threads/useThread.ts:68-71` |
| [`useSessionStatuses`](threads/threadSessions.ts.md#interface-useSessionStatuses) | function | ×4 | ×4 | The dot of every row in `rows`, keyed by row key. | `src/frontend/features/threads/threadSessions.ts:79-82` |
| [`useThreadWorkspaceState`](threads/threadWorkspace.ts.md#interface-useThreadWorkspaceState) | function | ×3 | ×3 | The thread's workspace and preview, null until read (`error` says why when the first read failed). | `src/frontend/features/threads/threadWorkspace.ts:17-27` |
| [`HarnessItem`](threads/renderers.ts.md#interface-HarnessItem) | type | ×2 | ×3 |  | `src/frontend/features/threads/renderers.ts:10` |
| [`isEngineOutdated`](threads/useThreadFollowUps.ts.md#interface-isEngineOutdated) | function | ×2 | ×2 | Whether a send failed only because the engine must be replaced first: hold the message, it goes out afterwards. | `src/frontend/features/threads/useThreadFollowUps.ts:24-26` |
| [`registerItemRenderer`](threads/renderers.ts.md#interface-registerItemRenderer) | function | ×2 | ×2 | Render harness items matching `match` with `render`, ahead of every earlier registration. | `src/frontend/features/threads/renderers.ts:30-32` |
| [`registerUiPartRenderer`](threads/renderers.ts.md#interface-registerUiPartRenderer) | function | ×2 | ×4 | Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool. | `src/frontend/features/threads/renderers.ts:41-43` |
| [`sessionStatusMark`](threads/threadSessions.ts.md#interface-sessionStatusMark) | function | ×2 | ×2 | The dot of a session's state at `now`, null while idle, read and cold. | `src/frontend/features/threads/threadSessions.ts:48-55` |
| [`useHarnessCatalog`](threads/threadLists.ts.md#interface-useHarnessCatalog) | function | ×2 | ×3 | The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`). | `src/frontend/features/threads/threadLists.ts:22-25` |
| [`useThreadCapabilities`](threads/useThread.ts.md#interface-useThreadCapabilities) | function | ×2 | ×2 | The capabilities of the thread's harness; empty until both the harness catalog and the thread's summary are read. | `src/frontend/features/threads/useThread.ts:77-84` |
| [`useThreadFollowUps`](threads/useThreadFollowUps.ts.md#interface-useThreadFollowUps) | function | ×2 | ×2 | The thread's held follow-ups for `ThreadView`, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:184-191` |
| [`useThreadSecrets`](threads/useThreadSecrets.ts.md#interface-useThreadSecrets) | function | ×2 | ×2 |  | `src/frontend/features/threads/useThreadSecrets.ts:23-76` |
| [`SecretRequestCard`](threads/SecretRequestCard.tsx.md#interface-SecretRequestCard) | function | ×1 | ×1 |  | `src/frontend/features/threads/SecretRequestCard.tsx:18-76` |
| [`SessionStatusMark`](threads/threadSessions.ts.md#interface-SessionStatusMark) | interface | ×1 | ×1 | A session's dot: its tone, whether only its ring shows, and its accessible name. | `src/frontend/features/threads/threadSessions.ts:34-38` |
| [`ThreadActions`](threads/useThread.ts.md#interface-ThreadActions) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThread.ts:17-31` |
| [`UiPartItem`](threads/renderers.ts.md#interface-UiPartItem) | type | ×1 | ×1 |  | `src/frontend/features/threads/renderers.ts:11` |
| [`renderHarnessItem`](threads/renderers.ts.md#interface-renderHarnessItem) | function | ×1 | ×1 | `item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/threads/renderers.ts:35-38` |
| [`renderUiPart`](threads/renderers.ts.md#interface-renderUiPart) | function | ×1 | ×1 | `part` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/threads/renderers.ts:46-49` |
| [`sessionGroupMark`](threads/threadSessions.ts.md#interface-sessionGroupMark) | function | ×1 | ×1 | The most pressing mark of `statuses` at `now`, null when none has one. | `src/frontend/features/threads/threadSessions.ts:61-64` |
| [`useHarnesses`](threads/threadLists.ts.md#interface-useHarnesses) | function | ×1 | ×1 | Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/features/threads/threadLists.ts:17-19` |
| [`useNowUntil`](threads/threadSessions.ts.md#interface-useNowUntil) | function | ×1 | ×2 | The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen. | `src/frontend/features/threads/threadSessions.ts:67-76` |
| [`useThread`](threads/useThread.ts.md#interface-useThread) | function | ×1 | ×1 | Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the… | `src/frontend/features/threads/useThread.ts:89-101` |
| [`useThreadSessionStatus`](threads/threadSessions.ts.md#interface-useThreadSessionStatus) | function | ×1 | ×1 | The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed. | `src/frontend/features/threads/threadSessions.ts:26-31` |
| [`useThreadShell`](threads/useThreadShell.ts.md#interface-useThreadShell) | function | ×1 | ×1 | Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused. | `src/frontend/features/threads/useThreadShell.ts:9-13` |
| [`useThreadUsage`](threads/threadUsage.ts.md#interface-useThreadUsage) | function | ×1 | ×1 | The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while… | `src/frontend/features/threads/threadUsage.ts:8-22` |

**`useThreadSelector`** · `src/frontend/features/threads/useThread.ts:60-65` · function · ×14 files · ×33 uses

```ts
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T
```

Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes (`Object.is`).

`select` must answer the same value for an unchanged state: a field of it, or a primitive derived from it, never a new object.

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:19-23` · function · ×6 files · ×6 uses

```ts
export function useSessionRows(filter: ThreadListFilter = {}): { rows: SessionRow[]; loading: boolean; error: string | null; retry: () => void }
```

The rows of `filter`, newest first, kept live.

**`useThreadActions`** · `src/frontend/features/threads/useThread.ts:68-71` · function · ×5 files · ×5 uses

```ts
export function useThreadActions(threadId: string): ThreadActions
```

The actions on `threadId`, stable for the thread.

**`useSessionStatuses`** · `src/frontend/features/threads/threadSessions.ts:79-82` · function · ×4 files · ×4 uses

```ts
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus>
```

The dot of every row in `rows`, keyed by row key.

**`useThreadWorkspaceState`** · `src/frontend/features/threads/threadWorkspace.ts:17-27` · function · ×3 files · ×3 uses

```ts
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null }
```

The thread's workspace and preview, null until read (`error` says why when the first read failed).

**`HarnessItem`** · `src/frontend/features/threads/renderers.ts:10` · type · ×2 files · ×3 uses

```ts
export type HarnessItem
```

**`isEngineOutdated`** · `src/frontend/features/threads/useThreadFollowUps.ts:24-26` · function · ×2 files · ×2 uses

```ts
export function isEngineOutdated(reason: unknown): reason is ApiError
```

Whether a send failed only because the engine must be replaced first: hold the message, it goes out afterwards.

**`registerItemRenderer`** · `src/frontend/features/threads/renderers.ts:30-32` · function · ×2 files · ×2 uses

```ts
export function registerItemRenderer(match: ItemMatch, render: ItemRenderer): void
```

Render harness items matching `match` with `render`, ahead of every earlier registration.

**`registerUiPartRenderer`** · `src/frontend/features/threads/renderers.ts:41-43` · function · ×2 files · ×4 uses

```ts
export function registerUiPartRenderer(tool: string, render: UiPartRenderer): void
```

Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool.

**`sessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:48-55` · function · ×2 files · ×2 uses

```ts
export function sessionStatusMark(status: MarkedStatus, now = Date.now()): SessionStatusMark | null
```

The dot of a session's state at `now`, null while idle, read and cold.

- Waiting, running (pulsing) and failed win
- Otherwise filled means unread, hollow read; green means ready: the prompt cache is warm, so going on is cheap

**`useHarnessCatalog`** · `src/frontend/features/threads/threadLists.ts:22-25` · function · ×2 files · ×3 uses

```ts
export function useHarnessCatalog(): { harnesses: Harness[]; error: string | null; isSettled: boolean }
```

The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`).

**`useThreadCapabilities`** · `src/frontend/features/threads/useThread.ts:77-84` · function · ×2 files · ×2 uses

```ts
export function useThreadCapabilities(threadId: string): ReadonlySet<Capability>
```

The capabilities of the thread's harness; empty until both the harness catalog and the thread's summary are read.

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:184-191` · function · ×2 files · ×2 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups for `ThreadView`, shared by every view of the thread.

**`useThreadSecrets`** · `src/frontend/features/threads/useThreadSecrets.ts:23-76` · function · ×2 files · ×2 uses

```ts
export function useThreadSecrets(threadId: ThreadId): ThreadSecrets
```

**`SecretRequestCard`** · `src/frontend/features/threads/SecretRequestCard.tsx:18-76` · function · ×1 files · ×1 uses

```tsx
export function SecretRequestCard({ request, onAnswer, onDecline }: {
  request: OpenSecretRequest
  onAnswer: (answer: string) => Promise<void>
  onDecline: () => Promise<void>
})
```

**`SessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:34-38` · interface · ×1 files · ×1 uses

```ts
export interface SessionStatusMark
```

A session's dot: its tone, whether only its ring shows, and its accessible name.

**`ThreadActions`** · `src/frontend/features/threads/useThread.ts:17-31` · interface · ×1 files · ×1 uses

```ts
export interface ThreadActions
```

**`UiPartItem`** · `src/frontend/features/threads/renderers.ts:11` · type · ×1 files · ×1 uses

```ts
export type UiPartItem
```

**`renderHarnessItem`** · `src/frontend/features/threads/renderers.ts:35-38` · function · ×1 files · ×1 uses

```ts
export function renderHarnessItem(item: HarnessItem, fallback: () => ReactNode): ReactNode
```

`item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one.

**`renderUiPart`** · `src/frontend/features/threads/renderers.ts:46-49` · function · ×1 files · ×1 uses

```ts
export function renderUiPart(part: UiPartItem, fallback: () => ReactNode): ReactNode
```

`part` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one.

**`sessionGroupMark`** · `src/frontend/features/threads/threadSessions.ts:61-64` · function · ×1 files · ×1 uses

```ts
export function sessionGroupMark(statuses: readonly MarkedStatus[], now = Date.now()): SessionStatusMark | null
```

The most pressing mark of `statuses` at `now`, null when none has one.

**`useHarnesses`** · `src/frontend/features/threads/threadLists.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function useHarnesses(): Harness[]
```

Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls.

**`useNowUntil`** · `src/frontend/features/threads/threadSessions.ts:67-76` · function · ×1 files · ×2 uses

```ts
export function useNowUntil(untils: readonly (number | undefined)[]): number
```

The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen.

**`useThread`** · `src/frontend/features/threads/useThread.ts:89-101` · function · ×1 files · ×1 uses

```ts
export function useThread(threadId: string)
```

Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the thread.

**`useThreadSessionStatus`** · `src/frontend/features/threads/threadSessions.ts:26-31` · function · ×1 files · ×1 uses

```ts
export function useThreadSessionStatus(threadId: string | null): SessionStatus
```

The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed.

**`useThreadShell`** · `src/frontend/features/threads/useThreadShell.ts:9-13` · function · ×1 files · ×1 uses

```ts
export function useThreadShell(threadId: string): (command: string, context: boolean) => Promise<void>
```

Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused.

**`useThreadUsage`** · `src/frontend/features/threads/threadUsage.ts:8-22` · function · ×1 files · ×1 uses

```ts
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null }
```

The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while mounted.
