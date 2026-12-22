# `src/frontend/features/threads`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`SecretRequestCard.tsx`](threads/SecretRequestCard.tsx.md)       | One open secret request of an agent thread, answered with a reference (contract thread-view, "Secret requests"). |
| [`renderers.ts`](threads/renderers.ts.md)                         | The thread view's extension points for harness items (contract thread-view-docked): native React UI for a… |
| [`threadLists.ts`](threads/threadLists.ts.md)                     | React bindings of the user's thread lists and the harness catalog (`@/lib/client`'s `state/threadLists.ts`). |
| [`threadSessions.ts`](threads/threadSessions.ts.md)               | React bindings of the Pi session lists (`@/lib/client`'s `state/sessionRows.ts`): the merged rows of a filter, kept… |
| [`threadUsage.ts`](threads/threadUsage.ts.md)                     | React bindings of the usage readouts (`@/lib/client`'s `state/threadUsage.ts`): a thread's token sums, every harness's… |
| [`threadWorkspace.ts`](threads/threadWorkspace.ts.md)             | React binding of a thread's workspace and preview (`@/lib/client`'s `state/threadWorkspace.ts`, contract… |
| [`useResource.ts`](threads/useResource.ts.md)                     | Thread-feature hook that subscribes to a client Resource and loads it on mount, returning value and first-load error. |
| [`useThread.ts`](threads/useThread.ts.md)                         | A view's hold on one agent thread: its live summary and transcript (`@/lib/client`'s `state/liveThread.ts`) plus the… |
| [`useThreadFollowUps.ts`](threads/useThreadFollowUps.ts.md)       | Follow-ups held while an agent thread runs (contract pi-tab-threads, "Queued (follow-up) messages"): the browser holds… |
| [`useThreadReviewTarget.ts`](threads/useThreadReviewTarget.ts.md) | Offers the user's threads working in a diff's folder as targets to send a review to, newest created first. |
| [`useThreadSecrets.ts`](threads/useThreadSecrets.ts.md)           | The open secret requests of one agent thread (contract thread-view, "Secret requests"), for `SecretRequestCard`. |
| [`useThreadShell.ts`](threads/useThreadShell.ts.md)               | A thread's `!`/`!!` shell commands (contract pi-tab-threads, "Shell commands"): run in the thread's folder by the… |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)

## Imported by

- [`src/frontend/app/m/thread/`](../app/m/thread.md)
- [`src/frontend/features/mobile/canvas/`](mobile/canvas.md)
- [`src/frontend/features/mobile/chat/`](mobile/chat.md)
- [`src/frontend/features/mobile/sessions/`](mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](mobile/workbench.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadSelector`](threads/useThread.ts.md#interface-useThreadSelector) | function | ×12 | ×30 | Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes… | `src/frontend/features/threads/useThread.ts:63-68` |
| [`useSessionRows`](threads/threadSessions.ts.md#interface-useSessionRows) | function | ×5 | ×5 | The merged rows of `filter`, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:19-23` |
| [`useThreadActions`](threads/useThread.ts.md#interface-useThreadActions) | function | ×5 | ×5 | The actions on `threadId`, stable for the thread. | `src/frontend/features/threads/useThread.ts:71-74` |
| [`useResource`](threads/useResource.ts.md#interface-useResource) | function | ×4 | ×7 | `resource`'s value while mounted, loaded on mount; `error` is the first load's failure. | `src/frontend/features/threads/useResource.ts:10-22` |
| [`useSessionStatuses`](threads/threadSessions.ts.md#interface-useSessionStatuses) | function | ×3 | ×3 | The dot of every row in `rows`, keyed by row key. | `src/frontend/features/threads/threadSessions.ts:79-82` |
| [`HarnessItem`](threads/renderers.ts.md#interface-HarnessItem) | type | ×2 | ×3 |  | `src/frontend/features/threads/renderers.ts:10` |
| [`registerItemRenderer`](threads/renderers.ts.md#interface-registerItemRenderer) | function | ×2 | ×2 | Render harness items matching `match` with `render`, ahead of every earlier registration. | `src/frontend/features/threads/renderers.ts:30-32` |
| [`sessionStatusMark`](threads/threadSessions.ts.md#interface-sessionStatusMark) | function | ×2 | ×2 | The dot of a session's state at `now`, null while idle, read and cold. | `src/frontend/features/threads/threadSessions.ts:48-55` |
| [`useHarnessCatalog`](threads/threadLists.ts.md#interface-useHarnessCatalog) | function | ×2 | ×3 | The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`). | `src/frontend/features/threads/threadLists.ts:22-25` |
| [`useThreadCapabilities`](threads/useThread.ts.md#interface-useThreadCapabilities) | function | ×2 | ×2 | The capabilities of the thread's harness; empty until both the harness catalog and the thread's summary are read. | `src/frontend/features/threads/useThread.ts:80-87` |
| [`useThreadFollowUps`](threads/useThreadFollowUps.ts.md#interface-useThreadFollowUps) | function | ×2 | ×2 | The thread's held follow-ups for `ThreadView`, shared by every view of the thread. | `src/frontend/features/threads/useThreadFollowUps.ts:104-109` |
| [`useThreadSecrets`](threads/useThreadSecrets.ts.md#interface-useThreadSecrets) | function | ×2 | ×2 |  | `src/frontend/features/threads/useThreadSecrets.ts:22-75` |
| [`useThreadWorkspaceState`](threads/threadWorkspace.ts.md#interface-useThreadWorkspaceState) | function | ×2 | ×2 | The thread's workspace and preview, null until read (`error` says why when the first read failed). | `src/frontend/features/threads/threadWorkspace.ts:17-27` |
| [`SecretRequestCard`](threads/SecretRequestCard.tsx.md#interface-SecretRequestCard) | function | ×1 | ×1 |  | `src/frontend/features/threads/SecretRequestCard.tsx:21-79` |
| [`SessionStatusMark`](threads/threadSessions.ts.md#interface-SessionStatusMark) | interface | ×1 | ×1 | A session's dot: its tone, whether only its ring shows, and its accessible name. | `src/frontend/features/threads/threadSessions.ts:34-38` |
| [`ThreadActions`](threads/useThread.ts.md#interface-ThreadActions) | interface | ×1 | ×1 |  | `src/frontend/features/threads/useThread.ts:17-33` |
| [`UiPartItem`](threads/renderers.ts.md#interface-UiPartItem) | type | ×1 | ×1 |  | `src/frontend/features/threads/renderers.ts:11` |
| [`registerUiPartRenderer`](threads/renderers.ts.md#interface-registerUiPartRenderer) | function | ×1 | ×1 | Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool. | `src/frontend/features/threads/renderers.ts:41-43` |
| [`renderHarnessItem`](threads/renderers.ts.md#interface-renderHarnessItem) | function | ×1 | ×1 | `item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/threads/renderers.ts:35-38` |
| [`renderUiPart`](threads/renderers.ts.md#interface-renderUiPart) | function | ×1 | ×1 | `part` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/threads/renderers.ts:46-49` |
| [`sessionGroupMark`](threads/threadSessions.ts.md#interface-sessionGroupMark) | function | ×1 | ×1 | The most pressing mark of `statuses` at `now`, null when none has one. | `src/frontend/features/threads/threadSessions.ts:61-64` |
| [`useHarnesses`](threads/threadLists.ts.md#interface-useHarnesses) | function | ×1 | ×1 | Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/features/threads/threadLists.ts:17-19` |
| [`useNowUntil`](threads/threadSessions.ts.md#interface-useNowUntil) | function | ×1 | ×2 | The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen. | `src/frontend/features/threads/threadSessions.ts:67-76` |
| [`useThread`](threads/useThread.ts.md#interface-useThread) | function | ×1 | ×1 | Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the… | `src/frontend/features/threads/useThread.ts:92-104` |
| [`useThreadSessionStatus`](threads/threadSessions.ts.md#interface-useThreadSessionStatus) | function | ×1 | ×2 | The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed. | `src/frontend/features/threads/threadSessions.ts:26-31` |
| [`useThreadShell`](threads/useThreadShell.ts.md#interface-useThreadShell) | function | ×1 | ×1 | Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused. | `src/frontend/features/threads/useThreadShell.ts:9-13` |
| [`useThreadUsage`](threads/threadUsage.ts.md#interface-useThreadUsage) | function | ×1 | ×1 | The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while… | `src/frontend/features/threads/threadUsage.ts:10-24` |

**`useThreadSelector`** · `src/frontend/features/threads/useThread.ts:63-68` · function · ×12 files · ×30 uses

```ts
export function useThreadSelector<T>(threadId: string, select: (state: LiveThreadState) => T): T
```

Hold `threadId` live while mounted and read what `select` picks of its state; re-renders only when the pick changes (`Object.is`).

`select` must answer the same value for an unchanged state: a field of it, or a primitive derived from it, never a new object.

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:19-23` · function · ×5 files · ×5 uses

```ts
export function useSessionRows(filter: ThreadListFilter = {}): { rows: SessionRow[]; loading: boolean; error: string | null }
```

The merged rows of `filter`, newest first, kept live.

**`useThreadActions`** · `src/frontend/features/threads/useThread.ts:71-74` · function · ×5 files · ×5 uses

```ts
export function useThreadActions(threadId: string): ThreadActions
```

The actions on `threadId`, stable for the thread.

**`useResource`** · `src/frontend/features/threads/useResource.ts:10-22` · function · ×4 files · ×7 uses

```ts
export function useResource<T>(resource: Resource<T>): { value: T | undefined; error: string | null }
```

`resource`'s value while mounted, loaded on mount; `error` is the first load's failure.

**`useSessionStatuses`** · `src/frontend/features/threads/threadSessions.ts:79-82` · function · ×3 files · ×3 uses

```ts
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus>
```

The dot of every row in `rows`, keyed by row key.

**`HarnessItem`** · `src/frontend/features/threads/renderers.ts:10` · type · ×2 files · ×3 uses

```ts
export type HarnessItem
```

**`registerItemRenderer`** · `src/frontend/features/threads/renderers.ts:30-32` · function · ×2 files · ×2 uses

```ts
export function registerItemRenderer(match: ItemMatch, render: ItemRenderer): void
```

Render harness items matching `match` with `render`, ahead of every earlier registration.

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

**`useThreadCapabilities`** · `src/frontend/features/threads/useThread.ts:80-87` · function · ×2 files · ×2 uses

```ts
export function useThreadCapabilities(threadId: string): ReadonlySet<Capability>
```

The capabilities of the thread's harness; empty until both the harness catalog and the thread's summary are read.

**`useThreadFollowUps`** · `src/frontend/features/threads/useThreadFollowUps.ts:104-109` · function · ×2 files · ×2 uses

```ts
export function useThreadFollowUps(threadId: string): HeldFollowUps
```

The thread's held follow-ups for `ThreadView`, shared by every view of the thread.

**`useThreadSecrets`** · `src/frontend/features/threads/useThreadSecrets.ts:22-75` · function · ×2 files · ×2 uses

```ts
export function useThreadSecrets(threadId: ThreadId): ThreadSecrets
```

**`useThreadWorkspaceState`** · `src/frontend/features/threads/threadWorkspace.ts:17-27` · function · ×2 files · ×2 uses

```ts
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null }
```

The thread's workspace and preview, null until read (`error` says why when the first read failed).

**`SecretRequestCard`** · `src/frontend/features/threads/SecretRequestCard.tsx:21-79` · function · ×1 files · ×1 uses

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

**`ThreadActions`** · `src/frontend/features/threads/useThread.ts:17-33` · interface · ×1 files · ×1 uses

```ts
export interface ThreadActions
```

**`UiPartItem`** · `src/frontend/features/threads/renderers.ts:11` · type · ×1 files · ×1 uses

```ts
export type UiPartItem
```

**`registerUiPartRenderer`** · `src/frontend/features/threads/renderers.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function registerUiPartRenderer(tool: string, render: UiPartRenderer): void
```

Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool.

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

**`useThread`** · `src/frontend/features/threads/useThread.ts:92-104` · function · ×1 files · ×1 uses

```ts
export function useThread(threadId: string)
```

Hold `threadId` live while mounted. `summary` is null until the first read answers. Re-renders on every change of the thread.

**`useThreadSessionStatus`** · `src/frontend/features/threads/threadSessions.ts:26-31` · function · ×1 files · ×2 uses

```ts
export function useThreadSessionStatus(threadId: string | null): SessionStatus
```

The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed.

**`useThreadShell`** · `src/frontend/features/threads/useThreadShell.ts:9-13` · function · ×1 files · ×1 uses

```ts
export function useThreadShell(threadId: string): (command: string, context: boolean) => Promise<void>
```

Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused.

**`useThreadUsage`** · `src/frontend/features/threads/threadUsage.ts:10-24` · function · ×1 files · ×1 uses

```ts
export function useThreadUsage(
  threadId: string,
): { usage: ThreadUsage | null; cacheHitRate: number | null; error: string | null }
```

The thread's token and cost sums, null until read (`error` says why when the read failed); holds the thread live while mounted.
