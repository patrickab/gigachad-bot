# `src/frontend/hooks/usePolling.ts`

React hooks that repeat a load at an interval, pausing while the page is hidden, and tell whether the page is visible

Consumes:
- Whether the view's reads are due: in a view held back until its first paint, the unshared polling does not start yet
- The data layer's time after which a request counts as hanging (15 s)

Provides:
- The load runs at once when polling starts, unless the caller has activation wait one interval, and then at every interval, with an optional extra run on window focus
- The load gets a signal that aborts when its polling run stops, so it can drop a late result
- A variant with one timer for all readers of the same load function, for a value many mounted lists keep current
- A page-visibility hook, also used by the shared factory reads

Invariants:
- A tick during a running load of the same polling run is skipped, until that load is 15 s old
- A load given to the shared timer is one stable function that shares a run under way itself: that variant has no overlap guard

State:
- The shared timers with their reader counts, keyed by load function, in module memory

Facts:
- A load slower than 15 s runs beside the next one and its signal is not aborted, so it must cope with answers out of order
- The shared-timer variant does not wait for the first paint
- Each restart begins a fresh overlap guard, so a load of the previous run can still be in flight beside it
- The load has to handle its own failures: a rejection is not caught here
- Polling continues on a hidden page only when asked for
- A page that shows again runs the load at once, also where activation waits
- A shared timer keeps the interval of its first reader, and each reader also runs the load when it mounts and when the page shows again

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/contexts/FirstPaintContext.tsx`](../contexts/FirstPaintContext.tsx.md)
- [`src/frontend/lib/client/index.ts`](../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/useBranchDiff.ts`](../features/editor/diff/useBranchDiff.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/PreviewPane.tsx`](../features/factory/PreviewPane.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](../features/factory/panel/DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](../features/factory/panel/FactoryRelease.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../features/mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useGitStatus.ts`](../features/navigation/useGitStatus.ts.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/settings/MachinesWindow.tsx`](../features/settings/MachinesWindow.tsx.md)
- [`src/frontend/features/threads/threadSessions.ts`](../features/threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThreadSubagents.ts`](../features/threads/useThreadSubagents.ts.md)
- [`src/frontend/hooks/useDocumentChat.ts`](useDocumentChat.ts.md)
- [`src/frontend/hooks/useFactoryNotices.ts`](useFactoryNotices.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](useFactoryRead.ts.md)
- [`src/frontend/hooks/useRefreshed.ts`](useRefreshed.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePolling`](#interface-usePolling) | function | ×15 | ×16 | Run `load` at once and then every `intervalMs`, never twice at the same time. | `src/frontend/hooks/usePolling.ts:71-108` |
| [`usePageVisible`](#interface-usePageVisible) | function | ×9 | ×9 | Whether the page is visible: not in a background browser tab or a minimized window. | `src/frontend/hooks/usePolling.ts:30-32` |
| [`useSharedPolling`](#interface-useSharedPolling) | function | ×1 | ×1 | `usePolling` with one timer for all readers of `load`, which run it every `intervalMs` together. | `src/frontend/hooks/usePolling.ts:54-61` |

<a id="interface-usePolling"></a>

**`usePolling`** · `src/frontend/hooks/usePolling.ts:71-108` · function · ×15 files · ×16 uses

```ts
export function usePolling(load: (signal: AbortSignal) => Promise<unknown> | void, { intervalMs, active = true, runsOnActivation = true, refreshOnFocus = false, runWhileHidden = false, restartKey }: PollingOptions): void
```

Run `load` at once and then every `intervalMs`, never twice at the same time.

- A run that hangs for `HUNG_REQUEST_MS` no longer holds back the next one
- Each start (activation, a new `intervalMs` or `restartKey`, the page showing again) begins with a run, even beside an earlier one still under way
- `load` gets a signal that aborts when polling stops, so a late result can be dropped
- `load` may be an inline closure: the latest one is called

<a id="interface-usePageVisible"></a>

**`usePageVisible`** · `src/frontend/hooks/usePolling.ts:30-32` · function · ×9 files · ×9 uses

```ts
export function usePageVisible(): boolean
```

Whether the page is visible: not in a background browser tab or a minimized window.

<a id="interface-useSharedPolling"></a>

**`useSharedPolling`** · `src/frontend/hooks/usePolling.ts:54-61` · function · ×1 files · ×1 uses

```ts
export function useSharedPolling(load: () => void, intervalMs: number): void
```

`usePolling` with one timer for all readers of `load`, which run it every `intervalMs` together.

- Each reader also runs it when it mounts and when the page shows again
- `load` is the same function for all of them and shares a run under way itself
