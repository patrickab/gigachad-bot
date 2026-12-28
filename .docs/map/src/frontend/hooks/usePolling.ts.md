# `src/frontend/hooks/usePolling.ts`

React hooks that repeat a load at an interval, pausing while the page is hidden, and tell whether the page is visible

Provides:
- The load runs at once when polling starts, unless the caller has activation wait one interval, and then at every interval, with an optional extra run on window focus
- The load gets a signal that aborts when its polling run stops, so it can drop a late result
- A page-visibility hook, also used by the shared factory reads

Invariants:
- Two loads of the same polling run never overlap: a tick during a running load is skipped

Facts:
- Each restart begins a fresh overlap guard, so a load of the previous run can still be in flight beside it
- The load has to handle its own failures: a rejection is not caught here
- Polling continues on a hidden page only when asked for
- A page that shows again runs the load at once, also where activation waits

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/editor/diff/useRootDiff.ts`](../features/editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/PreviewPane.tsx`](../features/factory/PreviewPane.tsx.md)
- [`src/frontend/features/factory/panel/DecidedForYou.tsx`](../features/factory/panel/DecidedForYou.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](../features/factory/panel/FactoryRelease.tsx.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useGitStatus.ts`](../features/navigation/useGitStatus.ts.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/settings/MachinesWindow.tsx`](../features/settings/MachinesWindow.tsx.md)
- [`src/frontend/features/threads/threadSessions.ts`](../features/threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../features/threads/threadWorkspace.ts.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](../features/zettelkasten/useZettelkasten.ts.md)
- [`src/frontend/hooks/useDocumentChat.ts`](useDocumentChat.ts.md)
- [`src/frontend/hooks/useFactoryNotices.ts`](useFactoryNotices.ts.md)
- [`src/frontend/hooks/useFactoryRead.ts`](useFactoryRead.ts.md)
- [`src/frontend/hooks/useOpenAsks.ts`](useOpenAsks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePolling`](#interface-usePolling) | function | ×15 | ×17 | Run `load` at once and then every `intervalMs`, never twice at the same time. | `src/frontend/hooks/usePolling.ts:39-74` |
| [`usePageVisible`](#interface-usePageVisible) | function | ×8 | ×8 | Whether the page is visible: not in a background browser tab or a minimized window. | `src/frontend/hooks/usePolling.ts:28-30` |

<a id="interface-usePolling"></a>

**`usePolling`** · `src/frontend/hooks/usePolling.ts:39-74` · function · ×15 files · ×17 uses

```ts
export function usePolling(load: (signal: AbortSignal) => Promise<unknown> | void, { intervalMs, active = true, runsOnActivation = true, refreshOnFocus = false, runWhileHidden = false, restartKey }: PollingOptions): void
```

Run `load` at once and then every `intervalMs`, never twice at the same time.

- Each start (activation, a new `intervalMs` or `restartKey`, the page showing again) begins with a run, even beside an earlier one still under way
- `load` gets a signal that aborts when polling stops, so a late result can be dropped
- `load` may be an inline closure: the latest one is called

<a id="interface-usePageVisible"></a>

**`usePageVisible`** · `src/frontend/hooks/usePolling.ts:28-30` · function · ×8 files · ×8 uses

```ts
export function usePageVisible(): boolean
```

Whether the page is visible: not in a background browser tab or a minimized window.
