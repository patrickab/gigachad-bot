# `src/frontend/features/pi/PiTab.tsx`

The Pi tab: shows one agent thread in tab layout, the new-thread launcher, or a placeholder for a pre-thread Pi session.

PiTab picks the view from the tab's PiView: ThreadTab (ThreadView with every Pi-tab part plugged in and the tab bar's slots filled by PiTopBar), NewThreadTab (harness catalog, createThread, chat launch) or LegacySessionTab.

Consumes:
- createThread and the thread types from @/lib/client (the data layer)
- modelRefFor, selectableHarnesses from @/lib/domain/threads (the catalog's model rules shared with the phone)
- useHarnessCatalog (features/threads/threadLists), useThreadSelector (summary cwd), useThreadShell, useThreadFollowUps from features/threads
- Thread part hooks of ./: useThreadTurnActions, useThreadSideQuestion, useThreadRoster, useThreadFactory, useThreadContextBreakdown, useThreadSearch, useThreadSubagents
- ThreadView, threadModelControls, piModelOf, PendingPrompt from ./ThreadView
- PiTopBar, PiRepoLabel, ThreadComposerUsage (with subCost), piModelFor from ./PiTopBar; PiComposer, imageOf, Notice from ./PiComposer

Provides:
- PiTab
- PiLaunch (a chat's first message)

Invariants:
- A thread the launcher created gets its first message only once read: PiTab keeps {threadId, submit} across the switch and clears it on onFirstSubmitted
- A new thread starts on the `pi` harness when selectable, else the first selectable harness, at its first model and thinking medium
- A chat launch starts only once the harness catalog read settled (value or error); with no model it ends with the read's error or a no-harness notice and onLaunched clears it
- A launch's model maps onto the default harness's models via the catalog selector
- ThreadTab reads no transcript items: item-reading hooks (context breakdown, search) sit in ThreadTabView over a memoized ThreadView, roster and cost readout are their own components, so a streamed delta re-renders neither top bar nor composer
- openThread is stable across the owner's renders (onViewChange held in a ref): turn actions and the memoized view depend on it

Facts:
- A turn action's opened thread (fork, edit before the first turn) and a legacy tab's onOpened rewrite the view to {repo, threadId}
- Composer cost readout: thread cost plus subagents' (highest seen per row) and factory agents' cost (useThreadFactory header.cost) in brackets; no bracket while neither is known
- The factory's active agents count goes into the header's stats.subActive
- aside holds the factory panel and the /btw panel (the latter portals into the file panel)

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/chat/ComposerDock.tsx`](../chat/ComposerDock.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](ThreadView.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/features/pi/useThreadContextBreakdown.ts`](useThreadContextBreakdown.ts.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](useThreadFactory.tsx.md)
- [`src/frontend/features/pi/useThreadRoster.tsx`](useThreadRoster.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](useThreadSideQuestion.tsx.md)
- [`src/frontend/features/pi/useThreadSubagents.ts`](useThreadSubagents.ts.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](useThreadTurnActions.ts.md)
- [`src/frontend/features/threads/threadLists.ts`](../threads/threadLists.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../threads/useThreadFollowUps.ts.md)
- [`src/frontend/features/threads/useThreadShell.ts`](../threads/useThreadShell.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiLaunch`](#interface-PiLaunch) | interface | ×2 | ×2 | First message of a Pi tab started from a chat, sent once the tab's thread exists. | `src/frontend/features/pi/PiTab.tsx:40-48` |
| [`LaunchHarness`](#interface-LaunchHarness) | interface | ×1 | ×1 | The harness an empty chat's first message starts its session on, picked in the chat's bar. | `src/frontend/features/pi/PiTab.tsx:51-58` |
| [`PiTab`](#interface-PiTab) | function | ×1 | ×1 | A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a… | `src/frontend/features/pi/PiTab.tsx:110-149` |
| [`useLaunchHarness`](#interface-useLaunchHarness) | function | ×1 | ×1 | The empty chat's harness choice: Pi by default, on the chat's own model; another harness brings its own model list. | `src/frontend/features/pi/PiTab.tsx:61-77` |

<a id="interface-PiLaunch"></a>

**`PiLaunch`** · `src/frontend/features/pi/PiTab.tsx:40-48` · interface · ×2 files · ×2 uses

```tsx
export interface PiLaunch
```

First message of a Pi tab started from a chat, sent once the tab's thread exists.

<a id="interface-LaunchHarness"></a>

**`LaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:51-58` · interface · ×1 files · ×1 uses

```tsx
export interface LaunchHarness
```

The harness an empty chat's first message starts its session on, picked in the chat's bar.

<a id="interface-PiTab"></a>

**`PiTab`** · `src/frontend/features/pi/PiTab.tsx:110-149` · function · ×1 files · ×1 uses

```tsx
export function PiTab({ view, onViewChange, modelProps, slots = NO_SLOTS, launch = null, onLaunched }: {
  view: PiView
  onViewChange: (view: PiView) => void
  modelProps: PiCatalogProps
  slots?: PiTopBarSlots
  launch?: PiLaunch | null
  onLaunched?: () => void
})
```

A Pi tab: one agent thread in `view.repo`, laid out like a chat, with its controls in the tab's top bar `slots` where a chat has its own.

- A tab with a thread shows it (`ThreadTab`); one still naming a Pi session from before agent threads shows `LegacySessionTab`
- A tab without either is the new-thread launcher (`NewThreadTab`); its first send creates the thread, reports it through
  `onViewChange` and is sent once the thread is read
- `launch` (a chat's first message) starts a thread like a send; its card shows until the thread holds the prompt, then `onLaunched`

<a id="interface-useLaunchHarness"></a>

**`useLaunchHarness`** · `src/frontend/features/pi/PiTab.tsx:61-77` · function · ×1 files · ×1 uses

```tsx
export function useLaunchHarness(): LaunchHarness
```

The empty chat's harness choice: Pi by default, on the chat's own model; another harness brings its own model list.
