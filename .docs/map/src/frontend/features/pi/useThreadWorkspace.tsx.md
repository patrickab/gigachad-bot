# `src/frontend/features/pi/useThreadWorkspace.tsx`

A thread's workspace in the Pi tab (contract thread-workspaces): its controls in the composer row and its `Diff` pinned…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/diff/BranchDiff.tsx`](../editor/diff/BranchDiff.tsx.md)
- [`src/frontend/features/editor/diff/branchPatch.ts`](../editor/diff/branchPatch.ts.md)
- [`src/frontend/features/editor/diff/useReviewSession.ts`](../editor/diff/useReviewSession.ts.md)
- [`src/frontend/features/editor/diff/useRootDiff.ts`](../editor/diff/useRootDiff.ts.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadWorkspace`](#interface-useThreadWorkspace) | function | ×1 | ×1 |  | `src/frontend/features/pi/useThreadWorkspace.tsx:105-115` |
| [`ThreadWorkspace`](#interface-ThreadWorkspace) | interface | ×0 | ×0 |  | `src/frontend/features/pi/useThreadWorkspace.tsx:28-33` |
| [`useSendToThread`](#interface-useSendToThread) | function | ×0 | ×0 | Send `text` to the thread's agent: steering its running turn, else as a new prompt. | `src/frontend/features/pi/useThreadWorkspace.tsx:63-66` |

<a id="interface-useThreadWorkspace"></a>

**`useThreadWorkspace`** · `src/frontend/features/pi/useThreadWorkspace.tsx:105-115` · function · ×1 files · ×1 uses

```tsx
export function useThreadWorkspace(threadId: string): ThreadWorkspace
```

<a id="interface-ThreadWorkspace"></a>

**`ThreadWorkspace`** · `src/frontend/features/pi/useThreadWorkspace.tsx:28-33` · interface · ×0 files · ×0 uses

```tsx
export interface ThreadWorkspace
```

<a id="interface-useSendToThread"></a>

**`useSendToThread`** · `src/frontend/features/pi/useThreadWorkspace.tsx:63-66` · function · ×0 files · ×0 uses

```tsx
export function useSendToThread(threadId: string): (text: string) => Promise<void>
```

Send `text` to the thread's agent: steering its running turn, else as a new prompt.
