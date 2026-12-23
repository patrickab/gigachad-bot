# `src/frontend/features/pi/ThreadWorkspaceControls.tsx`

A thread's workspace in the Pi tab's composer row, after the repo label (contract thread-workspaces): a branch icon…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/pi/agentWindow.ts`](agentWindow.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/useThreadWorkspace.tsx`](useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadWorkspaceControls`](#interface-ThreadWorkspaceControls) | function | ×1 | ×1 | The thread's workspace state and actions; nothing while it has no workspace or before its first read. | `src/frontend/features/pi/ThreadWorkspaceControls.tsx:129-201` |

<a id="interface-ThreadWorkspaceControls"></a>

**`ThreadWorkspaceControls`** · `src/frontend/features/pi/ThreadWorkspaceControls.tsx:129-201` · function · ×1 files · ×1 uses

```tsx
export function ThreadWorkspaceControls({ threadId, onDiff, onSend }: ThreadWorkspaceControlsProps)
```

The thread's workspace state and actions; nothing while it has no workspace or before its first read.
