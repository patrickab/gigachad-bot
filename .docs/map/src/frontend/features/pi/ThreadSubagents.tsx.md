# `src/frontend/features/pi/ThreadSubagents.tsx`

The subagents a thread started, ended ones included: each one's state and model, and its report on a press.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](../../components/ui/PillPopover.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SubagentList`](#interface-SubagentList) | function | ×1 | ×1 | Newest first. | `src/frontend/features/pi/ThreadSubagents.tsx:92-114` |
| [`SubagentsPopover`](#interface-SubagentsPopover) | function | ×1 | ×2 | A spinner with the number at work, or how many there were once all ended; nothing for a thread without subagents. | `src/frontend/features/pi/ThreadSubagents.tsx:64-89` |
| [`useThreadSubagents`](#interface-useThreadSubagents) | function | ×1 | ×1 | Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works. | `src/frontend/features/pi/ThreadSubagents.tsx:46-61` |

<a id="interface-SubagentList"></a>

**`SubagentList`** · `src/frontend/features/pi/ThreadSubagents.tsx:92-114` · function · ×1 files · ×1 uses

```tsx
export function SubagentList({ threadId, subagents }: { threadId: string; subagents: readonly Subagent[] })
```

Newest first.

<a id="interface-SubagentsPopover"></a>

**`SubagentsPopover`** · `src/frontend/features/pi/ThreadSubagents.tsx:64-89` · function · ×1 files · ×2 uses

```tsx
export function SubagentsPopover({ threadId }: { threadId: string })
```

A spinner with the number at work, or how many there were once all ended; nothing for a thread without subagents.

<a id="interface-useThreadSubagents"></a>

**`useThreadSubagents`** · `src/frontend/features/pi/ThreadSubagents.tsx:46-61` · function · ×1 files · ×1 uses

```tsx
export function useThreadSubagents(threadId: string): readonly Subagent[]
```

Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works.
