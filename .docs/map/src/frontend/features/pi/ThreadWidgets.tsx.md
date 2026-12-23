# `src/frontend/features/pi/ThreadWidgets.tsx`

What a thread's agent shows the user, each a row in the transcript and a tab of the file panel: widgets (tool…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/HtmlFrame.tsx`](../../components/content/HtmlFrame.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../editor/RootFileView.tsx.md)
- [`src/frontend/features/threads/renderers.ts`](../threads/renderers.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadWidgets`](#interface-ThreadWidgets) | function | ×1 | ×2 | `children` (the thread's view) with its widgets: `panel` tabs for the opened ones, and what the rows open them with. | `src/frontend/features/pi/ThreadWidgets.tsx:82-117` |

<a id="interface-ThreadWidgets"></a>

**`ThreadWidgets`** · `src/frontend/features/pi/ThreadWidgets.tsx:82-117` · function · ×1 files · ×2 uses

```tsx
export function ThreadWidgets({ threadId, children }: { threadId: string; children: ReactNode })
```

`children` (the thread's view) with its widgets: `panel` tabs for the opened ones, and what the rows open them with.
