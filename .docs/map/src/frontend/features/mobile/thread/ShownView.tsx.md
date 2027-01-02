# `src/frontend/features/mobile/thread/ShownView.tsx`

The phone's full-screen view of a widget, file or app preview that an agent session shows.

Consumes:
- The thread's live UI parts, for the newest widget version and shown files' titles
- The workspace preview's state and controls
- The phone's file reader

Provides:
- One full-screen layer with a way back to the chat, which Escape also closes

Facts:
- Opening the app preview starts it
- A widget's script errors are reported to the agent; a failed report is ignored

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/content/HtmlFrame.tsx`](../../../components/content/HtmlFrame.tsx.md)
- [`src/frontend/features/mobile/files/FileReader.tsx`](../files/FileReader.tsx.md)
- [`src/frontend/features/mobile/thread/shown.tsx`](shown.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/PreviewBody.tsx`](../../threads/PreviewBody.tsx.md)
- [`src/frontend/features/threads/useThread.ts`](../../threads/useThread.ts.md)
- [`src/frontend/features/threads/useWorkspacePreview.ts`](../../threads/useWorkspacePreview.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ImageViewer.tsx`](ImageViewer.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](ThreadScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FullScreen`](#interface-FullScreen) | function | ×1 | ×2 |  | `src/frontend/features/mobile/thread/ShownView.tsx:22-42` |
| [`ShownView`](#interface-ShownView) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ShownView.tsx:91-95` |

<a id="interface-FullScreen"></a>

**`FullScreen`** · `src/frontend/features/mobile/thread/ShownView.tsx:22-42` · function · ×1 files · ×2 uses

```tsx
export function FullScreen({ title, actions, onClose, children }: { title: string; actions?: ReactNode; onClose: () => void; children: ReactNode })
```

<a id="interface-ShownView"></a>

**`ShownView`** · `src/frontend/features/mobile/thread/ShownView.tsx:91-95` · function · ×1 files · ×1 uses

```tsx
export function ShownView({ shown, ...props }: ShownProps & { shown: Shown })
```
