# `src/frontend/features/mobile/thread/ShownView.tsx`

The full-screen view of what a phone session shows (`shown.tsx`): a widget, a file or the worktree's app preview.

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/content/HtmlFrame.tsx`](../../../components/content/HtmlFrame.tsx.md)
- [`src/frontend/features/mobile/files/FileReader.tsx`](../files/FileReader.tsx.md)
- [`src/frontend/features/mobile/thread/shown.tsx`](shown.tsx.md)
- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/pi/PreviewBody.tsx`](../../pi/PreviewBody.tsx.md)
- [`src/frontend/features/pi/useWorkspacePreview.ts`](../../pi/useWorkspacePreview.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../../threads/useThread.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](ThreadScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ShownView`](#interface-ShownView) | function | ×1 | ×1 |  | `src/frontend/features/mobile/thread/ShownView.tsx:90-94` |

<a id="interface-ShownView"></a>

**`ShownView`** · `src/frontend/features/mobile/thread/ShownView.tsx:90-94` · function · ×1 files · ×1 uses

```tsx
export function ShownView({ shown, ...props }: ShownProps & { shown: Shown })
```
