# `src/frontend/features/pi/ThreadPlot.tsx`

A plot the thread's agent showed (tool `show_plot`), drawn in the transcript under its name.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](ThreadWidgets.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadPlot`](#interface-ThreadPlot) | function | ×2 | ×2 |  | `src/frontend/features/pi/ThreadPlot.tsx:18-28` |

<a id="interface-ThreadPlot"></a>

**`ThreadPlot`** · `src/frontend/features/pi/ThreadPlot.tsx:18-28` · function · ×2 files · ×2 uses

```tsx
export function ThreadPlot({ threadId, callId, title }: { threadId: string; callId: string; title: string })
```
