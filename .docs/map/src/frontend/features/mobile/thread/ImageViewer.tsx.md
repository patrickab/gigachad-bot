# `src/frontend/features/mobile/thread/ImageViewer.tsx`

The phone's full-screen view of one session image: swiping walks the others, Back closes it. Its state lies above the…

## Directory

- [`src/frontend/features/mobile/thread/`](../thread.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](../../../components/content/MissingFile.tsx.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](ShownView.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/MobileClient.tsx`](../MobileClient.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](TranscriptList.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ImageViewerProvider`](#interface-ImageViewerProvider) | function | ×2 | ×4 |  | `src/frontend/features/mobile/thread/ImageViewer.tsx:79-93` |
| [`ImageViewerContext`](#interface-ImageViewerContext) | constant | ×1 | ×1 | Opens one of the images in full screen. | `src/frontend/features/mobile/thread/ImageViewer.tsx:22` |
| [`transcriptImages`](#interface-transcriptImages) | function | ×1 | ×1 | Every image the transcript draws as a tile, in its order: those sent and those tools returned. | `src/frontend/features/mobile/thread/ImageViewer.tsx:14-19` |
| [`useDropLeftoverViewerEntry`](#interface-useDropLeftoverViewerEntry) | function | ×1 | ×1 | A reload loses the view but keeps its entry, on which the first Back would seem to do nothing: drops it. | `src/frontend/features/mobile/thread/ImageViewer.tsx:70-77` |

<a id="interface-ImageViewerProvider"></a>

**`ImageViewerProvider`** · `src/frontend/features/mobile/thread/ImageViewer.tsx:79-93` · function · ×2 files · ×4 uses

```tsx
export function ImageViewerProvider({ children }: { children: ReactNode })
```

<a id="interface-ImageViewerContext"></a>

**`ImageViewerContext`** · `src/frontend/features/mobile/thread/ImageViewer.tsx:22` · constant · ×1 files · ×1 uses

```tsx
export const ImageViewerContext
```

Opens one of the images in full screen.

<a id="interface-transcriptImages"></a>

**`transcriptImages`** · `src/frontend/features/mobile/thread/ImageViewer.tsx:14-19` · function · ×1 files · ×1 uses

```tsx
export function transcriptImages(items: readonly ThreadItem[]): readonly ThreadImage[]
```

Every image the transcript draws as a tile, in its order: those sent and those tools returned.

<a id="interface-useDropLeftoverViewerEntry"></a>

**`useDropLeftoverViewerEntry`** · `src/frontend/features/mobile/thread/ImageViewer.tsx:70-77` · function · ×1 files · ×1 uses

```tsx
export function useDropLeftoverViewerEntry(): void
```

A reload loses the view but keeps its entry, on which the first Back would seem to do nothing: drops it.
