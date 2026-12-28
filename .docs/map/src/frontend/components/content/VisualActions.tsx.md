# `src/frontend/components/content/VisualActions.tsx`

The Copy and Save buttons of a plot or diagram that a chat or agent thread produced.

A visual in a chat or thread is not stored anywhere else; saving makes it a document of its own, so it outlives the conversation. The buttons show only below a marker that says the content is such an output.

Consumes:
- The visual's name, extension, content and copy function from its drawer
- The shared button feedback of chat-ui for the copy's outcome
- The tab's project and the document creation call of the data layer

Provides:
- Buttons that copy a visual or save it under a name in the project or among the loose notes
- A copy that shows success or failure for a moment and tells screen readers of a failure
- A file name free of path separators and leading dots
- The button styles, the failed one included, that further buttons beside a visual use

Invariants:
- A visual's copy function must reject when nothing reached the clipboard, else the button shows success

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/visualFiles.ts`](visualFiles.ts.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../ui/MenuPopover.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/useActionFeedback.ts`](../../packages/chat-ui/src/useActionFeedback.ts.md)

## Imported by

- [`src/frontend/components/content/PlotElement.tsx`](PlotElement.tsx.md)
- [`src/frontend/components/diagram/PictureFrame.tsx`](../diagram/PictureFrame.tsx.md)
- [`src/frontend/features/chat/ChatPair.tsx`](../../features/chat/ChatPair.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/thread/TranscriptList.tsx`](../../features/mobile/thread/TranscriptList.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../features/pi/ThreadWidgets.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`VisualOutputs`](#interface-VisualOutputs) | function | ×4 | ×8 | Marks `children` as the output of a chat or thread, whose visuals can be saved. | `src/frontend/components/content/VisualActions.tsx:32-34` |
| [`Visual`](#interface-Visual) | interface | ×2 | ×2 |  | `src/frontend/components/content/VisualActions.tsx:20-27` |
| [`VisualActions`](#interface-VisualActions) | function | ×2 | ×2 |  | `src/frontend/components/content/VisualActions.tsx:44-59` |
| [`FAILED_BUTTON`](#interface-FAILED_BUTTON) | constant | ×1 | ×1 |  | `src/frontend/components/content/VisualActions.tsx:18` |
| [`VISUAL_BUTTON`](#interface-VISUAL_BUTTON) | constant | ×1 | ×2 |  | `src/frontend/components/content/VisualActions.tsx:17` |
| [`useIsVisualOutput`](#interface-useIsVisualOutput) | constant | ×1 | ×1 |  | `src/frontend/components/content/VisualActions.tsx:36` |
| [`visualFileName`](#interface-visualFileName) | function | ×0 | ×0 | `name` as a file name without path separators and leading dots; empty when nothing of it is left. | `src/frontend/components/content/VisualActions.tsx:39-42` |

<a id="interface-VisualOutputs"></a>

**`VisualOutputs`** · `src/frontend/components/content/VisualActions.tsx:32-34` · function · ×4 files · ×8 uses

```tsx
export function VisualOutputs({ children }: { children: ReactNode })
```

Marks `children` as the output of a chat or thread, whose visuals can be saved.

<a id="interface-Visual"></a>

**`Visual`** · `src/frontend/components/content/VisualActions.tsx:20-27` · interface · ×2 files · ×2 uses

```tsx
export interface Visual
```

<a id="interface-VisualActions"></a>

**`VisualActions`** · `src/frontend/components/content/VisualActions.tsx:44-59` · function · ×2 files · ×2 uses

```tsx
export function VisualActions({ visual }: { visual: Visual })
```

<a id="interface-FAILED_BUTTON"></a>

**`FAILED_BUTTON`** · `src/frontend/components/content/VisualActions.tsx:18` · constant · ×1 files · ×1 uses

```tsx
export const FAILED_BUTTON
```

<a id="interface-VISUAL_BUTTON"></a>

**`VISUAL_BUTTON`** · `src/frontend/components/content/VisualActions.tsx:17` · constant · ×1 files · ×2 uses

```tsx
export const VISUAL_BUTTON
```

<a id="interface-useIsVisualOutput"></a>

**`useIsVisualOutput`** · `src/frontend/components/content/VisualActions.tsx:36` · constant · ×1 files · ×1 uses

```tsx
export const useIsVisualOutput
```

<a id="interface-visualFileName"></a>

**`visualFileName`** · `src/frontend/components/content/VisualActions.tsx:39-42` · function · ×0 files · ×0 uses

```tsx
export function visualFileName(name: string, extension: Visual["extension"]): string
```

`name` as a file name without path separators and leading dots; empty when nothing of it is left.
