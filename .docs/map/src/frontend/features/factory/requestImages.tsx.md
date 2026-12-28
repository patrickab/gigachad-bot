# `src/frontend/features/factory/requestImages.tsx`

Attaching images to a factory request or message: picking, pasting, listing and sending them

The factory takes text only, so images are stored on the host and their paths appended to the text for the coder to open. Used by the new-task dialog and the message box to a task, running or resting.

Consumes:
- The backend's factory image upload, which answers with the stored path

Provides:
- The wording that tells the coder to open the listed image paths with its read tool

State:
- Picked images stay in the browser until the text is sent

Facts:
- Nothing is uploaded before sending; one failed upload rejects the whole send
- The file picker offers PNG, JPEG, GIF and WebP, while pasting accepts any image type
- Pasting something that holds images attaches them and suppresses the text paste

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPanel.tsx`](AgentPanel.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](NewTaskDialog.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachImageButton`](#interface-AttachImageButton) | function | ×2 | ×2 |  | `src/frontend/features/factory/requestImages.tsx:38-59` |
| [`ImageChips`](#interface-ImageChips) | function | ×2 | ×2 |  | `src/frontend/features/factory/requestImages.tsx:61-75` |
| [`useRequestImages`](#interface-useRequestImages) | function | ×2 | ×2 | The images attached to a request or message until it is sent. | `src/frontend/features/factory/requestImages.tsx:14-36` |
| [`withImages`](#interface-withImages) | function | ×1 | ×1 | `text` followed by the stored images' paths: the factory takes text only, the coder opens the paths. | `src/frontend/features/factory/requestImages.tsx:9-11` |

<a id="interface-AttachImageButton"></a>

**`AttachImageButton`** · `src/frontend/features/factory/requestImages.tsx:38-59` · function · ×2 files · ×2 uses

```tsx
export function AttachImageButton({ onPick, disabled, className }: { onPick: (files: File[]) => void; disabled?: boolean; className?: string })
```

<a id="interface-ImageChips"></a>

**`ImageChips`** · `src/frontend/features/factory/requestImages.tsx:61-75` · function · ×2 files · ×2 uses

```tsx
export function ImageChips({ images, onRemove }: { images: readonly File[]; onRemove: (index: number) => void })
```

<a id="interface-useRequestImages"></a>

**`useRequestImages`** · `src/frontend/features/factory/requestImages.tsx:14-36` · function · ×2 files · ×2 uses

```tsx
export function useRequestImages()
```

The images attached to a request or message until it is sent.

<a id="interface-withImages"></a>

**`withImages`** · `src/frontend/features/factory/requestImages.tsx:9-11` · function · ×1 files · ×1 uses

```tsx
export function withImages(text: string, paths: readonly string[]): string
```

`text` followed by the stored images' paths: the factory takes text only, the coder opens the paths.
