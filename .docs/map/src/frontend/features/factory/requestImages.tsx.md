# `src/frontend/features/factory/requestImages.tsx`

Attaching images to a factory request or message: picking, pasting, listing and sending them

The factory takes text only, so images are stored on the host and their paths appended to the text for the coder to open. Used by the new-task dialog and the message box to a task, running or resting.

Consumes:
- The backend's factory image upload, which answers with the stored path

Provides:
- The wording that tells the coder to open the listed image paths with its read tool
- Picked images kept per draft key, so they outlive the view that picked them

State:
- A module store of picked files per draft key, in memory only: a reload loses them

Facts:
- Nothing is uploaded before sending; one failed upload rejects the whole send
- Clearing drops only the images the caller saw, keeping any attached since
- The file picker offers PNG, JPEG, GIF and WebP, while pasting accepts any image type
- Pasting something that holds images attaches them and suppresses the text paste

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/factory/AgentPanel.tsx`](AgentPanel.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](NewTaskDialog.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachImageButton`](#interface-AttachImageButton) | function | ×2 | ×2 |  | `src/frontend/features/factory/requestImages.tsx:52-73` |
| [`ImageChips`](#interface-ImageChips) | function | ×2 | ×2 |  | `src/frontend/features/factory/requestImages.tsx:75-89` |
| [`useRequestImages`](#interface-useRequestImages) | function | ×2 | ×2 | The images attached to the request or message of `draftKey` until it is sent. | `src/frontend/features/factory/requestImages.tsx:27-50` |
| [`withImages`](#interface-withImages) | function | ×1 | ×1 | `text` followed by the stored images' paths: the factory takes text only, the coder opens the paths. | `src/frontend/features/factory/requestImages.tsx:22-24` |

<a id="interface-AttachImageButton"></a>

**`AttachImageButton`** · `src/frontend/features/factory/requestImages.tsx:52-73` · function · ×2 files · ×2 uses

```tsx
export function AttachImageButton({ onPick, disabled, className }: { onPick: (files: File[]) => void; disabled?: boolean; className?: string })
```

<a id="interface-ImageChips"></a>

**`ImageChips`** · `src/frontend/features/factory/requestImages.tsx:75-89` · function · ×2 files · ×2 uses

```tsx
export function ImageChips({ images, onRemove }: { images: readonly File[]; onRemove: (index: number) => void })
```

<a id="interface-useRequestImages"></a>

**`useRequestImages`** · `src/frontend/features/factory/requestImages.tsx:27-50` · function · ×2 files · ×2 uses

```tsx
export function useRequestImages(draftKey: string)
```

The images attached to the request or message of `draftKey` until it is sent.

<a id="interface-withImages"></a>

**`withImages`** · `src/frontend/features/factory/requestImages.tsx:22-24` · function · ×1 files · ×1 uses

```tsx
export function withImages(text: string, paths: readonly string[]): string
```

`text` followed by the stored images' paths: the factory takes text only, the coder opens the paths.
