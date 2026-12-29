# `src/frontend/features/mobile/composerFiles.ts`

Prepares the files of the phone's message box, shrinking large photos before they are sent to an agent.

A phone camera's original is many megabytes, which a mobile connection sends slowly and the model scales down anyway.

Consumes:
- The browser's bitmap decoding and canvas encoding

Provides:
- Images at most 2000 px on the long edge, at quality 0.85
- Conversion between composer files and a thread's base64 images

Facts:
- PNG and WebP keep their format for transparency; other formats become JPEG
- GIF and SVG are never rescaled, and an image within the limit is sent unchanged

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/mobile/MobileComposer.tsx`](MobileComposer.tsx.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](chat/useChatSession.ts.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](thread/ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isImageFile`](#interface-isImageFile) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/composerFiles.ts:12` |
| [`oneByOne`](#interface-oneByOne) | function | ×2 | ×2 | `work` for one file after another: camera photos decoded all at once can exceed a phone's memory. | `src/frontend/features/mobile/composerFiles.ts:36-40` |
| [`outgoingImages`](#interface-outgoingImages) | function | ×2 | ×2 |  | `src/frontend/features/mobile/composerFiles.ts:42-48` |
| [`scaledPhoto`](#interface-scaledPhoto) | function | ×2 | ×2 | `file` with a long edge of at most `MAX_EDGE_PX`; unchanged when small enough or the browser cannot decode it. | `src/frontend/features/mobile/composerFiles.ts:15-33` |
| [`filesOfMessage`](#interface-filesOfMessage) | function | ×1 | ×1 |  | `src/frontend/features/mobile/composerFiles.ts:50-52` |

<a id="interface-isImageFile"></a>

**`isImageFile`** · `src/frontend/features/mobile/composerFiles.ts:12` · constant · ×3 files · ×4 uses

```ts
export const isImageFile
```

<a id="interface-oneByOne"></a>

**`oneByOne`** · `src/frontend/features/mobile/composerFiles.ts:36-40` · function · ×2 files · ×2 uses

```ts
export async function oneByOne<T>(files: readonly File[], work: (file: File) => Promise<T>): Promise<T[]>
```

`work` for one file after another: camera photos decoded all at once can exceed a phone's memory.

<a id="interface-outgoingImages"></a>

**`outgoingImages`** · `src/frontend/features/mobile/composerFiles.ts:42-48` · function · ×2 files · ×2 uses

```ts
export function outgoingImages(files: readonly File[]): Promise<OutgoingImage[]>
```

<a id="interface-scaledPhoto"></a>

**`scaledPhoto`** · `src/frontend/features/mobile/composerFiles.ts:15-33` · function · ×2 files · ×2 uses

```ts
export async function scaledPhoto(file: File): Promise<File>
```

`file` with a long edge of at most `MAX_EDGE_PX`; unchanged when small enough or the browser cannot decode it.

<a id="interface-filesOfMessage"></a>

**`filesOfMessage`** · `src/frontend/features/mobile/composerFiles.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function filesOfMessage(message: TakenBackMessage): File[]
```
