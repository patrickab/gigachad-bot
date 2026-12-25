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

## Imported by

- [`src/frontend/features/mobile/MobileComposer.tsx`](MobileComposer.tsx.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](chat/useChatSession.ts.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](thread/ThreadConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isImageFile`](#interface-isImageFile) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/composerFiles.ts:11` |
| [`oneByOne`](#interface-oneByOne) | function | ×2 | ×2 | `work` for one file after another: camera photos decoded all at once can exceed a phone's memory. | `src/frontend/features/mobile/composerFiles.ts:35-39` |
| [`outgoingImages`](#interface-outgoingImages) | function | ×2 | ×2 | The composer's images as an agent thread takes them. | `src/frontend/features/mobile/composerFiles.ts:51-57` |
| [`scaledPhoto`](#interface-scaledPhoto) | function | ×2 | ×2 | `file` at most `MAX_EDGE_PX` on its long edge; itself when it is small enough or the browser cannot decode it. | `src/frontend/features/mobile/composerFiles.ts:14-32` |
| [`filesOfMessage`](#interface-filesOfMessage) | function | ×1 | ×1 | The images of a message taken off the queue, for the composer. | `src/frontend/features/mobile/composerFiles.ts:60-65` |

<a id="interface-isImageFile"></a>

**`isImageFile`** · `src/frontend/features/mobile/composerFiles.ts:11` · constant · ×3 files · ×4 uses

```ts
export const isImageFile
```

<a id="interface-oneByOne"></a>

**`oneByOne`** · `src/frontend/features/mobile/composerFiles.ts:35-39` · function · ×2 files · ×2 uses

```ts
export async function oneByOne<T>(files: readonly File[], work: (file: File) => Promise<T>): Promise<T[]>
```

`work` for one file after another: camera photos decoded all at once can exceed a phone's memory.

<a id="interface-outgoingImages"></a>

**`outgoingImages`** · `src/frontend/features/mobile/composerFiles.ts:51-57` · function · ×2 files · ×2 uses

```ts
export function outgoingImages(files: readonly File[]): Promise<OutgoingImage[]>
```

The composer's images as an agent thread takes them.

<a id="interface-scaledPhoto"></a>

**`scaledPhoto`** · `src/frontend/features/mobile/composerFiles.ts:14-32` · function · ×2 files · ×2 uses

```ts
export async function scaledPhoto(file: File): Promise<File>
```

`file` at most `MAX_EDGE_PX` on its long edge; itself when it is small enough or the browser cannot decode it.

<a id="interface-filesOfMessage"></a>

**`filesOfMessage`** · `src/frontend/features/mobile/composerFiles.ts:60-65` · function · ×1 files · ×1 uses

```ts
export function filesOfMessage(message: TakenBackMessage): File[]
```

The images of a message taken off the queue, for the composer.
