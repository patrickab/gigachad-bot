# `src/frontend/lib/backend/urls.ts`

?

## Directory

- [`src/frontend/lib/backend/`](../backend.md)

## Imports

- [`src/frontend/lib/backend/api/canvases.ts`](api/canvases.ts.md)
- [`src/frontend/lib/backend/config.ts`](config.ts.md)

## Imported by

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](../../features/chat/attachments.ts.md)
- [`src/frontend/features/chat/messages/SandboxOutputElement.tsx`](../../features/chat/messages/SandboxOutputElement.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentHoverCard.tsx`](../../features/chat/preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/chat/preview/AttachmentView.tsx`](../../features/chat/preview/AttachmentView.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../../features/editor/NeovimEditor.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](../../features/editor/RawFileView.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasFrameView.tsx`](../../features/editor/canvas/attachments/CanvasFrameView.tsx.md)
- [`src/frontend/features/editor/pdf/AnnotatedPdfViewer.tsx`](../../features/editor/pdf/AnnotatedPdfViewer.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/latex/AddSlide.tsx`](../../features/latex/AddSlide.tsx.md)
- [`src/frontend/features/latex/present/slideEmbeds.ts`](../../features/latex/present/slideEmbeds.ts.md)
- [`src/frontend/features/latex/useLatexBuild.ts`](../../features/latex/useLatexBuild.ts.md)
- [`src/frontend/features/notebook/serviceManager.ts`](../../features/notebook/serviceManager.ts.md)
- [`src/frontend/features/pi/piSocket.ts`](../../features/pi/piSocket.ts.md)
- [`src/frontend/features/pi/toolImages.ts`](../../features/pi/toolImages.ts.md)
- [`src/frontend/lib/backend/api/architecture.ts`](api/architecture.ts.md)
- [`src/frontend/lib/backend/api/canvases.ts`](api/canvases.ts.md)
- [`src/frontend/lib/backend/api/chat.ts`](api/chat.ts.md)
- [`src/frontend/lib/backend/api/decisions.ts`](api/decisions.ts.md)
- [`src/frontend/lib/backend/api/documents.ts`](api/documents.ts.md)
- [`src/frontend/lib/backend/api/fileroots.ts`](api/fileroots.ts.md)
- [`src/frontend/lib/backend/api/git.ts`](api/git.ts.md)
- [`src/frontend/lib/backend/api/jupyter.ts`](api/jupyter.ts.md)
- [`src/frontend/lib/backend/api/latex.ts`](api/latex.ts.md)
- [`src/frontend/lib/backend/api/learn.ts`](api/learn.ts.md)
- [`src/frontend/lib/backend/api/memory.ts`](api/memory.ts.md)
- [`src/frontend/lib/backend/api/models.ts`](api/models.ts.md)
- [`src/frontend/lib/backend/api/pi.ts`](api/pi.ts.md)
- [`src/frontend/lib/backend/api/shareLinks.ts`](api/shareLinks.ts.md)
- [`src/frontend/lib/backend/api/system.ts`](api/system.ts.md)
- [`src/frontend/lib/backend/api/uploads.ts`](api/uploads.ts.md)
- [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md)
- [`src/frontend/lib/backend/canvasStream.ts`](canvasStream.ts.md)
- [`src/frontend/lib/backend/fileWatch.ts`](fileWatch.ts.md)
- [`src/frontend/lib/backend/references.ts`](references.ts.md)
- [`src/frontend/lib/domain/canvasRender.ts`](../domain/canvasRender.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toQuery`](#interface-toQuery) | function | ×17 | ×36 | Omits null, undefined and false. Arrays repeat the key. true becomes "true". | `src/frontend/lib/backend/urls.ts:11-20` |
| [`fileViewerRawUrl`](#interface-fileViewerRawUrl) | function | ×10 | ×15 | Direct URL to a file's raw bytes (images, PDFs), usable as an `&lt;img>`/PDF src. | `src/frontend/lib/backend/urls.ts:48-50` |
| [`rewriteImages`](#interface-rewriteImages) | function | ×3 | ×3 | Point MinerU's relative `images/&lt;name>` markdown refs at the per-user library cache, keyed by the PDF's stem. | `src/frontend/lib/backend/urls.ts:38-41` |
| [`apiRoot`](#interface-apiRoot) | function | ×2 | ×2 | What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves… | `src/frontend/lib/backend/urls.ts:23-25` |
| [`chatFileUrl`](#interface-chatFileUrl) | function | ×2 | ×2 |  | `src/frontend/lib/backend/urls.ts:43-45` |
| [`encodePath`](#interface-encodePath) | function | ×2 | ×3 |  | `src/frontend/lib/backend/urls.ts:6-8` |
| [`apiWsUrl`](#interface-apiWsUrl) | function | ×1 | ×1 | WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to… | `src/frontend/lib/backend/urls.ts:71-73` |
| [`canvasMutationStreamUrl`](#interface-canvasMutationStreamUrl) | function | ×1 | ×1 |  | `src/frontend/lib/backend/urls.ts:66-68` |
| [`fileWatchUrl`](#interface-fileWatchUrl) | function | ×1 | ×1 | WebSocket that pushes the changes of watched disk files, see `backend/routes/file_watch.py`. | `src/frontend/lib/backend/urls.ts:91-93` |
| [`latexPreviewUrl`](#interface-latexPreviewUrl) | function | ×1 | ×1 | URL of the preview image of slide primitive `id` (`&lt;group>/&lt;name>`) of template set `theme`, `version` changes whenever… | `src/frontend/lib/backend/urls.ts:58-60` |
| [`neovimSessionUrl`](#interface-neovimSessionUrl) | function | ×1 | ×1 | WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`. | `src/frontend/lib/backend/urls.ts:76-78` |
| [`piMediaUrl`](#interface-piMediaUrl) | function | ×1 | ×2 | URL of a Pi tool-result image stored under `hash` (sha256), or of its 480px WebP thumbnail. Content-addressed, cached… | `src/frontend/lib/backend/urls.ts:53-55` |
| [`piSocketUrl`](#interface-piSocketUrl) | function | ×1 | ×1 | The page's one WebSocket to pi-host, every open Pi session multiplexed by `sessionId`, see `backend/routes/pi.py`. | `src/frontend/lib/backend/urls.ts:86-88` |
| [`sandboxAssetUrl`](#interface-sandboxAssetUrl) | function | ×1 | ×2 |  | `src/frontend/lib/backend/urls.ts:62-64` |
| [`terminalSessionUrl`](#interface-terminalSessionUrl) | function | ×1 | ×1 | WebSocket for one shell terminal session, see `backend/routes/terminal.py`. | `src/frontend/lib/backend/urls.ts:81-83` |

<a id="interface-toQuery"></a>

**`toQuery`** · `src/frontend/lib/backend/urls.ts:11-20` · function · ×17 files · ×36 uses

```ts
export function toQuery(params: Record<string, QueryValue>): string
```

Omits null, undefined and false. Arrays repeat the key. true becomes "true".

<a id="interface-fileViewerRawUrl"></a>

**`fileViewerRawUrl`** · `src/frontend/lib/backend/urls.ts:48-50` · function · ×10 files · ×15 uses

```ts
export function fileViewerRawUrl(path: string): string
```

Direct URL to a file's raw bytes (images, PDFs), usable as an `<img>`/PDF src.

<a id="interface-rewriteImages"></a>

**`rewriteImages`** · `src/frontend/lib/backend/urls.ts:38-41` · function · ×3 files · ×3 uses

```ts
export function rewriteImages(content: string, pdfName: string): string
```

Point MinerU's relative `images/<name>` markdown refs at the per-user library cache, keyed by the PDF's stem.

<a id="interface-apiRoot"></a>

**`apiRoot`** · `src/frontend/lib/backend/urls.ts:23-25` · function · ×2 files · ×2 uses

```ts
export function apiRoot(): string
```

What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves it under.

<a id="interface-chatFileUrl"></a>

**`chatFileUrl`** · `src/frontend/lib/backend/urls.ts:43-45` · function · ×2 files · ×2 uses

```ts
export function chatFileUrl(chatId: string, filename: string, slug: string | null = null): string
```

<a id="interface-encodePath"></a>

**`encodePath`** · `src/frontend/lib/backend/urls.ts:6-8` · function · ×2 files · ×3 uses

```ts
export function encodePath(filename: string): string
```

<a id="interface-apiWsUrl"></a>

**`apiWsUrl`** · `src/frontend/lib/backend/urls.ts:71-73` · function · ×1 files · ×1 uses

```ts
export function apiWsUrl(path: string): string
```

WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to ws(s).

<a id="interface-canvasMutationStreamUrl"></a>

**`canvasMutationStreamUrl`** · `src/frontend/lib/backend/urls.ts:66-68` · function · ×1 files · ×1 uses

```ts
export function canvasMutationStreamUrl(endpoint: CanvasEndpoint, sinceRevision: number): string
```

<a id="interface-fileWatchUrl"></a>

**`fileWatchUrl`** · `src/frontend/lib/backend/urls.ts:91-93` · function · ×1 files · ×1 uses

```ts
export function fileWatchUrl(): string
```

WebSocket that pushes the changes of watched disk files, see `backend/routes/file_watch.py`.

<a id="interface-latexPreviewUrl"></a>

**`latexPreviewUrl`** · `src/frontend/lib/backend/urls.ts:58-60` · function · ×1 files · ×1 uses

```ts
export function latexPreviewUrl(theme: string, id: string, version: number): string
```

URL of the preview image of slide primitive `id` (`<group>/<name>`) of template set `theme`, `version` changes whenever it is re-rendered.

<a id="interface-neovimSessionUrl"></a>

**`neovimSessionUrl`** · `src/frontend/lib/backend/urls.ts:76-78` · function · ×1 files · ×1 uses

```ts
export function neovimSessionUrl(): string
```

WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`.

<a id="interface-piMediaUrl"></a>

**`piMediaUrl`** · `src/frontend/lib/backend/urls.ts:53-55` · function · ×1 files · ×2 uses

```ts
export function piMediaUrl(hash: string, thumbnail = false): string
```

URL of a Pi tool-result image stored under `hash` (sha256), or of its 480px WebP thumbnail. Content-addressed, cached forever.

<a id="interface-piSocketUrl"></a>

**`piSocketUrl`** · `src/frontend/lib/backend/urls.ts:86-88` · function · ×1 files · ×1 uses

```ts
export function piSocketUrl(): string
```

The page's one WebSocket to pi-host, every open Pi session multiplexed by `sessionId`, see `backend/routes/pi.py`.

<a id="interface-sandboxAssetUrl"></a>

**`sandboxAssetUrl`** · `src/frontend/lib/backend/urls.ts:62-64` · function · ×1 files · ×2 uses

```ts
export function sandboxAssetUrl(assetPath: string): string
```

<a id="interface-terminalSessionUrl"></a>

**`terminalSessionUrl`** · `src/frontend/lib/backend/urls.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function terminalSessionUrl(): string
```

WebSocket for one shell terminal session, see `backend/routes/terminal.py`.
