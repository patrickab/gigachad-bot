# `src/frontend/lib/backend/urls.ts`

URL builders for the backend: query strings, asset and media URLs, SSE streams and WebSocket endpoints.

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
- [`src/frontend/features/threads/threadSocket.ts`](../../features/threads/threadSocket.ts.md)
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
- [`src/frontend/lib/backend/api/threads.ts`](api/threads.ts.md)
- [`src/frontend/lib/backend/api/uploads.ts`](api/uploads.ts.md)
- [`src/frontend/lib/backend/api/workbench.ts`](api/workbench.ts.md)
- [`src/frontend/lib/backend/canvasStream.ts`](canvasStream.ts.md)
- [`src/frontend/lib/backend/factoryChanges.ts`](factoryChanges.ts.md)
- [`src/frontend/lib/backend/fileWatch.ts`](fileWatch.ts.md)
- [`src/frontend/lib/backend/references.ts`](references.ts.md)
- [`src/frontend/lib/domain/canvasRender.ts`](../domain/canvasRender.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toQuery`](#interface-toQuery) | function | ×18 | ×40 | Omits null, undefined and false. Arrays repeat the key. true becomes "true". | `src/frontend/lib/backend/urls.ts:15-24` |
| [`fileViewerRawUrl`](#interface-fileViewerRawUrl) | function | ×10 | ×15 | Direct URL to a file's raw bytes (images, PDFs), usable as an `&lt;img>`/PDF src. | `src/frontend/lib/backend/urls.ts:52-54` |
| [`rewriteImages`](#interface-rewriteImages) | function | ×3 | ×3 | Point MinerU's relative `images/&lt;name>` markdown refs at the per-user library cache, keyed by the PDF's stem. | `src/frontend/lib/backend/urls.ts:42-45` |
| [`apiRoot`](#interface-apiRoot) | function | ×2 | ×2 | What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves… | `src/frontend/lib/backend/urls.ts:27-29` |
| [`apiWsUrl`](#interface-apiWsUrl) | function | ×2 | ×2 | WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to… | `src/frontend/lib/backend/urls.ts:70-72` |
| [`chatFileUrl`](#interface-chatFileUrl) | function | ×2 | ×2 |  | `src/frontend/lib/backend/urls.ts:47-49` |
| [`encodePath`](#interface-encodePath) | function | ×2 | ×3 |  | `src/frontend/lib/backend/urls.ts:10-12` |
| [`canvasMutationStreamUrl`](#interface-canvasMutationStreamUrl) | function | ×1 | ×1 |  | `src/frontend/lib/backend/urls.ts:65-67` |
| [`fileWatchUrl`](#interface-fileWatchUrl) | function | ×1 | ×1 | WebSocket that pushes the changes of watched disk files, see `backend/routes/file_watch.py`. | `src/frontend/lib/backend/urls.ts:90-92` |
| [`latexPreviewUrl`](#interface-latexPreviewUrl) | function | ×1 | ×1 | URL of the preview image of slide primitive `id` (`&lt;group>/&lt;name>`) of template set `theme`, `version` changes whenever… | `src/frontend/lib/backend/urls.ts:57-59` |
| [`neovimSessionUrl`](#interface-neovimSessionUrl) | function | ×1 | ×1 | WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`. | `src/frontend/lib/backend/urls.ts:75-77` |
| [`sandboxAssetUrl`](#interface-sandboxAssetUrl) | function | ×1 | ×2 |  | `src/frontend/lib/backend/urls.ts:61-63` |
| [`terminalSessionUrl`](#interface-terminalSessionUrl) | function | ×1 | ×1 | WebSocket for one shell terminal session, see `backend/routes/terminal.py`. | `src/frontend/lib/backend/urls.ts:80-82` |
| [`threadsSocketUrl`](#interface-threadsSocketUrl) | function | ×1 | ×1 | The page's one WebSocket for agent threads, every watched thread multiplexed by `threadId`, see… | `src/frontend/lib/backend/urls.ts:85-87` |

<a id="interface-toQuery"></a>

**`toQuery`** · `src/frontend/lib/backend/urls.ts:15-24` · function · ×18 files · ×40 uses

```ts
export function toQuery(params: Record<string, QueryValue>): string
```

Omits null, undefined and false. Arrays repeat the key. true becomes "true".

<a id="interface-fileViewerRawUrl"></a>

**`fileViewerRawUrl`** · `src/frontend/lib/backend/urls.ts:52-54` · function · ×10 files · ×15 uses

```ts
export function fileViewerRawUrl(path: string): string
```

Direct URL to a file's raw bytes (images, PDFs), usable as an `<img>`/PDF src.

<a id="interface-rewriteImages"></a>

**`rewriteImages`** · `src/frontend/lib/backend/urls.ts:42-45` · function · ×3 files · ×3 uses

```ts
export function rewriteImages(content: string, pdfName: string): string
```

Point MinerU's relative `images/<name>` markdown refs at the per-user library cache, keyed by the PDF's stem.

<a id="interface-apiRoot"></a>

**`apiRoot`** · `src/frontend/lib/backend/urls.ts:27-29` · function · ×2 files · ×2 uses

```ts
export function apiRoot(): string
```

What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves it under.

<a id="interface-apiWsUrl"></a>

**`apiWsUrl`** · `src/frontend/lib/backend/urls.ts:70-72` · function · ×2 files · ×2 uses

```ts
export function apiWsUrl(path: string): string
```

WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to ws(s).

<a id="interface-chatFileUrl"></a>

**`chatFileUrl`** · `src/frontend/lib/backend/urls.ts:47-49` · function · ×2 files · ×2 uses

```ts
export function chatFileUrl(chatId: string, filename: string, slug: string | null = null): string
```

<a id="interface-encodePath"></a>

**`encodePath`** · `src/frontend/lib/backend/urls.ts:10-12` · function · ×2 files · ×3 uses

```ts
export function encodePath(filename: string): string
```

<a id="interface-canvasMutationStreamUrl"></a>

**`canvasMutationStreamUrl`** · `src/frontend/lib/backend/urls.ts:65-67` · function · ×1 files · ×1 uses

```ts
export function canvasMutationStreamUrl(endpoint: CanvasEndpoint, sinceRevision: number): string
```

<a id="interface-fileWatchUrl"></a>

**`fileWatchUrl`** · `src/frontend/lib/backend/urls.ts:90-92` · function · ×1 files · ×1 uses

```ts
export function fileWatchUrl(): string
```

WebSocket that pushes the changes of watched disk files, see `backend/routes/file_watch.py`.

<a id="interface-latexPreviewUrl"></a>

**`latexPreviewUrl`** · `src/frontend/lib/backend/urls.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function latexPreviewUrl(theme: string, id: string, version: number): string
```

URL of the preview image of slide primitive `id` (`<group>/<name>`) of template set `theme`, `version` changes whenever it is re-rendered.

<a id="interface-neovimSessionUrl"></a>

**`neovimSessionUrl`** · `src/frontend/lib/backend/urls.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function neovimSessionUrl(): string
```

WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`.

<a id="interface-sandboxAssetUrl"></a>

**`sandboxAssetUrl`** · `src/frontend/lib/backend/urls.ts:61-63` · function · ×1 files · ×2 uses

```ts
export function sandboxAssetUrl(assetPath: string): string
```

<a id="interface-terminalSessionUrl"></a>

**`terminalSessionUrl`** · `src/frontend/lib/backend/urls.ts:80-82` · function · ×1 files · ×1 uses

```ts
export function terminalSessionUrl(): string
```

WebSocket for one shell terminal session, see `backend/routes/terminal.py`.

<a id="interface-threadsSocketUrl"></a>

**`threadsSocketUrl`** · `src/frontend/lib/backend/urls.ts:85-87` · function · ×1 files · ×1 uses

```ts
export function threadsSocketUrl(): string
```

The page's one WebSocket for agent threads, every watched thread multiplexed by `threadId`, see `backend/routes/threads.py`.
