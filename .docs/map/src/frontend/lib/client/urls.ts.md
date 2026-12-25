# `src/frontend/lib/client/urls.ts`

Builds the backend URLs the frontend uses directly: files, images, embedded pages, event streams and WebSockets.

Consumes:
- The platform's API base, read at each call because the desktop app picks its server late

Provides:
- URLs usable as image, PDF, page, EventSource and WebSocket addresses
- Query-string and path encoding for hand-built request paths

Invariants:
- Asset URLs use the database's namespaces, never the local file system layout, because they are part of a stored attachment's identity
- No URL is built once and kept at module level: the API base can change after load

Facts:
- The query builder drops `false` as well as null and undefined: a flag whose backend default is true cannot be switched off through it
- Path encoding keeps slashes as separators; ids that may hold a slash but are one segment need `encodeURIComponent` instead
- A raw file URL's `version` exists only to make the browser read a changed file again
- WebSocket URLs only swap the base's `http` for `ws`, so the API base has to be an absolute URL

## Directory

- [`src/frontend/lib/client/`](../client.md)

## Imports

- [`src/frontend/lib/client/api/canvases.ts`](api/canvases.ts.md)
- [`src/frontend/lib/client/setup.ts`](setup.ts.md)

## Imported by

- [`src/frontend/lib/client/api/canvases.ts`](api/canvases.ts.md)
- [`src/frontend/lib/client/api/chat.ts`](api/chat.ts.md)
- [`src/frontend/lib/client/api/fileroots.ts`](api/fileroots.ts.md)
- [`src/frontend/lib/client/api/jupyter.ts`](api/jupyter.ts.md)
- [`src/frontend/lib/client/api/references.ts`](api/references.ts.md)
- [`src/frontend/lib/client/api/threads.ts`](api/threads.ts.md)
- [`src/frontend/lib/client/api/uploads.ts`](api/uploads.ts.md)
- [`src/frontend/lib/client/http/request.ts`](http/request.ts.md)
- [`src/frontend/lib/client/index.ts`](index.ts.md)
- [`src/frontend/lib/client/streams/canvas.ts`](streams/canvas.ts.md)
- [`src/frontend/lib/client/streams/factoryChanges.ts`](streams/factoryChanges.ts.md)
- [`src/frontend/lib/client/streams/fileWatch.ts`](streams/fileWatch.ts.md)
- [`src/frontend/lib/client/streams/pluginLive.ts`](streams/pluginLive.ts.md)
- [`src/frontend/lib/client/streams/threadBrowser.ts`](streams/threadBrowser.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](streams/threadSocket.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fileViewerRawUrl`](#interface-fileViewerRawUrl) | function | ×13 | ×17 | Direct URL to a file's raw bytes (images, PDFs), usable as an `&lt;img>`/PDF src; a new `version` makes the browser read a… | `src/frontend/lib/client/urls.ts:52-55` |
| [`apiRoot`](#interface-apiRoot) | function | ×3 | ×3 | What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves… | `src/frontend/lib/client/urls.ts:27-29` |
| [`apiWsUrl`](#interface-apiWsUrl) | function | ×3 | ×3 | WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to… | `src/frontend/lib/client/urls.ts:82-84` |
| [`rewriteImages`](#interface-rewriteImages) | function | ×3 | ×3 | Point MinerU's relative `images/&lt;name>` markdown refs at the per-user library cache, keyed by the PDF's stem. | `src/frontend/lib/client/urls.ts:42-45` |
| [`chatFileUrl`](#interface-chatFileUrl) | function | ×2 | ×2 |  | `src/frontend/lib/client/urls.ts:47-49` |
| [`encodePath`](#interface-encodePath) | function | ×2 | ×2 |  | `src/frontend/lib/client/urls.ts:10-12` |
| [`threadWidgetPageUrl`](#interface-threadWidgetPageUrl) | function | ×2 | ×2 | A widget of a thread as a page of its own, in a sandbox without access to the app. | `src/frontend/lib/client/urls.ts:58-60` |
| [`toQuery`](#interface-toQuery) | function | ×2 | ×3 | Omits null, undefined and false. Arrays repeat the key. true becomes "true". | `src/frontend/lib/client/urls.ts:15-24` |
| [`canvasMutationStreamUrl`](#interface-canvasMutationStreamUrl) | function | ×1 | ×1 | SSE feed of a share link's canvas, see `backend/routes/share_links.py`. | `src/frontend/lib/client/urls.ts:77-79` |
| [`canvasSocketUrl`](#interface-canvasSocketUrl) | function | ×1 | ×1 | The page's one WebSocket for the canvases it follows, see `backend/routes/canvases.py`. | `src/frontend/lib/client/urls.ts:87-89` |
| [`fileWatchUrl`](#interface-fileWatchUrl) | function | ×1 | ×1 | WebSocket that pushes the changes of watched disk files, see `backend/routes/file_watch.py`. | `src/frontend/lib/client/urls.ts:112-114` |
| [`latexPreviewUrl`](#interface-latexPreviewUrl) | function | ×1 | ×1 | URL of the preview image of slide primitive `id` (`&lt;group>/&lt;name>`) of template set `theme`, `version` changes whenever… | `src/frontend/lib/client/urls.ts:63-65` |
| [`neovimSessionUrl`](#interface-neovimSessionUrl) | function | ×1 | ×1 | WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`. | `src/frontend/lib/client/urls.ts:92-94` |
| [`repoMapExplorerUrl`](#interface-repoMapExplorerUrl) | function | ×1 | ×2 | The repo-map explorer's page on `repository`, by its name in the repo map. | `src/frontend/lib/client/urls.ts:68-70` |
| [`sandboxAssetUrl`](#interface-sandboxAssetUrl) | function | ×1 | ×2 |  | `src/frontend/lib/client/urls.ts:72-74` |
| [`terminalSessionUrl`](#interface-terminalSessionUrl) | function | ×1 | ×1 | WebSocket for one shell terminal session, see `backend/routes/terminal.py`. | `src/frontend/lib/client/urls.ts:97-99` |
| [`threadBrowserUrl`](#interface-threadBrowserUrl) | function | ×1 | ×1 | WebSocket streaming one thread's browser and taking the owner's input, see `backend/routes/threads.py`. | `src/frontend/lib/client/urls.ts:107-109` |
| [`threadsSocketUrl`](#interface-threadsSocketUrl) | function | ×1 | ×1 | The page's one WebSocket for agent threads, every watched thread multiplexed by `threadId`, see… | `src/frontend/lib/client/urls.ts:102-104` |

<a id="interface-fileViewerRawUrl"></a>

**`fileViewerRawUrl`** · `src/frontend/lib/client/urls.ts:52-55` · function · ×13 files · ×17 uses

```ts
export function fileViewerRawUrl(path: string, version = 0): string
```

Direct URL to a file's raw bytes (images, PDFs), usable as an `<img>`/PDF src; a new `version` makes the browser read a changed file again.

<a id="interface-apiRoot"></a>

**`apiRoot`** · `src/frontend/lib/client/urls.ts:27-29` · function · ×3 files · ×3 uses

```ts
export function apiRoot(): string
```

What the backend's root-relative paths (`/api/assets/...`) resolve against: its origin, plus the prefix a proxy serves it under.

<a id="interface-apiWsUrl"></a>

**`apiWsUrl`** · `src/frontend/lib/client/urls.ts:82-84` · function · ×3 files · ×3 uses

```ts
export function apiWsUrl(path: string): string
```

WebSocket URL of the backend route at `path` (with its leading slash): the backend base URL with its scheme switched to ws(s).

<a id="interface-rewriteImages"></a>

**`rewriteImages`** · `src/frontend/lib/client/urls.ts:42-45` · function · ×3 files · ×3 uses

```ts
export function rewriteImages(content: string, pdfName: string): string
```

Point MinerU's relative `images/<name>` markdown refs at the per-user library cache, keyed by the PDF's stem.

<a id="interface-chatFileUrl"></a>

**`chatFileUrl`** · `src/frontend/lib/client/urls.ts:47-49` · function · ×2 files · ×2 uses

```ts
export function chatFileUrl(chatId: string, filename: string, slug: string | null = null): string
```

<a id="interface-encodePath"></a>

**`encodePath`** · `src/frontend/lib/client/urls.ts:10-12` · function · ×2 files · ×2 uses

```ts
export function encodePath(filename: string): string
```

<a id="interface-threadWidgetPageUrl"></a>

**`threadWidgetPageUrl`** · `src/frontend/lib/client/urls.ts:58-60` · function · ×2 files · ×2 uses

```ts
export function threadWidgetPageUrl(threadId: string, widget: string): string
```

A widget of a thread as a page of its own, in a sandbox without access to the app.

<a id="interface-toQuery"></a>

**`toQuery`** · `src/frontend/lib/client/urls.ts:15-24` · function · ×2 files · ×3 uses

```ts
export function toQuery(params: Record<string, QueryValue>): string
```

Omits null, undefined and false. Arrays repeat the key. true becomes "true".

<a id="interface-canvasMutationStreamUrl"></a>

**`canvasMutationStreamUrl`** · `src/frontend/lib/client/urls.ts:77-79` · function · ×1 files · ×1 uses

```ts
export function canvasMutationStreamUrl(endpoint: CanvasEndpoint, sinceRevision: number): string
```

SSE feed of a share link's canvas, see `backend/routes/share_links.py`.

<a id="interface-canvasSocketUrl"></a>

**`canvasSocketUrl`** · `src/frontend/lib/client/urls.ts:87-89` · function · ×1 files · ×1 uses

```ts
export function canvasSocketUrl(): string
```

The page's one WebSocket for the canvases it follows, see `backend/routes/canvases.py`.

<a id="interface-fileWatchUrl"></a>

**`fileWatchUrl`** · `src/frontend/lib/client/urls.ts:112-114` · function · ×1 files · ×1 uses

```ts
export function fileWatchUrl(): string
```

WebSocket that pushes the changes of watched disk files, see `backend/routes/file_watch.py`.

<a id="interface-latexPreviewUrl"></a>

**`latexPreviewUrl`** · `src/frontend/lib/client/urls.ts:63-65` · function · ×1 files · ×1 uses

```ts
export function latexPreviewUrl(theme: string, id: string, version: number): string
```

URL of the preview image of slide primitive `id` (`<group>/<name>`) of template set `theme`, `version` changes whenever it is re-rendered.

<a id="interface-neovimSessionUrl"></a>

**`neovimSessionUrl`** · `src/frontend/lib/client/urls.ts:92-94` · function · ×1 files · ×1 uses

```ts
export function neovimSessionUrl(): string
```

WebSocket for one Neovim terminal session, see `backend/routes/neovim.py`.

<a id="interface-repoMapExplorerUrl"></a>

**`repoMapExplorerUrl`** · `src/frontend/lib/client/urls.ts:68-70` · function · ×1 files · ×2 uses

```ts
export function repoMapExplorerUrl(repository: string): string
```

The repo-map explorer's page on `repository`, by its name in the repo map.

<a id="interface-sandboxAssetUrl"></a>

**`sandboxAssetUrl`** · `src/frontend/lib/client/urls.ts:72-74` · function · ×1 files · ×2 uses

```ts
export function sandboxAssetUrl(assetPath: string): string
```

<a id="interface-terminalSessionUrl"></a>

**`terminalSessionUrl`** · `src/frontend/lib/client/urls.ts:97-99` · function · ×1 files · ×1 uses

```ts
export function terminalSessionUrl(): string
```

WebSocket for one shell terminal session, see `backend/routes/terminal.py`.

<a id="interface-threadBrowserUrl"></a>

**`threadBrowserUrl`** · `src/frontend/lib/client/urls.ts:107-109` · function · ×1 files · ×1 uses

```ts
export function threadBrowserUrl(threadId: string): string
```

WebSocket streaming one thread's browser and taking the owner's input, see `backend/routes/threads.py`.

<a id="interface-threadsSocketUrl"></a>

**`threadsSocketUrl`** · `src/frontend/lib/client/urls.ts:102-104` · function · ×1 files · ×1 uses

```ts
export function threadsSocketUrl(): string
```

The page's one WebSocket for agent threads, every watched thread multiplexed by `threadId`, see `backend/routes/threads.py`.
