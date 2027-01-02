# `src/frontend/features/mobile/routes.ts`

The addresses of the phone UI's pages and the query parameters they carry.

Consumes:
- The app's base path

Provides:
- The place that builds links to phone pages; the pages name the parameters a second time to read them
- Reading the shown thread back from a page's address, which notifications use to skip the session in view

Invariants:
- The app is a static export, so ids ride in the query string and never in a path segment
- Each page reads back exactly the parameter names written here

Facts:
- Built addresses are without the base path: the Next link and router add it, a raw URL has to go through `appPath`
- Reading a thread compares the browser's pathname, which carries the base path, so it adds it first
- The `from` of `/m/file` can come from outside, so `fileBackHref` accepts only exact opener pages: a new kind of screen that opens files must be added there, else Back leads to the canvas list

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/layout.tsx`](../../app/layout.tsx.md)
- [`src/frontend/app/m/canvas/page.tsx`](../../app/m/canvas/page.tsx.md)
- [`src/frontend/app/m/canvases/page.tsx`](../../app/m/canvases/page.tsx.md)
- [`src/frontend/app/m/chat/page.tsx`](../../app/m/chat/page.tsx.md)
- [`src/frontend/app/m/document/page.tsx`](../../app/m/document/page.tsx.md)
- [`src/frontend/app/m/file/page.tsx`](../../app/m/file/page.tsx.md)
- [`src/frontend/app/m/new/page.tsx`](../../app/m/new/page.tsx.md)
- [`src/frontend/app/m/page.tsx`](../../app/m/page.tsx.md)
- [`src/frontend/app/m/task/page.tsx`](../../app/m/task/page.tsx.md)
- [`src/frontend/app/m/thread/page.tsx`](../../app/m/thread/page.tsx.md)
- [`src/frontend/app/m/wave/page.tsx`](../../app/m/wave/page.tsx.md)
- [`src/frontend/app/m/workbench/page.tsx`](../../app/m/workbench/page.tsx.md)
- [`src/frontend/features/mobile/MobileClient.tsx`](MobileClient.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](MobileScreen.tsx.md)
- [`src/frontend/features/mobile/PhoneOffer.tsx`](PhoneOffer.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](factory/FactoryRows.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchTabs.tsx`](workbench/WorkbenchTabs.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SESSIONS_HREF`](#interface-SESSIONS_HREF) | constant | ×8 | ×10 |  | `src/frontend/features/mobile/routes.ts:7` |
| [`FACTORY_HREF`](#interface-FACTORY_HREF) | constant | ×6 | ×7 |  | `src/frontend/features/mobile/routes.ts:11` |
| [`WORKBENCH_HREF`](#interface-WORKBENCH_HREF) | constant | ×5 | ×5 |  | `src/frontend/features/mobile/routes.ts:9` |
| [`newSessionHref`](#interface-newSessionHref) | function | ×5 | ×6 |  | `src/frontend/features/mobile/routes.ts:73-75` |
| [`CANVASES_HREF`](#interface-CANVASES_HREF) | constant | ×4 | ×5 |  | `src/frontend/features/mobile/routes.ts:8` |
| [`threadHref`](#interface-threadHref) | function | ×4 | ×4 |  | `src/frontend/features/mobile/routes.ts:22-24` |
| [`FILES_HREF`](#interface-FILES_HREF) | constant | ×3 | ×5 |  | `src/frontend/features/mobile/routes.ts:10` |
| [`canvasHref`](#interface-canvasHref) | function | ×3 | ×4 | `key` is a stored canvas's key or a disk path starting with `/`. | `src/frontend/features/mobile/routes.ts:36-38` |
| [`documentHref`](#interface-documentHref) | function | ×3 | ×3 |  | `src/frontend/features/mobile/routes.ts:77-79` |
| [`folderHref`](#interface-folderHref) | function | ×3 | ×10 |  | `src/frontend/features/mobile/routes.ts:57-59` |
| [`MobileFileKind`](#interface-MobileFileKind) | type | ×2 | ×4 |  | `src/frontend/features/mobile/routes.ts:5` |
| [`NewSessionKind`](#interface-NewSessionKind) | type | ×2 | ×6 |  | `src/frontend/features/mobile/routes.ts:16` |
| [`chatHref`](#interface-chatHref) | function | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:31-33` |
| [`fileHref`](#interface-fileHref) | function | ×2 | ×2 | One file's view by its kind; Back leads to `openedFrom`, the href of a canvas or of a screen of the files channel. | `src/frontend/features/mobile/routes.ts:41-43` |
| [`taskHref`](#interface-taskHref) | function | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:65-67` |
| [`NEW_HREF`](#interface-NEW_HREF) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/routes.ts:12` |
| [`diskFileHref`](#interface-diskFileHref) | function | ×1 | ×3 |  | `src/frontend/features/mobile/routes.ts:53-55` |
| [`fileBackHref`](#interface-fileBackHref) | function | ×1 | ×1 | Where Back leads from a file view whose address carries `openedFrom`: the canvases for none and for any other page. | `src/frontend/features/mobile/routes.ts:46-51` |
| [`projectHref`](#interface-projectHref) | function | ×1 | ×3 |  | `src/frontend/features/mobile/routes.ts:61-63` |
| [`threadOfAddress`](#interface-threadOfAddress) | function | ×1 | ×1 | The thread a page's address shows, null for any page but a thread's. | `src/frontend/features/mobile/routes.ts:27-29` |
| [`waveHref`](#interface-waveHref) | function | ×1 | ×1 |  | `src/frontend/features/mobile/routes.ts:69-71` |

<a id="interface-SESSIONS_HREF"></a>

**`SESSIONS_HREF`** · `src/frontend/features/mobile/routes.ts:7` · constant · ×8 files · ×10 uses

```ts
export const SESSIONS_HREF
```

<a id="interface-FACTORY_HREF"></a>

**`FACTORY_HREF`** · `src/frontend/features/mobile/routes.ts:11` · constant · ×6 files · ×7 uses

```ts
export const FACTORY_HREF
```

<a id="interface-WORKBENCH_HREF"></a>

**`WORKBENCH_HREF`** · `src/frontend/features/mobile/routes.ts:9` · constant · ×5 files · ×5 uses

```ts
export const WORKBENCH_HREF
```

<a id="interface-newSessionHref"></a>

**`newSessionHref`** · `src/frontend/features/mobile/routes.ts:73-75` · function · ×5 files · ×6 uses

```ts
export function newSessionHref(setup: { kind?: NewSessionKind; repo?: string; text?: string }): string
```

<a id="interface-CANVASES_HREF"></a>

**`CANVASES_HREF`** · `src/frontend/features/mobile/routes.ts:8` · constant · ×4 files · ×5 uses

```ts
export const CANVASES_HREF
```

<a id="interface-threadHref"></a>

**`threadHref`** · `src/frontend/features/mobile/routes.ts:22-24` · function · ×4 files · ×4 uses

```ts
export function threadHref(threadId: string): string
```

<a id="interface-FILES_HREF"></a>

**`FILES_HREF`** · `src/frontend/features/mobile/routes.ts:10` · constant · ×3 files · ×5 uses

```ts
export const FILES_HREF
```

<a id="interface-canvasHref"></a>

**`canvasHref`** · `src/frontend/features/mobile/routes.ts:36-38` · function · ×3 files · ×4 uses

```ts
export function canvasHref(key: string): string
```

`key` is a stored canvas's key or a disk path starting with `/`.

<a id="interface-documentHref"></a>

**`documentHref`** · `src/frontend/features/mobile/routes.ts:77-79` · function · ×3 files · ×3 uses

```ts
export function documentHref(path: string): string
```

<a id="interface-folderHref"></a>

**`folderHref`** · `src/frontend/features/mobile/routes.ts:57-59` · function · ×3 files · ×10 uses

```ts
export function folderHref(path: string): string
```

<a id="interface-MobileFileKind"></a>

**`MobileFileKind`** · `src/frontend/features/mobile/routes.ts:5` · type · ×2 files · ×4 uses

```ts
export type MobileFileKind
```

<a id="interface-NewSessionKind"></a>

**`NewSessionKind`** · `src/frontend/features/mobile/routes.ts:16` · type · ×2 files · ×6 uses

```ts
export type NewSessionKind
```

<a id="interface-chatHref"></a>

**`chatHref`** · `src/frontend/features/mobile/routes.ts:31-33` · function · ×2 files · ×2 uses

```ts
export function chatHref(historyFile: string): string
```

<a id="interface-fileHref"></a>

**`fileHref`** · `src/frontend/features/mobile/routes.ts:41-43` · function · ×2 files · ×2 uses

```ts
export function fileHref(kind: MobileFileKind, path: string, openedFrom: string): string
```

One file's view by its kind; Back leads to `openedFrom`, the href of a canvas or of a screen of the files channel.

<a id="interface-taskHref"></a>

**`taskHref`** · `src/frontend/features/mobile/routes.ts:65-67` · function · ×2 files · ×2 uses

```ts
export function taskHref(repo: string, id: string): string
```

<a id="interface-NEW_HREF"></a>

**`NEW_HREF`** · `src/frontend/features/mobile/routes.ts:12` · constant · ×1 files · ×1 uses

```ts
export const NEW_HREF
```

<a id="interface-diskFileHref"></a>

**`diskFileHref`** · `src/frontend/features/mobile/routes.ts:53-55` · function · ×1 files · ×3 uses

```ts
export function diskFileHref(path: string): string
```

<a id="interface-fileBackHref"></a>

**`fileBackHref`** · `src/frontend/features/mobile/routes.ts:46-51` · function · ×1 files · ×1 uses

```ts
export function fileBackHref(openedFrom: string | null): string
```

Where Back leads from a file view whose address carries `openedFrom`: the canvases for none and for any other page.

<a id="interface-projectHref"></a>

**`projectHref`** · `src/frontend/features/mobile/routes.ts:61-63` · function · ×1 files · ×3 uses

```ts
export function projectHref(slug: string): string
```

<a id="interface-threadOfAddress"></a>

**`threadOfAddress`** · `src/frontend/features/mobile/routes.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function threadOfAddress({ pathname, search }: Pick<Location, "pathname" | "search">): string | null
```

The thread a page's address shows, null for any page but a thread's.

<a id="interface-waveHref"></a>

**`waveHref`** · `src/frontend/features/mobile/routes.ts:69-71` · function · ×1 files · ×1 uses

```ts
export function waveHref(repo: string, id: string): string
```
