# `src/frontend/features/mobile/routes.ts`

The addresses of the phone UI's pages and the query parameters they carry.

Provides:
- The one place in the code that builds links to phone pages; the pages name the parameters a second time to read them

Invariants:
- The app is a static export, so ids ride in the query string and never in a path segment
- Each page reads back exactly the parameter names written here

Facts:
- Addresses are without the base path: the Next link and router add it, a raw URL has to go through `appPath`
- The `from` of `/m/file` can come from outside, so `fileBackHref` accepts only exact opener pages: a new kind of screen that opens files must be added there, else Back leads to the canvas list

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imported by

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
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](thread/transcriptParts.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchTabs.tsx`](workbench/WorkbenchTabs.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SESSIONS_HREF`](#interface-SESSIONS_HREF) | constant | ×7 | ×9 |  | `src/frontend/features/mobile/routes.ts:6` |
| [`FACTORY_HREF`](#interface-FACTORY_HREF) | constant | ×6 | ×7 |  | `src/frontend/features/mobile/routes.ts:10` |
| [`WORKBENCH_HREF`](#interface-WORKBENCH_HREF) | constant | ×5 | ×5 |  | `src/frontend/features/mobile/routes.ts:8` |
| [`newSessionHref`](#interface-newSessionHref) | function | ×5 | ×6 |  | `src/frontend/features/mobile/routes.ts:66-68` |
| [`threadHref`](#interface-threadHref) | function | ×5 | ×5 |  | `src/frontend/features/mobile/routes.ts:20-22` |
| [`CANVASES_HREF`](#interface-CANVASES_HREF) | constant | ×4 | ×4 |  | `src/frontend/features/mobile/routes.ts:7` |
| [`FILES_HREF`](#interface-FILES_HREF) | constant | ×3 | ×5 |  | `src/frontend/features/mobile/routes.ts:9` |
| [`canvasHref`](#interface-canvasHref) | function | ×3 | ×4 | `key` is a stored canvas's key or a disk path starting with `/`. | `src/frontend/features/mobile/routes.ts:29-31` |
| [`folderHref`](#interface-folderHref) | function | ×3 | ×10 |  | `src/frontend/features/mobile/routes.ts:50-52` |
| [`MobileFileKind`](#interface-MobileFileKind) | type | ×2 | ×4 |  | `src/frontend/features/mobile/routes.ts:4` |
| [`NewSessionKind`](#interface-NewSessionKind) | type | ×2 | ×6 |  | `src/frontend/features/mobile/routes.ts:14` |
| [`chatHref`](#interface-chatHref) | function | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:24-26` |
| [`documentHref`](#interface-documentHref) | function | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:70-72` |
| [`fileHref`](#interface-fileHref) | function | ×2 | ×2 | One file's view by its kind; Back leads to `openedFrom`, the href of a canvas or of a screen of the files channel. | `src/frontend/features/mobile/routes.ts:34-36` |
| [`taskHref`](#interface-taskHref) | function | ×2 | ×2 |  | `src/frontend/features/mobile/routes.ts:58-60` |
| [`NEW_HREF`](#interface-NEW_HREF) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/routes.ts:11` |
| [`diskFileHref`](#interface-diskFileHref) | function | ×1 | ×1 |  | `src/frontend/features/mobile/routes.ts:46-48` |
| [`fileBackHref`](#interface-fileBackHref) | function | ×1 | ×1 | Where Back leads from a file view whose address carries `openedFrom`: the canvases for none and for any other page. | `src/frontend/features/mobile/routes.ts:39-44` |
| [`projectHref`](#interface-projectHref) | function | ×1 | ×3 |  | `src/frontend/features/mobile/routes.ts:54-56` |
| [`waveHref`](#interface-waveHref) | function | ×1 | ×1 |  | `src/frontend/features/mobile/routes.ts:62-64` |

<a id="interface-SESSIONS_HREF"></a>

**`SESSIONS_HREF`** · `src/frontend/features/mobile/routes.ts:6` · constant · ×7 files · ×9 uses

```ts
export const SESSIONS_HREF
```

<a id="interface-FACTORY_HREF"></a>

**`FACTORY_HREF`** · `src/frontend/features/mobile/routes.ts:10` · constant · ×6 files · ×7 uses

```ts
export const FACTORY_HREF
```

<a id="interface-WORKBENCH_HREF"></a>

**`WORKBENCH_HREF`** · `src/frontend/features/mobile/routes.ts:8` · constant · ×5 files · ×5 uses

```ts
export const WORKBENCH_HREF
```

<a id="interface-newSessionHref"></a>

**`newSessionHref`** · `src/frontend/features/mobile/routes.ts:66-68` · function · ×5 files · ×6 uses

```ts
export function newSessionHref(setup: { kind?: NewSessionKind; repo?: string; text?: string }): string
```

<a id="interface-threadHref"></a>

**`threadHref`** · `src/frontend/features/mobile/routes.ts:20-22` · function · ×5 files · ×5 uses

```ts
export function threadHref(threadId: string): string
```

<a id="interface-CANVASES_HREF"></a>

**`CANVASES_HREF`** · `src/frontend/features/mobile/routes.ts:7` · constant · ×4 files · ×4 uses

```ts
export const CANVASES_HREF
```

<a id="interface-FILES_HREF"></a>

**`FILES_HREF`** · `src/frontend/features/mobile/routes.ts:9` · constant · ×3 files · ×5 uses

```ts
export const FILES_HREF
```

<a id="interface-canvasHref"></a>

**`canvasHref`** · `src/frontend/features/mobile/routes.ts:29-31` · function · ×3 files · ×4 uses

```ts
export function canvasHref(key: string): string
```

`key` is a stored canvas's key or a disk path starting with `/`.

<a id="interface-folderHref"></a>

**`folderHref`** · `src/frontend/features/mobile/routes.ts:50-52` · function · ×3 files · ×10 uses

```ts
export function folderHref(path: string): string
```

<a id="interface-MobileFileKind"></a>

**`MobileFileKind`** · `src/frontend/features/mobile/routes.ts:4` · type · ×2 files · ×4 uses

```ts
export type MobileFileKind
```

<a id="interface-NewSessionKind"></a>

**`NewSessionKind`** · `src/frontend/features/mobile/routes.ts:14` · type · ×2 files · ×6 uses

```ts
export type NewSessionKind
```

<a id="interface-chatHref"></a>

**`chatHref`** · `src/frontend/features/mobile/routes.ts:24-26` · function · ×2 files · ×2 uses

```ts
export function chatHref(historyFile: string): string
```

<a id="interface-documentHref"></a>

**`documentHref`** · `src/frontend/features/mobile/routes.ts:70-72` · function · ×2 files · ×2 uses

```ts
export function documentHref(path: string): string
```

<a id="interface-fileHref"></a>

**`fileHref`** · `src/frontend/features/mobile/routes.ts:34-36` · function · ×2 files · ×2 uses

```ts
export function fileHref(kind: MobileFileKind, path: string, openedFrom: string): string
```

One file's view by its kind; Back leads to `openedFrom`, the href of a canvas or of a screen of the files channel.

<a id="interface-taskHref"></a>

**`taskHref`** · `src/frontend/features/mobile/routes.ts:58-60` · function · ×2 files · ×2 uses

```ts
export function taskHref(repo: string, id: string): string
```

<a id="interface-NEW_HREF"></a>

**`NEW_HREF`** · `src/frontend/features/mobile/routes.ts:11` · constant · ×1 files · ×1 uses

```ts
export const NEW_HREF
```

<a id="interface-diskFileHref"></a>

**`diskFileHref`** · `src/frontend/features/mobile/routes.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function diskFileHref(path: string): string
```

<a id="interface-fileBackHref"></a>

**`fileBackHref`** · `src/frontend/features/mobile/routes.ts:39-44` · function · ×1 files · ×1 uses

```ts
export function fileBackHref(openedFrom: string | null): string
```

Where Back leads from a file view whose address carries `openedFrom`: the canvases for none and for any other page.

<a id="interface-projectHref"></a>

**`projectHref`** · `src/frontend/features/mobile/routes.ts:54-56` · function · ×1 files · ×3 uses

```ts
export function projectHref(slug: string): string
```

<a id="interface-waveHref"></a>

**`waveHref`** · `src/frontend/features/mobile/routes.ts:62-64` · function · ×1 files · ×1 uses

```ts
export function waveHref(repo: string, id: string): string
```
