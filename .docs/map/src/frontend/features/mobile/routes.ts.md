# `src/frontend/features/mobile/routes.ts`

The addresses of the phone UI's pages and the query parameters they carry.

Provides:
- The one place in the code that builds links to phone pages; the pages name the parameters a second time to read them

Invariants:
- The app is a static export, so ids ride in the query string and never in a path segment
- Each page reads back exactly the parameter names written here

Facts:
- Addresses are without the base path: the Next link and router add it, a raw URL has to go through `appPath`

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
| [`SESSIONS_HREF`](#interface-SESSIONS_HREF) | constant | ×7 | ×9 |  | `src/frontend/features/mobile/routes.ts:8` |
| [`FACTORY_HREF`](#interface-FACTORY_HREF) | constant | ×6 | ×6 |  | `src/frontend/features/mobile/routes.ts:12` |
| [`CANVASES_HREF`](#interface-CANVASES_HREF) | constant | ×5 | ×6 |  | `src/frontend/features/mobile/routes.ts:9` |
| [`WORKBENCH_HREF`](#interface-WORKBENCH_HREF) | constant | ×5 | ×5 |  | `src/frontend/features/mobile/routes.ts:10` |
| [`newSessionHref`](#interface-newSessionHref) | function | ×5 | ×6 | The new-session screen, set up for a kind, a folder and a first text; the page reads `kind`, `repo` and `text`. | `src/frontend/features/mobile/routes.ts:68-70` |
| [`threadHref`](#interface-threadHref) | function | ×5 | ×5 | One thread's session; the page reads `id`. | `src/frontend/features/mobile/routes.ts:23-25` |
| [`FILES_HREF`](#interface-FILES_HREF) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/routes.ts:11` |
| [`canvasHref`](#interface-canvasHref) | function | ×3 | ×3 | One canvas by its stored key or a disk path starting with `/`; the page reads `key`. | `src/frontend/features/mobile/routes.ts:33-35` |
| [`folderHref`](#interface-folderHref) | function | ×3 | ×8 | One folder of a file root; the page reads `path`. | `src/frontend/features/mobile/routes.ts:48-50` |
| [`MobileFileKind`](#interface-MobileFileKind) | type | ×2 | ×4 |  | `src/frontend/features/mobile/routes.ts:6` |
| [`NewSessionKind`](#interface-NewSessionKind) | type | ×2 | ×6 | What the new-session screen starts. | `src/frontend/features/mobile/routes.ts:16` |
| [`chatHref`](#interface-chatHref) | function | ×2 | ×2 | One chat session by its history file; the page reads `file`. | `src/frontend/features/mobile/routes.ts:28-30` |
| [`documentHref`](#interface-documentHref) | function | ×2 | ×2 | One workbench document by its listed path; the page reads `path`. | `src/frontend/features/mobile/routes.ts:73-75` |
| [`fileHref`](#interface-fileHref) | function | ×2 | ×2 | One attachment's file view; the page reads `kind` and `path`. | `src/frontend/features/mobile/routes.ts:38-40` |
| [`taskHref`](#interface-taskHref) | function | ×2 | ×2 | One factory task; the page reads `repo` and `id`. | `src/frontend/features/mobile/routes.ts:58-60` |
| [`NEW_HREF`](#interface-NEW_HREF) | constant | ×1 | ×1 |  | `src/frontend/features/mobile/routes.ts:13` |
| [`diskFileHref`](#interface-diskFileHref) | function | ×1 | ×1 | One file of a file root by its disk path, shown by its type; the page reads `path`. | `src/frontend/features/mobile/routes.ts:43-45` |
| [`projectHref`](#interface-projectHref) | function | ×1 | ×1 | One project's documents; the page reads `project`. | `src/frontend/features/mobile/routes.ts:53-55` |
| [`waveHref`](#interface-waveHref) | function | ×1 | ×1 | One factory wave; the page reads `repo` and `id`. | `src/frontend/features/mobile/routes.ts:63-65` |

<a id="interface-SESSIONS_HREF"></a>

**`SESSIONS_HREF`** · `src/frontend/features/mobile/routes.ts:8` · constant · ×7 files · ×9 uses

```ts
export const SESSIONS_HREF
```

<a id="interface-FACTORY_HREF"></a>

**`FACTORY_HREF`** · `src/frontend/features/mobile/routes.ts:12` · constant · ×6 files · ×6 uses

```ts
export const FACTORY_HREF
```

<a id="interface-CANVASES_HREF"></a>

**`CANVASES_HREF`** · `src/frontend/features/mobile/routes.ts:9` · constant · ×5 files · ×6 uses

```ts
export const CANVASES_HREF
```

<a id="interface-WORKBENCH_HREF"></a>

**`WORKBENCH_HREF`** · `src/frontend/features/mobile/routes.ts:10` · constant · ×5 files · ×5 uses

```ts
export const WORKBENCH_HREF
```

<a id="interface-newSessionHref"></a>

**`newSessionHref`** · `src/frontend/features/mobile/routes.ts:68-70` · function · ×5 files · ×6 uses

```ts
export function newSessionHref(setup: { kind?: NewSessionKind; repo?: string; text?: string }): string
```

The new-session screen, set up for a kind, a folder and a first text; the page reads `kind`, `repo` and `text`.

<a id="interface-threadHref"></a>

**`threadHref`** · `src/frontend/features/mobile/routes.ts:23-25` · function · ×5 files · ×5 uses

```ts
export function threadHref(threadId: string): string
```

One thread's session; the page reads `id`.

<a id="interface-FILES_HREF"></a>

**`FILES_HREF`** · `src/frontend/features/mobile/routes.ts:11` · constant · ×3 files · ×4 uses

```ts
export const FILES_HREF
```

<a id="interface-canvasHref"></a>

**`canvasHref`** · `src/frontend/features/mobile/routes.ts:33-35` · function · ×3 files · ×3 uses

```ts
export function canvasHref(key: string): string
```

One canvas by its stored key or a disk path starting with `/`; the page reads `key`.

<a id="interface-folderHref"></a>

**`folderHref`** · `src/frontend/features/mobile/routes.ts:48-50` · function · ×3 files · ×8 uses

```ts
export function folderHref(path: string): string
```

One folder of a file root; the page reads `path`.

<a id="interface-MobileFileKind"></a>

**`MobileFileKind`** · `src/frontend/features/mobile/routes.ts:6` · type · ×2 files · ×4 uses

```ts
export type MobileFileKind
```

<a id="interface-NewSessionKind"></a>

**`NewSessionKind`** · `src/frontend/features/mobile/routes.ts:16` · type · ×2 files · ×6 uses

```ts
export type NewSessionKind
```

What the new-session screen starts.

<a id="interface-chatHref"></a>

**`chatHref`** · `src/frontend/features/mobile/routes.ts:28-30` · function · ×2 files · ×2 uses

```ts
export function chatHref(historyFile: string): string
```

One chat session by its history file; the page reads `file`.

<a id="interface-documentHref"></a>

**`documentHref`** · `src/frontend/features/mobile/routes.ts:73-75` · function · ×2 files · ×2 uses

```ts
export function documentHref(path: string): string
```

One workbench document by its listed path; the page reads `path`.

<a id="interface-fileHref"></a>

**`fileHref`** · `src/frontend/features/mobile/routes.ts:38-40` · function · ×2 files · ×2 uses

```ts
export function fileHref(kind: MobileFileKind, path: string): string
```

One attachment's file view; the page reads `kind` and `path`.

<a id="interface-taskHref"></a>

**`taskHref`** · `src/frontend/features/mobile/routes.ts:58-60` · function · ×2 files · ×2 uses

```ts
export function taskHref(repo: string, id: string): string
```

One factory task; the page reads `repo` and `id`.

<a id="interface-NEW_HREF"></a>

**`NEW_HREF`** · `src/frontend/features/mobile/routes.ts:13` · constant · ×1 files · ×1 uses

```ts
export const NEW_HREF
```

<a id="interface-diskFileHref"></a>

**`diskFileHref`** · `src/frontend/features/mobile/routes.ts:43-45` · function · ×1 files · ×1 uses

```ts
export function diskFileHref(path: string): string
```

One file of a file root by its disk path, shown by its type; the page reads `path`.

<a id="interface-projectHref"></a>

**`projectHref`** · `src/frontend/features/mobile/routes.ts:53-55` · function · ×1 files · ×1 uses

```ts
export function projectHref(slug: string): string
```

One project's documents; the page reads `project`.

<a id="interface-waveHref"></a>

**`waveHref`** · `src/frontend/features/mobile/routes.ts:63-65` · function · ×1 files · ×1 uses

```ts
export function waveHref(repo: string, id: string): string
```

One factory wave; the page reads `repo` and `id`.
