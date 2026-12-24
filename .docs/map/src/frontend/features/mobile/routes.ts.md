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
- [`src/frontend/app/m/chat/page.tsx`](../../app/m/chat/page.tsx.md)
- [`src/frontend/app/m/document/page.tsx`](../../app/m/document/page.tsx.md)
- [`src/frontend/app/m/file/page.tsx`](../../app/m/file/page.tsx.md)
- [`src/frontend/app/m/page.tsx`](../../app/m/page.tsx.md)
- [`src/frontend/app/m/thread/page.tsx`](../../app/m/thread/page.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](MobileScreen.tsx.md)
- [`src/frontend/features/mobile/PhoneOffer.tsx`](PhoneOffer.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionList.tsx`](sessions/SessionList.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](thread/transcriptParts.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](workbench/WorkbenchList.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SESSIONS_HREF`](#interface-SESSIONS_HREF) | constant | ×5 | ×7 |  | `src/frontend/features/mobile/routes.ts:8` |
| [`CANVASES_HREF`](#interface-CANVASES_HREF) | constant | ×3 | ×4 |  | `src/frontend/features/mobile/routes.ts:9` |
| [`WORKBENCH_HREF`](#interface-WORKBENCH_HREF) | constant | ×3 | ×3 |  | `src/frontend/features/mobile/routes.ts:10` |
| [`MobileFileKind`](#interface-MobileFileKind) | type | ×2 | ×4 |  | `src/frontend/features/mobile/routes.ts:6` |
| [`canvasHref`](#interface-canvasHref) | function | ×2 | ×2 | One canvas by its stored key or a disk path starting with `/`; the page reads `key`. | `src/frontend/features/mobile/routes.ts:27-29` |
| [`threadHref`](#interface-threadHref) | function | ×2 | ×2 | One thread's session; the page reads `id`. | `src/frontend/features/mobile/routes.ts:17-19` |
| [`chatHref`](#interface-chatHref) | function | ×1 | ×1 | One chat session by its history file; the page reads `file`. | `src/frontend/features/mobile/routes.ts:22-24` |
| [`documentHref`](#interface-documentHref) | function | ×1 | ×1 | One workbench document by its listed path; the page reads `path`. | `src/frontend/features/mobile/routes.ts:37-39` |
| [`fileHref`](#interface-fileHref) | function | ×1 | ×1 | One attachment's file view; the page reads `kind` and `path`. | `src/frontend/features/mobile/routes.ts:32-34` |

<a id="interface-SESSIONS_HREF"></a>

**`SESSIONS_HREF`** · `src/frontend/features/mobile/routes.ts:8` · constant · ×5 files · ×7 uses

```ts
export const SESSIONS_HREF
```

<a id="interface-CANVASES_HREF"></a>

**`CANVASES_HREF`** · `src/frontend/features/mobile/routes.ts:9` · constant · ×3 files · ×4 uses

```ts
export const CANVASES_HREF
```

<a id="interface-WORKBENCH_HREF"></a>

**`WORKBENCH_HREF`** · `src/frontend/features/mobile/routes.ts:10` · constant · ×3 files · ×3 uses

```ts
export const WORKBENCH_HREF
```

<a id="interface-MobileFileKind"></a>

**`MobileFileKind`** · `src/frontend/features/mobile/routes.ts:6` · type · ×2 files · ×4 uses

```ts
export type MobileFileKind
```

<a id="interface-canvasHref"></a>

**`canvasHref`** · `src/frontend/features/mobile/routes.ts:27-29` · function · ×2 files · ×2 uses

```ts
export function canvasHref(key: string): string
```

One canvas by its stored key or a disk path starting with `/`; the page reads `key`.

<a id="interface-threadHref"></a>

**`threadHref`** · `src/frontend/features/mobile/routes.ts:17-19` · function · ×2 files · ×2 uses

```ts
export function threadHref(threadId: string): string
```

One thread's session; the page reads `id`.

<a id="interface-chatHref"></a>

**`chatHref`** · `src/frontend/features/mobile/routes.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function chatHref(historyFile: string): string
```

One chat session by its history file; the page reads `file`.

<a id="interface-documentHref"></a>

**`documentHref`** · `src/frontend/features/mobile/routes.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function documentHref(path: string): string
```

One workbench document by its listed path; the page reads `path`.

<a id="interface-fileHref"></a>

**`fileHref`** · `src/frontend/features/mobile/routes.ts:32-34` · function · ×1 files · ×1 uses

```ts
export function fileHref(kind: MobileFileKind, path: string): string
```

One attachment's file view; the page reads `kind` and `path`.
