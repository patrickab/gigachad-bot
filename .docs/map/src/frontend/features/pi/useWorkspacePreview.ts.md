# `src/frontend/features/pi/useWorkspacePreview.ts`

Starts, stops and keeps alive the preview of a thread's workspace, for the desktop's agent tab and the phone.

Consumes:
- The thread's shared workspace state; it adds no poll of its own
- The preview select, stop and keep routes

Provides:
- The thread's preview: undefined until the workspace is read, null without an open workspace
- Start and stop actions whose answers are written into the shared workspace state

Invariants:
- Viewing never starts a preview
- The keep-alive interval (5 minutes) stays well below the backend's idle limit

Facts:
- A running or starting preview in view is kept every 5 minutes and when the page becomes visible again; a hidden page skips it

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ShownView.tsx`](../mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/pi/PreviewBody.tsx`](PreviewBody.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](useThreadPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePreviewControl`](#interface-usePreviewControl) | function | ×2 | ×2 | Starting and stopping the thread's preview for the user. | `src/frontend/features/pi/useWorkspacePreview.ts:88-145` |
| [`useWorkspacePreview`](#interface-useWorkspacePreview) | function | ×2 | ×5 | The thread's preview, kept running while `isInView`; undefined until the workspace is read (`readError` says why that… | `src/frontend/features/pi/useWorkspacePreview.ts:148-157` |
| [`PageCopy`](#interface-PageCopy) | interface | ×1 | ×1 | The agent page's `sessionStorage`, which the preview's frame takes over once; every later load keeps what the user did… | `src/frontend/features/pi/useWorkspacePreview.ts:19-22` |
| [`PreviewControl`](#interface-PreviewControl) | interface | ×1 | ×5 |  | `src/frontend/features/pi/useWorkspacePreview.ts:72-85` |
| [`PreviewStart`](#interface-PreviewStart) | interface | ×1 | ×3 |  | `src/frontend/features/pi/useWorkspacePreview.ts:24-32` |
| [`previewPageUrl`](#interface-previewPageUrl) | function | ×1 | ×2 | The address of the preview's page the agent has open at `agentPage`, for the user's browser; null for a page of another… | `src/frontend/features/pi/useWorkspacePreview.ts:60-70` |
| [`KEEP_ALIVE_MS`](#interface-KEEP_ALIVE_MS) | constant | ×0 | ×0 | Well below the backend's `IDLE_SECONDS`, so a preview in view never counts as idle. | `src/frontend/features/pi/useWorkspacePreview.ts:16` |

<a id="interface-usePreviewControl"></a>

**`usePreviewControl`** · `src/frontend/features/pi/useWorkspacePreview.ts:88-145` · function · ×2 files · ×2 uses

```ts
export function usePreviewControl(threadId: string): PreviewControl
```

Starting and stopping the thread's preview for the user.

<a id="interface-useWorkspacePreview"></a>

**`useWorkspacePreview`** · `src/frontend/features/pi/useWorkspacePreview.ts:148-157` · function · ×2 files · ×5 uses

```ts
export function useWorkspacePreview(threadId: string, isInView: boolean): { preview: WorkspacePreview | null | undefined; readError: string | null }
```

The thread's preview, kept running while `isInView`; undefined until the workspace is read (`readError` says why that failed), null when there is none.

<a id="interface-PageCopy"></a>

**`PageCopy`** · `src/frontend/features/pi/useWorkspacePreview.ts:19-22` · interface · ×1 files · ×1 uses

```ts
export interface PageCopy
```

The agent page's `sessionStorage`, which the preview's frame takes over once; every later load keeps what the user did since.

<a id="interface-PreviewControl"></a>

**`PreviewControl`** · `src/frontend/features/pi/useWorkspacePreview.ts:72-85` · interface · ×1 files · ×5 uses

```ts
export interface PreviewControl extends PreviewStart
```

<a id="interface-PreviewStart"></a>

**`PreviewStart`** · `src/frontend/features/pi/useWorkspacePreview.ts:24-32` · interface · ×1 files · ×3 uses

```ts
export interface PreviewStart
```

<a id="interface-previewPageUrl"></a>

**`previewPageUrl`** · `src/frontend/features/pi/useWorkspacePreview.ts:60-70` · function · ×1 files · ×2 uses

```ts
export function previewPageUrl(preview: WorkspacePreview, agentPage: string): string | null
```

The address of the preview's page the agent has open at `agentPage`, for the user's browser; null for a page of another site.

<a id="interface-KEEP_ALIVE_MS"></a>

**`KEEP_ALIVE_MS`** · `src/frontend/features/pi/useWorkspacePreview.ts:16` · constant · ×0 files · ×0 uses

```ts
export const KEEP_ALIVE_MS
```

Well below the backend's `IDLE_SECONDS`, so a preview in view never counts as idle.
