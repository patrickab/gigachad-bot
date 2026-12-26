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
| [`usePreviewControl`](#interface-usePreviewControl) | function | ×2 | ×2 | Starting and stopping the thread's preview for the user. | `src/frontend/features/pi/useWorkspacePreview.ts:51-71` |
| [`useWorkspacePreview`](#interface-useWorkspacePreview) | function | ×2 | ×4 | The thread's preview, kept running while `isInView`; undefined until the workspace is read (`readError` says why that… | `src/frontend/features/pi/useWorkspacePreview.ts:74-83` |
| [`PreviewControl`](#interface-PreviewControl) | interface | ×1 | ×4 |  | `src/frontend/features/pi/useWorkspacePreview.ts:44-48` |
| [`PreviewStart`](#interface-PreviewStart) | interface | ×1 | ×3 |  | `src/frontend/features/pi/useWorkspacePreview.ts:18-24` |
| [`KEEP_ALIVE_MS`](#interface-KEEP_ALIVE_MS) | constant | ×0 | ×0 | Well below the backend's `IDLE_SECONDS`, so a preview in view never counts as idle. | `src/frontend/features/pi/useWorkspacePreview.ts:16` |

<a id="interface-usePreviewControl"></a>

**`usePreviewControl`** · `src/frontend/features/pi/useWorkspacePreview.ts:51-71` · function · ×2 files · ×2 uses

```ts
export function usePreviewControl(threadId: string): PreviewControl
```

Starting and stopping the thread's preview for the user.

<a id="interface-useWorkspacePreview"></a>

**`useWorkspacePreview`** · `src/frontend/features/pi/useWorkspacePreview.ts:74-83` · function · ×2 files · ×4 uses

```ts
export function useWorkspacePreview(threadId: string, isInView: boolean): { preview: WorkspacePreview | null | undefined; readError: string | null }
```

The thread's preview, kept running while `isInView`; undefined until the workspace is read (`readError` says why that failed), null when there is none.

<a id="interface-PreviewControl"></a>

**`PreviewControl`** · `src/frontend/features/pi/useWorkspacePreview.ts:44-48` · interface · ×1 files · ×4 uses

```ts
export interface PreviewControl extends PreviewStart
```

<a id="interface-PreviewStart"></a>

**`PreviewStart`** · `src/frontend/features/pi/useWorkspacePreview.ts:18-24` · interface · ×1 files · ×3 uses

```ts
export interface PreviewStart
```

<a id="interface-KEEP_ALIVE_MS"></a>

**`KEEP_ALIVE_MS`** · `src/frontend/features/pi/useWorkspacePreview.ts:16` · constant · ×0 files · ×0 uses

```ts
export const KEEP_ALIVE_MS
```

Well below the backend's `IDLE_SECONDS`, so a preview in view never counts as idle.
