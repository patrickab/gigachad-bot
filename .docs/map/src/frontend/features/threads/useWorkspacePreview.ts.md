# `src/frontend/features/threads/useWorkspacePreview.ts`

The preview of a thread's workspace: reading it, keeping it running while the user looks at it, starting and stopping…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/thread/ShownView.tsx`](../mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../pi/useThreadPreview.tsx.md)
- [`src/frontend/features/threads/PreviewBody.tsx`](PreviewBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePreviewControl`](#interface-usePreviewControl) | function | ×2 | ×2 |  | `src/frontend/features/threads/useWorkspacePreview.ts:88-160` |
| [`useWorkspacePreview`](#interface-useWorkspacePreview) | function | ×2 | ×5 | The thread's preview, a running one kept while `isInView`; undefined until the workspace is read (`readError` says why… | `src/frontend/features/threads/useWorkspacePreview.ts:163-172` |
| [`PageCopy`](#interface-PageCopy) | interface | ×1 | ×1 | The agent page's `sessionStorage`, which the preview's frame takes over once. | `src/frontend/features/threads/useWorkspacePreview.ts:15-18` |
| [`PreviewControl`](#interface-PreviewControl) | interface | ×1 | ×5 |  | `src/frontend/features/threads/useWorkspacePreview.ts:73-86` |
| [`PreviewStart`](#interface-PreviewStart) | interface | ×1 | ×5 |  | `src/frontend/features/threads/useWorkspacePreview.ts:20-33` |
| [`previewPageUrl`](#interface-previewPageUrl) | function | ×1 | ×2 | The address of the preview's page the agent has open at `agentPage`, for the user's browser; null for a page of another… | `src/frontend/features/threads/useWorkspacePreview.ts:61-71` |
| [`KEEP_ALIVE_MS`](#interface-KEEP_ALIVE_MS) | constant | ×0 | ×0 | Must stay well below the backend's `IDLE_SECONDS`, after which it stops a preview nobody kept. | `src/frontend/features/threads/useWorkspacePreview.ts:12` |

<a id="interface-usePreviewControl"></a>

**`usePreviewControl`** · `src/frontend/features/threads/useWorkspacePreview.ts:88-160` · function · ×2 files · ×2 uses

```ts
export function usePreviewControl(threadId: string): PreviewControl
```

<a id="interface-useWorkspacePreview"></a>

**`useWorkspacePreview`** · `src/frontend/features/threads/useWorkspacePreview.ts:163-172` · function · ×2 files · ×5 uses

```ts
export function useWorkspacePreview(threadId: string, isInView: boolean): { preview: WorkspacePreview | null | undefined; readError: string | null }
```

The thread's preview, a running one kept while `isInView`; undefined until the workspace is read (`readError` says why that failed), null when there is none.

<a id="interface-PageCopy"></a>

**`PageCopy`** · `src/frontend/features/threads/useWorkspacePreview.ts:15-18` · interface · ×1 files · ×1 uses

```ts
export interface PageCopy
```

The agent page's `sessionStorage`, which the preview's frame takes over once.

<a id="interface-PreviewControl"></a>

**`PreviewControl`** · `src/frontend/features/threads/useWorkspacePreview.ts:73-86` · interface · ×1 files · ×5 uses

```ts
export interface PreviewControl extends PreviewStart
```

<a id="interface-PreviewStart"></a>

**`PreviewStart`** · `src/frontend/features/threads/useWorkspacePreview.ts:20-33` · interface · ×1 files · ×5 uses

```ts
export interface PreviewStart
```

<a id="interface-previewPageUrl"></a>

**`previewPageUrl`** · `src/frontend/features/threads/useWorkspacePreview.ts:61-71` · function · ×1 files · ×2 uses

```ts
export function previewPageUrl(preview: WorkspacePreview, agentPage: string): string | null
```

The address of the preview's page the agent has open at `agentPage`, for the user's browser; null for a page of another site.

<a id="interface-KEEP_ALIVE_MS"></a>

**`KEEP_ALIVE_MS`** · `src/frontend/features/threads/useWorkspacePreview.ts:12` · constant · ×0 files · ×0 uses

```ts
export const KEEP_ALIVE_MS
```

Must stay well below the backend's `IDLE_SECONDS`, after which it stops a preview nobody kept.
