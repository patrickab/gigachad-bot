# `src/frontend/features/factory/PreviewPane.tsx`

Pane that starts, stops and shows a running preview of the app as a factory task changed it

Lets the user try a task's result before it is merged. On request the backend serves a copy of the task's code, taken at that start; this pane waits for it and shows it in a frame.

Consumes:
- The backend's preview routes for a task: read, start, stop
- The shared polling hook, which pauses reads while the page is hidden
- The shared app preview frame, which shows the running preview

Provides:
- The preview pane of the task view

Invariants:
- Polling runs only while the preview is unread or starting; a ready preview is not checked again

State:
- The preview's last answer lives in the component; the running preview itself belongs to the backend and outlives the pane

Facts:
- Polling reads at once only while the preview is unread: after a start that answers `starting`, the start's answer is already fresh
- A failed read during starting does not end the polling
- A ready preview without a url is treated as failed

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](../../components/ui/controlClasses.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewPane`](#interface-PreviewPane) | function | ×1 | ×1 | A task's preview, started on demand: the task's checkout served by the backend, shown in a frame. | `src/frontend/features/factory/PreviewPane.tsx:28-98` |
| [`PREVIEW_POLL_MS`](#interface-PREVIEW_POLL_MS) | constant | ×0 | ×0 |  | `src/frontend/features/factory/PreviewPane.tsx:15` |

<a id="interface-PreviewPane"></a>

**`PreviewPane`** · `src/frontend/features/factory/PreviewPane.tsx:28-98` · function · ×1 files · ×1 uses

```tsx
export function PreviewPane({ taskId }: { taskId: string })
```

A task's preview, started on demand: the task's checkout served by the backend, shown in a frame.

- Reads the preview once (`undefined` until then, `null` when none was started)
- None or `stopped`: a start control. `starting`: read again every `PREVIEW_POLL_MS` until it is ready or failed.
  `ready`: the frame at `url`, stop and open-in-new-tab. `failed`: the error tail and the start control

<a id="interface-PREVIEW_POLL_MS"></a>

**`PREVIEW_POLL_MS`** · `src/frontend/features/factory/PreviewPane.tsx:15` · constant · ×0 files · ×0 uses

```tsx
export const PREVIEW_POLL_MS
```
