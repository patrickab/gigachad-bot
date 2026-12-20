# `src/frontend/features/factory/PreviewPane.tsx`

A factory task's preview: started on demand, polled until ready and shown in a frame.

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/features/factory/styles.ts`](styles.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskView.tsx`](TaskView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewPane`](#interface-PreviewPane) | function | ×1 | ×1 | A task's preview, started on demand: the task's checkout served by the backend, shown in a frame. | `src/frontend/features/factory/PreviewPane.tsx:26-106` |
| [`PREVIEW_POLL_MS`](#interface-PREVIEW_POLL_MS) | constant | ×0 | ×0 |  | `src/frontend/features/factory/PreviewPane.tsx:13` |

<a id="interface-PreviewPane"></a>

**`PreviewPane`** · `src/frontend/features/factory/PreviewPane.tsx:26-106` · function · ×1 files · ×1 uses

```tsx
export function PreviewPane({ taskId }: { taskId: string })
```

A task's preview, started on demand: the task's checkout served by the backend, shown in a frame.

- Reads the preview once (`undefined` until then, `null` when none was started)
- None or `stopped`: a start control. `starting`: read again every `PREVIEW_POLL_MS` until it is ready or failed.
  `ready`: the frame at `url`, stop and open-in-new-tab. `failed`: the error tail and the start control

<a id="interface-PREVIEW_POLL_MS"></a>

**`PREVIEW_POLL_MS`** · `src/frontend/features/factory/PreviewPane.tsx:13` · constant · ×0 files · ×0 uses

```tsx
export const PREVIEW_POLL_MS
```
