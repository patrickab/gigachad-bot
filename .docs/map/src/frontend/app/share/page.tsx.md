# `src/frontend/app/share/page.tsx`

The page behind a share link: shows the one canvas or file the link grants, full screen.
Entry: Share link page `/share#<secret>`

Whoever holds a link sees only that resource and nothing of the app around it.

Consumes:
- The secret in the address fragment (`/share#<secret>`)
- The shared resource's name, view and content from the backend

Provides:
- The canvas editor for a canvas, and the browser's own rendering in a frame for any other file
- A notice when the link is invalid or was revoked, and a load error with Retry for any other failure
- The undoable deletions the canvas editor requires around it, with their Undo notice

Invariants:
- The secret stands in the fragment, so loading the page does not send it; the page then sends it to the backend in the path of its requests
- The data layer is configured at module load, before any request: this page does not pass through the main page's setup
- A context the canvas editor requires must be provided here too: the main app's providers do not wrap this page, and without the undoable deletions the editor throws

Facts:
- The frame around a shared file sets no sandbox attribute: the sandboxing comes from the backend response's own headers, which leave a PDF unsandboxed

## Directory

- [`src/frontend/app/share/`](../share.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](../../features/editor/canvas/LazyCanvas.ts.md)
- [`src/frontend/features/sharing/useSharedResource.ts`](../../features/sharing/useSharedResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/clientSetup.ts`](../../lib/clientSetup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | function | ×0 | ×0 | A share link, `/share#&lt;secret>`: the one resource it grants, full page. | `src/frontend/app/share/page.tsx:24-35` |

<a id="interface-default"></a>

**`default`** · `src/frontend/app/share/page.tsx:24-35` · function · ×0 files · ×0 uses

```tsx
export default function SharePage()
```

A share link, `/share#<secret>`: the one resource it grants, full page.
