# `src/frontend/components/content/AppPreviewFrame.tsx`

Sandboxed frame that shows a running preview of an app inside a column.

Consumes:
- The preview's address

Provides:
- An iframe that may run scripts, submit forms, download, go fullscreen and open popups

Facts:
- Popups leave the sandbox because sign-in pages with a Cross-Origin-Opener-Policy are blocked in it

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imported by

- [`src/frontend/features/factory/PreviewPane.tsx`](../../features/factory/PreviewPane.tsx.md)
- [`src/frontend/features/threads/PreviewBody.tsx`](../../features/threads/PreviewBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppPreviewFrame`](#interface-AppPreviewFrame) | function | ×2 | ×2 |  | `src/frontend/components/content/AppPreviewFrame.tsx:6-18` |

<a id="interface-AppPreviewFrame"></a>

**`AppPreviewFrame`** · `src/frontend/components/content/AppPreviewFrame.tsx:6-18` · function · ×2 files · ×2 uses

```tsx
export function AppPreviewFrame({ title, src, ref }: { title: string; src: string; ref?: Ref<HTMLIFrameElement> })
```
