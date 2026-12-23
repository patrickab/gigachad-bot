# `src/frontend/components/content/HtmlFrame.tsx`

Shows an untrusted HTML document from an agent's tool inline in a tool row.

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imported by

- [`src/frontend/features/conversation/tools/htmlOutput.tsx`](../../features/conversation/tools/htmlOutput.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/plugins/HtmlPage.tsx`](../../features/plugins/HtmlPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HtmlFrame`](#interface-HtmlFrame) | function | ×4 | ×5 |  | `src/frontend/components/content/HtmlFrame.tsx:95-136` |
| [`HTML_FRAME_ERROR_MESSAGE`](#interface-HTML_FRAME_ERROR_MESSAGE) | constant | ×0 | ×0 |  | `src/frontend/components/content/HtmlFrame.tsx:20` |
| [`HTML_FRAME_HEIGHT_MESSAGE`](#interface-HTML_FRAME_HEIGHT_MESSAGE) | constant | ×0 | ×0 |  | `src/frontend/components/content/HtmlFrame.tsx:19` |
| [`withFramePreamble`](#interface-withFramePreamble) | function | ×0 | ×0 | Put the CSP, the height reporter and `script` ahead of the document's own markup, after its doctype (keeps standards… | `src/frontend/components/content/HtmlFrame.tsx:76-79` |

<a id="interface-HtmlFrame"></a>

**`HtmlFrame`** · `src/frontend/components/content/HtmlFrame.tsx:95-136` · function · ×4 files · ×5 uses

```tsx
export function HtmlFrame({ html, title, maxHeightPx = DEFAULT_MAX_HEIGHT_PX, isFilling = false, bridge, onScriptError }: HtmlFrameProps)
```

<a id="interface-HTML_FRAME_ERROR_MESSAGE"></a>

**`HTML_FRAME_ERROR_MESSAGE`** · `src/frontend/components/content/HtmlFrame.tsx:20` · constant · ×0 files · ×0 uses

```tsx
export const HTML_FRAME_ERROR_MESSAGE
```

<a id="interface-HTML_FRAME_HEIGHT_MESSAGE"></a>

**`HTML_FRAME_HEIGHT_MESSAGE`** · `src/frontend/components/content/HtmlFrame.tsx:19` · constant · ×0 files · ×0 uses

```tsx
export const HTML_FRAME_HEIGHT_MESSAGE
```

<a id="interface-withFramePreamble"></a>

**`withFramePreamble`** · `src/frontend/components/content/HtmlFrame.tsx:76-79` · function · ×0 files · ×0 uses

```tsx
export function withFramePreamble(html: string, script?: string): string
```

Put the CSP, the height reporter and `script` ahead of the document's own markup, after its doctype (keeps standards mode).
