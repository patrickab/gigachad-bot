# `src/frontend/features/conversation/tools/HtmlFrame.tsx`

Shows an untrusted HTML document from an agent's tool inline in a tool row.

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imported by

- [`src/frontend/features/conversation/tools/htmlOutput.tsx`](htmlOutput.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HtmlFrame`](#interface-HtmlFrame) | function | ×1 | ×2 |  | `src/frontend/features/conversation/tools/HtmlFrame.tsx:70-102` |
| [`HTML_FRAME_HEIGHT_MESSAGE`](#interface-HTML_FRAME_HEIGHT_MESSAGE) | constant | ×0 | ×0 |  | `src/frontend/features/conversation/tools/HtmlFrame.tsx:15` |
| [`withFramePreamble`](#interface-withFramePreamble) | function | ×0 | ×0 | Put the CSP and the height reporter ahead of the document's own markup, after its doctype (keeps standards mode). | `src/frontend/features/conversation/tools/HtmlFrame.tsx:57-60` |

<a id="interface-HtmlFrame"></a>

**`HtmlFrame`** · `src/frontend/features/conversation/tools/HtmlFrame.tsx:70-102` · function · ×1 files · ×2 uses

```tsx
export function HtmlFrame({ html, title, maxHeightPx = DEFAULT_MAX_HEIGHT_PX }: HtmlFrameProps)
```

<a id="interface-HTML_FRAME_HEIGHT_MESSAGE"></a>

**`HTML_FRAME_HEIGHT_MESSAGE`** · `src/frontend/features/conversation/tools/HtmlFrame.tsx:15` · constant · ×0 files · ×0 uses

```tsx
export const HTML_FRAME_HEIGHT_MESSAGE
```

<a id="interface-withFramePreamble"></a>

**`withFramePreamble`** · `src/frontend/features/conversation/tools/HtmlFrame.tsx:57-60` · function · ×0 files · ×0 uses

```tsx
export function withFramePreamble(html: string): string
```

Put the CSP and the height reporter ahead of the document's own markup, after its doctype (keeps standards mode).
