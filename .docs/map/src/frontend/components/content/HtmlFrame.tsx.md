# `src/frontend/components/content/HtmlFrame.tsx`

Shows an untrusted HTML document in an isolated frame that cannot reach the app or the network APIs.

HTML written by agents or plugins has to be displayed without giving it the user's session. Tool output, widgets in the thread's panel, the file preview and plugins' HTML pages show such documents through this one sandbox; a widget opened as a browser tab of its own gets the same limits from the backend, and a plugin's React page runs in the app itself. Small scripts injected ahead of the document report its height and script errors back to the app.

Consumes:
- Untrusted HTML text, plus an optional app-written bridge script that runs before the page's own scripts
- Messages posted by the frame, all of whose content is untrusted

Provides:
- Isolation: scripts run in an opaque origin without access to the app's cookies, storage or DOM, and without popups, top navigation or form posts
- Inline frames grow to the document's height up to a cap; filling frames take the height of their flex column
- A message bridge that lets a plugin page call the app and receive replies

Invariants:
- The sandbox must stay `allow-scripts` only: adding same-origin would hand the document the app's session
- The content security policy must block connections and form posts, because requests from the frame are still same-site and would carry the app's cookies
- Only messages whose source is this frame's window are handled
- The injected preamble goes after the doctype, or the document falls out of standards mode

Facts:
- The message listener is attached in a layout effect: a passive effect can come after the frame's first message, which would be lost
- The bridge handler receives every message of the frame, the height and error reports included, so it must ignore what it does not know
- Replies are posted with target `*` because an opaque origin has no name to address
- Scripts, styles and images may still load from any https address
- A filling frame is painted white, otherwise default black text would be unreadable on the dark app; an inline frame is transparent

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
