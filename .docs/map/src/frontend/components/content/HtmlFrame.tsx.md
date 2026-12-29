# `src/frontend/components/content/HtmlFrame.tsx`

Shows an untrusted HTML document in an isolated frame that cannot reach the app or the network APIs.

HTML written by agents or plugins has to be displayed without giving it the user's session. Thread widgets (on desktop and phone), the file preview and plugins' HTML pages show such documents through this one sandbox. A small script injected ahead of the document reports its script errors back to the app.

Consumes:
- Untrusted HTML text, plus an optional app-written bridge script that runs before the page's own scripts
- Messages posted by the frame, all of whose content is untrusted

Provides:
- Isolation: scripts run in an opaque origin without access to the app's cookies, storage or DOM, and without popups, top navigation or form posts
- A frame that takes the height of the flex column it sits in; it does not grow with the document
- A message bridge that lets a plugin page call the app and receive replies
- A report of each uncaught script error and unhandled rejection to the caller

Invariants:
- The sandbox must stay `allow-scripts` only: adding same-origin would hand the document the app's session
- The content security policy must block connections and form posts, because requests from the frame are still same-site and would carry the app's cookies
- Only messages whose source is this frame's window are handled
- The injected preamble goes after the doctype, or the document falls out of standards mode

Facts:
- The parent must be a flex column with a height, since the frame has none of its own
- The message listener is attached in a layout effect: a passive effect can come after the frame's first message, which would be lost
- The bridge handler receives every message of the frame, error reports included, so it must ignore what it does not know
- Replies are posted with target `*` because an opaque origin has no name to address
- Scripts, styles and images may still load from any https address
- The frame is painted white, otherwise default black text would be unreadable on the dark app

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imported by

- [`src/frontend/features/editor/RootFileView.tsx`](../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](../../features/mobile/thread/ShownView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/plugins/HtmlPage.tsx`](../../features/plugins/HtmlPage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HtmlFrame`](#interface-HtmlFrame) | function | ×4 | ×4 |  | `src/frontend/components/content/HtmlFrame.tsx:53-87` |
| [`HTML_FRAME_ERROR_MESSAGE`](#interface-HTML_FRAME_ERROR_MESSAGE) | constant | ×0 | ×0 |  | `src/frontend/components/content/HtmlFrame.tsx:7` |
| [`withFramePreamble`](#interface-withFramePreamble) | function | ×0 | ×0 | The document with the content policy, the error reporter and `script` ahead of its own markup. | `src/frontend/components/content/HtmlFrame.tsx:41-45` |

<a id="interface-HtmlFrame"></a>

**`HtmlFrame`** · `src/frontend/components/content/HtmlFrame.tsx:53-87` · function · ×4 files · ×4 uses

```tsx
export function HtmlFrame({ html, title, bridge, onScriptError }: HtmlFrameProps)
```

<a id="interface-HTML_FRAME_ERROR_MESSAGE"></a>

**`HTML_FRAME_ERROR_MESSAGE`** · `src/frontend/components/content/HtmlFrame.tsx:7` · constant · ×0 files · ×0 uses

```tsx
export const HTML_FRAME_ERROR_MESSAGE
```

<a id="interface-withFramePreamble"></a>

**`withFramePreamble`** · `src/frontend/components/content/HtmlFrame.tsx:41-45` · function · ×0 files · ×0 uses

```tsx
export function withFramePreamble(html: string, script?: string): string
```

The document with the content policy, the error reporter and `script` ahead of its own markup.
