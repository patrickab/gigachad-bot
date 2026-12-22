# `src/frontend/packages/chat-ui/src`

?

## Parent

- [`src/frontend/packages/chat-ui/`](../chat-ui.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`fonts/`](src/fonts.md)                                  | ? |
| [`grammars/`](src/grammars.md)                            | ? |
| [`CodeBlock.tsx`](src/CodeBlock.tsx.md)                   | ? |
| [`MarkdownRenderer.tsx`](src/MarkdownRenderer.tsx.md)     | Markdown renderer of chat, Pi and factory surfaces: Streamdown with KaTeX math, host code renderers, copy-as-markdown. |
| [`MarkmapDiagram.tsx`](src/MarkmapDiagram.tsx.md)         | ? |
| [`MermaidDiagram.tsx`](src/MermaidDiagram.tsx.md)         | ? |
| [`Turn.tsx`](src/Turn.tsx.md)                             | ? |
| [`code.css`](src/code.css.md)                             | Fenced code and diagrams of @gigachad/chat-ui (`CodeBlock`, `MermaidDiagram`, `MarkmapDiagram`), the only copy: the… |
| [`components.tsx`](src/components.tsx.md)                 | ? |
| [`diagramPalette.ts`](src/diagramPalette.ts.md)           | Mirrors the role colors in palette.css (sRGB of the oklch palette). Hardcoded because mermaid can't parse oklch() and… |
| [`fonts.css`](src/fonts.css.md)                           | gigachad-bot's UI typeface for hosts that do not load it themselves, `@gigachad/chat-ui/fonts.css`: the LearnHarness… |
| [`hints.css`](src/hints.css.md)                           | Click hint labels (`hints.ts`). Reads the host's role tokens (--surface-elevated, --ink, --ink-faint, --divider,… |
| [`hints.ts`](src/hints.ts.md)                             | Keyboard click hints, like Vimium's `f`: label every visible clickable, typing a label activates it. |
| [`index.ts`](src/index.ts.md)                             | ? |
| [`learn-protocol.ts`](src/learn-protocol.ts.md)           | postMessage protocol between gigachad-bot's shell (parent window) and LearnHarness's overlay (`learnharness-overlay/`)… |
| [`literalTags.ts`](src/literalTags.ts.md)                 | Raw HTML tags the markdown renderer shows as text: tags its sanitizer would drop, and allowed tags left unpaired. |
| [`markdown.css`](src/markdown.css.md)                     | Prose presentation of @gigachad/chat-ui, the only copy: the shell imports this file from source, the LearnHarness… |
| [`math.ts`](src/math.ts.md)                               | Pandoc-style dollar math for the markdown renderer: which `$` open math, `\( \)` delimiters, math inside raw HTML. |
| [`modules.d.ts`](src/modules.d.ts.md)                     | ? |
| [`palette.css`](src/palette.css.md)                       | gigachad-bot's role colors per mode, the one place their values live. |
| [`previewHead.ts`](src/previewHead.ts.md)                 | ? |
| [`scheme.css`](src/scheme.css.md)                         | Fallback copy of the oh-lucy-evening scheme (Neovim/Pi), for installs without ~/.os. Edited by hand, no generator. With… |
| [`selectionToMarkdown.ts`](src/selectionToMarkdown.ts.md) | ? |
| [`shikiBundle.ts`](src/shikiBundle.ts.md)                 | Shiki with every grammar and theme the code blocks use: one chunk `syntaxHighlighting` loads on the first highlight,… |
| [`syntaxHighlighting.ts`](src/syntaxHighlighting.ts.md)   | ? |
| [`turn.css`](src/turn.css.md)                             | Q&A turn cards (`Turn.tsx`), the one definition gigachad-bot's chat renders. |
| [`useCopyFeedback.ts`](src/useCopyFeedback.ts.md)         | ? |
| [`useHighlightedHtml.ts`](src/useHighlightedHtml.ts.md)   | ? |

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/features/chat/`](../../features/chat.md)
- [`src/frontend/features/chat/preview/`](../../features/chat/preview.md)
- [`src/frontend/features/conversation/`](../../features/conversation.md)
- [`src/frontend/features/conversation/tools/`](../../features/conversation/tools.md)
- [`src/frontend/features/editor/`](../../features/editor.md)
- [`src/frontend/features/learn/`](../../features/learn.md)
- [`src/frontend/features/pi/`](../../features/pi.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnFrameMessageOf`](src/learn-protocol.ts.md#interface-LearnFrameMessageOf) | type | ×4 | ×9 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:120` |
| [`CodeBlock`](src/CodeBlock.tsx.md#interface-CodeBlock) | function | ×3 | ×3 | Syntax-highlighted code under a header with its language and a copy button, lines numbered. Shared by markdown-rendered… | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:20-54` |
| [`CodeBlock`](src/CodeBlock.tsx.md#interface-CodeBlock) | re-export | ×3 | ×3 | from src/frontend/packages/chat-ui/src/CodeBlock.tsx | `src/frontend/packages/chat-ui/src/index.ts:1` |
| [`fenceCode`](src/selectionToMarkdown.ts.md#interface-fenceCode) | re-export | ×3 | ×3 | from src/frontend/packages/chat-ui/src/selectionToMarkdown.ts | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`fenceCode`](src/selectionToMarkdown.ts.md#interface-fenceCode) | function | ×3 | ×3 | Fence `code` with a backtick run longer than any run inside it. | `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:8-12` |
| [`LearnEventType`](src/learn-protocol.ts.md#interface-LearnEventType) | type | ×2 | ×4 | Frame messages delivered as events (everything but state and the `ready` handshake). | `src/frontend/packages/chat-ui/src/learn-protocol.ts:145` |
| [`LearnModelRef`](src/learn-protocol.ts.md#interface-LearnModelRef) | type | ×2 | ×4 | A model as LearnHarness stores it (`ChatSettings.model` is `{provider, id}`). Gigachad's selector string is `modelId`,… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:24` |
| [`LearnPanel`](src/learn-protocol.ts.md#interface-LearnPanel) | type | ×2 | ×2 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:56` |
| [`LearnStateType`](src/learn-protocol.ts.md#interface-LearnStateType) | type | ×2 | ×8 | Frame messages replayed as state. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:143` |
| [`TurnPreview`](src/Turn.tsx.md#interface-TurnPreview) | function | ×2 | ×4 | Collapsed answer: one row per tool, then the answer in a scrollable surface that never toggles the card. | `src/frontend/packages/chat-ui/src/Turn.tsx:45-66` |
| [`TurnPreview`](src/Turn.tsx.md#interface-TurnPreview) | re-export | ×2 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`TurnSurface`](src/Turn.tsx.md#interface-TurnSurface) | function | ×2 | ×6 | Inset surface inside an expanded card: the answer, or a tool call. | `src/frontend/packages/chat-ui/src/Turn.tsx:69-71` |
| [`TurnSurface`](src/Turn.tsx.md#interface-TurnSurface) | re-export | ×2 | ×6 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`previewHead`](src/previewHead.ts.md#interface-previewHead) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:6` |
| [`previewHead`](src/previewHead.ts.md#interface-previewHead) | function | ×2 | ×2 | The head of `markdown` for a collapsed turn's preview: cut at the first blank line past `limit` characters that is… | `src/frontend/packages/chat-ui/src/previewHead.ts:14-27` |
| [`ANY_VERSION_SHELL_MESSAGE`](src/learn-protocol.ts.md#interface-ANY_VERSION_SHELL_MESSAGE) | constant | ×1 | ×1 | Shell messages each side sends and honours whatever the other side's version, exhaustive like `IS_STATE`: the… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:151-162` |
| [`CodeBlockProps`](src/components.tsx.md#interface-CodeBlockProps) | interface | ×1 | ×1 | Props of the host's fenced-code component. `plain` skips highlighting, for diagrams drawn with text characters. | `src/frontend/packages/chat-ui/src/components.tsx:5-9` |
| [`CodeBlockProps`](src/components.tsx.md#interface-CodeBlockProps) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/components.tsx | `src/frontend/packages/chat-ui/src/index.ts:5` |
| [`CodeRenderers`](src/components.tsx.md#interface-CodeRenderers) | interface | ×1 | ×1 | Host-supplied renderers for fenced code. A host without a diagram renderer shows those fences as code. | `src/frontend/packages/chat-ui/src/components.tsx:12-16` |
| [`CodeRenderers`](src/components.tsx.md#interface-CodeRenderers) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/components.tsx | `src/frontend/packages/chat-ui/src/index.ts:5` |
| [`CopyAction`](src/Turn.tsx.md#interface-CopyAction) | function | ×1 | ×2 | Copy `text` as markdown, confirmed by a check mark. | `src/frontend/packages/chat-ui/src/Turn.tsx:135-138` |
| [`CopyAction`](src/Turn.tsx.md#interface-CopyAction) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`ForkAction`](src/Turn.tsx.md#interface-ForkAction) | function | ×1 | ×1 | Start a new session or branch from this point. | `src/frontend/packages/chat-ui/src/Turn.tsx:141-143` |
| [`ForkAction`](src/Turn.tsx.md#interface-ForkAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`IS_STATE`](src/learn-protocol.ts.md#interface-IS_STATE) | constant | ×1 | ×4 | How each frame message is kept, exhaustive: a new frame message fails `tsc` until it is classified here. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:129-140` |
| [`LEARN_EMBED_CHANNEL`](src/learn-protocol.ts.md#interface-LEARN_EMBED_CHANNEL) | constant | ×1 | ×2 | postMessage protocol between gigachad-bot's shell (parent window) and LearnHarness's overlay (`learnharness-overlay/`)… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:12` |
| [`LEARN_PROTOCOL_VERSION`](src/learn-protocol.ts.md#interface-LEARN_PROTOCOL_VERSION) | constant | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:13` |
| [`LearnActivityItem`](src/learn-protocol.ts.md#interface-LearnActivityItem) | type | ×1 | ×1 | One entry of LearnHarness's "Background agents" list. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:27` |
| [`LearnChromeKey`](src/learn-protocol.ts.md#interface-LearnChromeKey) | type | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:41` |
| [`LearnEnvelope`](src/learn-protocol.ts.md#interface-LearnEnvelope) | type | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:167` |
| [`LearnFrameMessage`](src/learn-protocol.ts.md#interface-LearnFrameMessage) | type | ×1 | ×5 | Frame → shell. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:88-115` |
| [`LearnFrameMessageType`](src/learn-protocol.ts.md#interface-LearnFrameMessageType) | type | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:118` |
| [`LearnSessionKind`](src/learn-protocol.ts.md#interface-LearnSessionKind) | type | ×1 | ×1 | LearnHarness's two session kinds: a teaching session, or practice (upstream's Practice entry,… | `src/frontend/packages/chat-ui/src/learn-protocol.ts:18` |
| [`LearnSessionStatus`](src/learn-protocol.ts.md#interface-LearnSessionStatus) | type | ×1 | ×3 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:34` |
| [`LearnShellMessage`](src/learn-protocol.ts.md#interface-LearnShellMessage) | type | ×1 | ×4 | Shell → frame. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:67-85` |
| [`LearnShellMessageType`](src/learn-protocol.ts.md#interface-LearnShellMessageType) | type | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:117` |
| [`LearnTheme`](src/learn-protocol.ts.md#interface-LearnTheme) | type | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:15` |
| [`MarkdownComponents`](src/index.ts.md#interface-MarkdownComponents) | re-export | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`MarkdownRenderer`](src/MarkdownRenderer.tsx.md#interface-MarkdownRenderer) | constant | ×1 | ×1 | Markdown with KaTeX math, host-rendered code and diagrams, copy-as-markdown and optional checkbox toggling. The host… | `src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx:161` |
| [`MarkdownRenderer`](src/MarkdownRenderer.tsx.md#interface-MarkdownRenderer) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`MarkmapDiagram`](src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram) | function | ×1 | ×1 | A markmap fence as a pannable, zoomable mind map in the host's color scheme, the source as a code block when it fails.… | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:46-165` |
| [`MarkmapDiagram`](src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`MarkmapViewport`](src/MarkmapDiagram.tsx.md#interface-MarkmapViewport) | interface | ×1 | ×1 | The map's viewport, for a host that moves its camera (e.g. keeps it centered while an embedding canvas zooms). The map… | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:36-43` |
| [`MarkmapViewport`](src/MarkmapDiagram.tsx.md#interface-MarkmapViewport) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`MermaidDiagram`](src/MermaidDiagram.tsx.md#interface-MermaidDiagram) | function | ×1 | ×1 | A mermaid fence rendered to SVG in the host's color scheme, the source as a code block when it fails. Styled by… | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:55-83` |
| [`MermaidDiagram`](src/MermaidDiagram.tsx.md#interface-MermaidDiagram) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MermaidDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:4` |
| [`PREVIEW_HEAD_CHARS`](src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:6` |
| [`PREVIEW_HEAD_CHARS`](src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS) | constant | ×1 | ×1 | Characters of an answer a collapsed turn renders: a few times what its preview shows, so the preview can still scroll. | `src/frontend/packages/chat-ui/src/previewHead.ts:4` |
| [`TurnAction`](src/Turn.tsx.md#interface-TurnAction) | function | ×1 | ×2 | Icon button in a region's action row. | `src/frontend/packages/chat-ui/src/Turn.tsx:112-132` |
| [`TurnAction`](src/Turn.tsx.md#interface-TurnAction) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`TurnCard`](src/Turn.tsx.md#interface-TurnCard) | function | ×1 | ×2 | Card around one question and its answer. Pair with `turn.css`. | `src/frontend/packages/chat-ui/src/Turn.tsx:19-31` |
| [`TurnCard`](src/Turn.tsx.md#interface-TurnCard) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`TurnHeader`](src/Turn.tsx.md#interface-TurnHeader) | function | ×1 | ×1 | Collapsed header: `icon` (a question that is no typed prompt), one-line label and the expand chevron. | `src/frontend/packages/chat-ui/src/Turn.tsx:34-42` |
| [`TurnHeader`](src/Turn.tsx.md#interface-TurnHeader) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`TurnRegion`](src/Turn.tsx.md#interface-TurnRegion) | function | ×1 | ×4 | Content and hover actions for one side of a turn. | `src/frontend/packages/chat-ui/src/Turn.tsx:80-109` |
| [`TurnRegion`](src/Turn.tsx.md#interface-TurnRegion) | re-export | ×1 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`UNVERSIONED_PROTOCOL`](src/learn-protocol.ts.md#interface-UNVERSIONED_PROTOCOL) | constant | ×1 | ×1 | Version a `ready` or `hello` without one speaks: the first protocol carried none. | `src/frontend/packages/chat-ui/src/learn-protocol.ts:165` |
| [`installClickHints`](src/hints.ts.md#interface-installClickHints) | function | ×1 | ×1 | Listen for `f` on this window until the returned cleanup runs. | `src/frontend/packages/chat-ui/src/hints.ts:190-207` |
| [`isLearnChromeKey`](src/learn-protocol.ts.md#interface-isLearnChromeKey) | constant | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:63` |
| [`isLearnSessionStatus`](src/learn-protocol.ts.md#interface-isLearnSessionStatus) | constant | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/learn-protocol.ts:62` |
| [`useHighlightedHtml`](src/useHighlightedHtml.ts.md#interface-useHighlightedHtml) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/useHighlightedHtml.ts | `src/frontend/packages/chat-ui/src/index.ts:9` |
| [`useHighlightedHtml`](src/useHighlightedHtml.ts.md#interface-useHighlightedHtml) | function | ×1 | ×1 | Highlighted HTML of `code`, "" until the async highlight resolves (and while not `enabled`); superseded results are… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:7-22` |
| [`usePreviewInteraction`](src/previewHead.ts.md#interface-usePreviewInteraction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:6` |
| [`usePreviewInteraction`](src/previewHead.ts.md#interface-usePreviewInteraction) | function | ×1 | ×1 | Whether a collapsed turn's preview shows the whole answer: from the reader's first scroll or focus in it on. `attach`… | `src/frontend/packages/chat-ui/src/previewHead.ts:33-47` |

**`LearnFrameMessageOf`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:120` · type · ×4 files · ×9 uses

```ts
export type LearnFrameMessageOf<Type extends LearnFrameMessageType>
```

**`CodeBlock`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:20-54` · function · ×3 files · ×3 uses

```tsx
export function CodeBlock({ codeString, language, plain = false, theme }: ThemedCodeBlockProps)
```

Syntax-highlighted code under a header with its language and a copy button, lines numbered. Shared by
 markdown-rendered fenced code and any other surface that needs to show a script (e.g. a tool call's source).
 `plain` skips highlighting and line numbers, for diagrams drawn with text characters. Styled by `code.css`.

**`CodeBlock`** · `src/frontend/packages/chat-ui/src/index.ts:1` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](src/CodeBlock.tsx.md#interface-CodeBlock)

**`fenceCode`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/packages/chat-ui/src/selectionToMarkdown.ts`](src/selectionToMarkdown.ts.md#interface-fenceCode)

**`fenceCode`** · `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:8-12` · function · ×3 files · ×3 uses

```ts
export function fenceCode(language: string, code: string): string
```

Fence `code` with a backtick run longer than any run inside it.

**`LearnEventType`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:145` · type · ×2 files · ×4 uses

```ts
export type LearnEventType
```

Frame messages delivered as events (everything but state and the `ready` handshake).

**`LearnModelRef`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:24` · type · ×2 files · ×4 uses

```ts
export type LearnModelRef
```

A model as LearnHarness stores it (`ChatSettings.model` is `{provider, id}`).
Gigachad's selector string is `modelId`, `provider` is "custom" for every served model.

**`LearnPanel`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:56` · type · ×2 files · ×2 uses

```ts
export type LearnPanel
```

**`LearnStateType`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:143` · type · ×2 files · ×8 uses

```ts
export type LearnStateType
```

Frame messages replayed as state.

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/Turn.tsx:45-66` · function · ×2 files · ×4 uses

```tsx
export function TurnPreview({ tools, children }: { tools: TurnPreviewTool[]; children?: ReactNode })
```

Collapsed answer: one row per tool, then the answer in a scrollable surface that never toggles the card.

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnPreview)

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/Turn.tsx:69-71` · function · ×2 files · ×6 uses

```tsx
export function TurnSurface({ children }: { children: ReactNode })
```

Inset surface inside an expanded card: the answer, or a tool call.

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnSurface)

**`previewHead`** · `src/frontend/packages/chat-ui/src/index.ts:6` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](src/previewHead.ts.md#interface-previewHead)

**`previewHead`** · `src/frontend/packages/chat-ui/src/previewHead.ts:14-27` · function · ×2 files · ×2 uses

```ts
export function previewHead(markdown: string, limit: number = PREVIEW_HEAD_CHARS): string
```

The head of `markdown` for a collapsed turn's preview: cut at the first blank line past `limit` characters that is
outside code fences and `$$` blocks, so the head parses like the start of the whole. Shorter markdown is returned as is.

A block still open four limits in is cut at a line end.

**`ANY_VERSION_SHELL_MESSAGE`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:151-162` · constant · ×1 files · ×1 uses

```ts
export const ANY_VERSION_SHELL_MESSAGE
```

Shell messages each side sends and honours whatever the other side's version, exhaustive like `IS_STATE`: the
handshake, the theme and navigation (v1's set). Every other shell message needs drive mode and is dropped without it.

**`CodeBlockProps`** · `src/frontend/packages/chat-ui/src/components.tsx:5-9` · interface · ×1 files · ×1 uses

```tsx
export interface CodeBlockProps
```

Props of the host's fenced-code component. `plain` skips highlighting, for diagrams drawn with text characters.

**`CodeBlockProps`** · `src/frontend/packages/chat-ui/src/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/components.tsx`](src/components.tsx.md#interface-CodeBlockProps)

**`CodeRenderers`** · `src/frontend/packages/chat-ui/src/components.tsx:12-16` · interface · ×1 files · ×1 uses

```tsx
export interface CodeRenderers
```

Host-supplied renderers for fenced code. A host without a diagram renderer shows those fences as code.

**`CodeRenderers`** · `src/frontend/packages/chat-ui/src/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/components.tsx`](src/components.tsx.md#interface-CodeRenderers)

**`CopyAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:135-138` · function · ×1 files · ×2 uses

```tsx
export function CopyAction({ text, label }: { text: string; label: string })
```

Copy `text` as markdown, confirmed by a check mark.

**`CopyAction`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-CopyAction)

**`ForkAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:141-143` · function · ×1 files · ×1 uses

```tsx
export function ForkAction({ label, onFork }: { label: string; onFork: () => void })
```

Start a new session or branch from this point.

**`ForkAction`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-ForkAction)

**`IS_STATE`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:129-140` · constant · ×1 files · ×4 uses

```ts
export const IS_STATE
```

How each frame message is kept, exhaustive: a new frame message fails `tsc` until it is classified here.

- `"latest"`: state, the frame keeps the latest one and replays it on every `hello`, the shell keeps the latest one
- `"per-session"`: state kept per `sessionId` (the latest for each session), replayed and kept the same way
- `false`: an event (or the `ready` handshake), delivered once and never kept

**`LEARN_EMBED_CHANNEL`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:12` · constant · ×1 files · ×2 uses

```ts
export const LEARN_EMBED_CHANNEL
```

postMessage protocol between gigachad-bot's shell (parent window) and LearnHarness's overlay (`learnharness-overlay/`) in its frame.

- The one definition both sides import: the shell from source (only `features/learn`), the overlay as `@gigachad/chat-ui/learn-protocol`
- Every message carries `channel: LEARN_EMBED_CHANNEL`, the frame accepts messages from `window.parent` only
  (LearnHarness's demo iframes post messages too) and pins the shell origin at `hello`
- Versioned: `ready` and `hello` carry `LEARN_PROTOCOL_VERSION`. Drive mode (the shell's model selector and chrome over
  upstream's hidden ones) runs only when both sides speak the same version. Otherwise the frame keeps upstream's UI
  visible and only the messages of `ANY_VERSION_SHELL_MESSAGE` flow. The frame's bundle changes only when LearnHarness
  restarts, so a mismatch means "LearnHarness needs a restart"

**`LEARN_PROTOCOL_VERSION`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:13` · constant · ×1 files · ×2 uses

```ts
export const LEARN_PROTOCOL_VERSION
```

**`LearnActivityItem`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:27` · type · ×1 files · ×1 uses

```ts
export type LearnActivityItem
```

One entry of LearnHarness's "Background agents" list.

**`LearnChromeKey`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:41` · type · ×1 files · ×1 uses

```ts
export type LearnChromeKey
```

**`LearnEnvelope`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:167` · type · ×1 files · ×1 uses

```ts
export type LearnEnvelope<Message>
```

**`LearnFrameMessage`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:88-115` · type · ×1 files · ×5 uses

```ts
export type LearnFrameMessage
```

Frame → shell.

**`LearnFrameMessageType`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:118` · type · ×1 files · ×2 uses

```ts
export type LearnFrameMessageType
```

**`LearnSessionKind`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:18` · type · ×1 files · ×1 uses

```ts
export type LearnSessionKind
```

LearnHarness's two session kinds: a teaching session, or practice (upstream's Practice entry, `/chat/new?mode=practice`).

**`LearnSessionStatus`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:34` · type · ×1 files · ×3 uses

```ts
export type LearnSessionStatus
```

**`LearnShellMessage`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:67-85` · type · ×1 files · ×4 uses

```ts
export type LearnShellMessage
```

Shell → frame.

**`LearnShellMessageType`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:117` · type · ×1 files · ×2 uses

```ts
export type LearnShellMessageType
```

**`LearnTheme`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:15` · type · ×1 files · ×2 uses

```ts
export type LearnTheme
```

**`MarkdownComponents`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×2 uses

**`MarkdownRenderer`** · `src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx:161` · constant · ×1 files · ×1 uses

```tsx
export const MarkdownRenderer
```

Markdown with KaTeX math, host-rendered code and diagrams, copy-as-markdown and optional checkbox toggling.
The host loads `katex/dist/katex.min.css` and the package's `markdown.css`, a CSS import in the package would break server-side externalization.

**`MarkdownRenderer`** · `src/frontend/packages/chat-ui/src/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MarkdownRenderer.tsx`](src/MarkdownRenderer.tsx.md#interface-MarkdownRenderer)

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:46-165` · function · ×1 files · ×1 uses

```tsx
export function MarkmapDiagram({ code, theme, viewportRef }: { code: string; theme: ColorScheme; viewportRef?: Ref<MarkmapViewport> })
```

A markmap fence as a pannable, zoomable mind map in the host's color scheme, the source as a code block when it fails. Styled by `code.css`.

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram)

**`MarkmapViewport`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:36-43` · interface · ×1 files · ×1 uses

```tsx
export interface MarkmapViewport
```

The map's viewport, for a host that moves its camera (e.g. keeps it centered while an embedding canvas zooms).
The map is a viewport pinned to its top-left corner, like React Flow.

**`MarkmapViewport`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](src/MarkmapDiagram.tsx.md#interface-MarkmapViewport)

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:55-83` · function · ×1 files · ×1 uses

```tsx
export function MermaidDiagram({ code, theme }: { code: string; theme: ColorScheme })
```

A mermaid fence rendered to SVG in the host's color scheme, the source as a code block when it fails. Styled by `code.css`.

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](src/MermaidDiagram.tsx.md#interface-MermaidDiagram)

**`PREVIEW_HEAD_CHARS`** · `src/frontend/packages/chat-ui/src/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS)

**`PREVIEW_HEAD_CHARS`** · `src/frontend/packages/chat-ui/src/previewHead.ts:4` · constant · ×1 files · ×1 uses

```ts
export const PREVIEW_HEAD_CHARS
```

Characters of an answer a collapsed turn renders: a few times what its preview shows, so the preview can still scroll.

**`TurnAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:112-132` · function · ×1 files · ×2 uses

```tsx
export function TurnAction({ label, icon, onClick, tone }: {
  label: string
  icon: ReactNode
  onClick: () => void
  tone?: "danger"
})
```

Icon button in a region's action row.

**`TurnAction`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnAction)

**`TurnCard`** · `src/frontend/packages/chat-ui/src/Turn.tsx:19-31` · function · ×1 files · ×2 uses

```tsx
export function TurnCard({ expanded, focused, ref, children }: {
  expanded: boolean
  /** Keyboard focus is on this turn. */
  focused?: boolean
  ref?: Ref<HTMLDivElement>
  children: ReactNode
})
```

Card around one question and its answer. Pair with `turn.css`.

**`TurnCard`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnCard)

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/Turn.tsx:34-42` · function · ×1 files · ×1 uses

```tsx
export function TurnHeader({ label, icon, onExpand, ref }: { label: string; icon?: ReactNode; onExpand: () => void; ref?: Ref<HTMLButtonElement> })
```

Collapsed header: `icon` (a question that is no typed prompt), one-line label and the expand chevron.

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnHeader)

**`TurnRegion`** · `src/frontend/packages/chat-ui/src/Turn.tsx:80-109` · function · ×1 files · ×4 uses

```tsx
export function TurnRegion({ role, tail = "text", actions, onCollapse, icon, children }: {
  role: TurnRole
  tail?: "text" | "activity"
  actions?: ReactNode
  onCollapse?: () => void
  icon?: ReactNode
  children: ReactNode
})
```

Content and hover actions for one side of a turn.

- `tail="text"`: the content may end in a paragraph, whose last line then also holds the actions
- `onCollapse`: makes the strip above the content and the chevron collapse the turn, the content stays selectable
- `icon` marks a question that is no typed prompt

**`TurnRegion`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnRegion)

**`UNVERSIONED_PROTOCOL`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:165` · constant · ×1 files · ×1 uses

```ts
export const UNVERSIONED_PROTOCOL
```

Version a `ready` or `hello` without one speaks: the first protocol carried none.

**`installClickHints`** · `src/frontend/packages/chat-ui/src/hints.ts:190-207` · function · ×1 files · ×1 uses

```ts
export function installClickHints(): () => void
```

Listen for `f` on this window until the returned cleanup runs.

**`isLearnChromeKey`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:63` · constant · ×1 files · ×1 uses

```ts
export const isLearnChromeKey
```

**`isLearnSessionStatus`** · `src/frontend/packages/chat-ui/src/learn-protocol.ts:62` · constant · ×1 files · ×1 uses

```ts
export const isLearnSessionStatus
```

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/index.ts:9` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](src/useHighlightedHtml.ts.md#interface-useHighlightedHtml)

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:7-22` · function · ×1 files · ×1 uses

```ts
export function useHighlightedHtml(code: string, lang: string, enabled = true): string
```

Highlighted HTML of `code`, "" until the async highlight resolves (and while not `enabled`); superseded results are dropped.

**`usePreviewInteraction`** · `src/frontend/packages/chat-ui/src/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](src/previewHead.ts.md#interface-usePreviewInteraction)

**`usePreviewInteraction`** · `src/frontend/packages/chat-ui/src/previewHead.ts:33-47` · function · ×1 files · ×1 uses

```ts
export function usePreviewInteraction(): { full: boolean; attach: (host: HTMLElement | null) => (() => void) | undefined }
```

Whether a collapsed turn's preview shows the whole answer: from the reader's first scroll or focus in it on.
`attach` is the ref of an element inside `TurnPreview`'s scroll region.
