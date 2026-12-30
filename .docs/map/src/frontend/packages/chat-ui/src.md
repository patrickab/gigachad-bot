# `src/frontend/packages/chat-ui/src`

Shared display library for conversations: code blocks, diagrams, answer cards, colors and markdown list typing.

Chat, agent threads, the editor and the factory views all show model output, and they take the look of its code blocks and diagrams from here so that these are alike in them. It also holds the app's color palette, the keyboard labels that let a user activate visible, enabled controls by typing letters, and the app's one way to copy to the clipboard, which also works over plain http, with the short succeeded or failed state a button shows afterwards.

A host view assembles a card for one question and its answer and keeps the open or closed state itself. Code first shows as plain text, while the syntax highlighter (Shiki) and the rules of the block's language load on first use, and is then replaced with colored lines, except text-drawn diagrams and languages the library has no rules for, which stay uncolored; text still streaming in is colored line by line. Mermaid and markmap fences are drawn as diagrams in the active theme's colors, inside a frame the host supplies for size, pan and zoom, and fall back to a code block when drawing fails; `diagramPrint.ts` draws one again in light colors for paper. Code blocks and diagrams leave their language or source in the page as attributes, from which the app's copy of a selection rebuilds their markdown fences; a mind map that failed to draw is copied as a `markdown` block, not as a markmap one.

## Boundaries

- `index.ts` is the main entry; stylesheets, click hints and some helpers, such as the clipboard copy and the button feedback, are imported by their own path
- `hints.ts` and `hints.css` import nothing, so the pair can be copied into any web app
- `shikiBundle.ts` is only imported dynamically: a static import would pull Shiki into the page bundle
- The package must not import from the app: what both need, such as the clipboard copy, lives here
- Code blocks and diagrams get the dark or light scheme from the host as a prop

## Where to change

- Support another programming language in highlighted code: `src/frontend/packages/chat-ui/src/grammars`, `src/frontend/packages/chat-ui/src/shikiBundle.ts`
- Change the app's colors, in diagrams too: `src/frontend/packages/chat-ui/src/palette.css`
- Change the default colors of code tokens and markdown accents: `src/frontend/packages/chat-ui/src/scheme.css`, `src/frontend/packages/chat-ui/src/schemeTheme.ts`
- Resize or respace the action buttons of a card, whose sizes are stated twice: `src/frontend/packages/chat-ui/src/Turn.tsx`, `src/frontend/packages/chat-ui/src/turn.css`

## Parent

- [`src/frontend/packages/chat-ui/`](../chat-ui.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`grammars/`](src/grammars.md)                          | Syntax-highlighting grammars for code languages that the app's highlighter does not ship itself. |
| [`CodeBlock.tsx`](src/CodeBlock.tsx.md)                 | Shows a block of code with syntax colors, line numbers, its language and a copy button. |
| [`CopyFailedAlert.tsx`](src/CopyFailedAlert.tsx.md)     | A visually hidden alert that tells screen readers a copy failed. |
| [`MarkmapDiagram.tsx`](src/MarkmapDiagram.tsx.md)       | Draws a markmap code fence as a mind map with foldable branches, in a frame that the host supplies. |
| [`MermaidDiagram.tsx`](src/MermaidDiagram.tsx.md)       | Draws a mermaid code fence as a diagram in the app's colors. |
| [`Turn.tsx`](src/Turn.tsx.md)                           | Building blocks of the chat's question-and-answer cards: collapsed preview, expanded view and action buttons. |
| [`code.css`](src/code.css.md)                           | Styles of code blocks, mermaid diagrams and mind maps in chat and documents. |
| [`copyText.ts`](src/copyText.ts.md)                     | Copies text to the clipboard, also on pages served over plain http. |
| [`diagramFrame.ts`](src/diagramFrame.ts.md)             | Defines the contract between a diagram and the frame a host shows it in, which handles size, pan and zoom. |
| [`diagramPrint.ts`](src/diagramPrint.ts.md)             | Draws a Mermaid diagram or mind map as SVG for printing, in light colors on white whatever theme is active. |
| [`fenceCode.ts`](src/fenceCode.ts.md)                   | Wraps code in a markdown code fence that backticks inside the code cannot end early. |
| [`hints.css`](src/hints.css.md)                         | Styles of the letter labels shown on clickable elements for keyboard navigation. |
| [`hints.ts`](src/hints.ts.md)                           | Keyboard navigation like Vimium: pressing `f` labels the visible, enabled clickables, typing a label activates it. |
| [`index.ts`](src/index.ts.md)                           | Public surface of the shared chat rendering library: what the rest of the frontend may import from it. |
| [`listEditing.ts`](src/listEditing.ts.md)               | Makes Enter and Tab continue, nest and end markdown lists while the user types. |
| [`palette.css`](src/palette.css.md)                     | The app's color palette: the values of its role colors, dividers, shadows and overlays for dark and light mode. |
| [`previewHead.ts`](src/previewHead.ts.md)               | Cuts a long answer to its beginning for a collapsed chat card, until the reader scrolls or focuses the preview. |
| [`scheme.css`](src/scheme.css.md)                       | Default syntax and markdown accent colors, used when the machine supplies no color scheme of its own. |
| [`schemeTheme.ts`](src/schemeTheme.ts.md)               | The color theme for highlighted code, matching the user's Neovim colors. |
| [`shikiBundle.ts`](src/shikiBundle.ts.md)               | The syntax highlighter's core and the list of languages it can color, each language loaded only when needed. |
| [`syntaxHighlighting.ts`](src/syntaxHighlighting.ts.md) | Colors source code for display, including code that is still streaming in from a model. |
| [`themeColors.ts`](src/themeColors.ts.md)               | Turns CSS colors, the active theme's among them, into RGB for tools that understand neither `oklch()` nor `var()`. |
| [`turn.css`](src/turn.css.md)                           | Styles of the chat's question-and-answer cards, collapsed and expanded. |
| [`useActionFeedback.ts`](src/useActionFeedback.ts.md)   | Lets a button show for a moment whether its last action, such as a copy, succeeded or failed. |
| [`useHighlightedHtml.ts`](src/useHighlightedHtml.ts.md) | React hooks that give components syntax-highlighted code, for finished text and for text still streaming in. |

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/components/content/`](../../components/content.md)
- [`src/frontend/components/content/markdown/`](../../components/content/markdown.md)
- [`src/frontend/components/content/passages/`](../../components/content/passages.md)
- [`src/frontend/components/diagram/`](../../components/diagram.md)
- [`src/frontend/components/ui/`](../../components/ui.md)
- [`src/frontend/components/ui/composerEditor/`](../../components/ui/composerEditor.md)
- [`src/frontend/features/ambient/`](../../features/ambient.md)
- [`src/frontend/features/chat/`](../../features/chat.md)
- [`src/frontend/features/conversation/`](../../features/conversation.md)
- [`src/frontend/features/conversation/preview/`](../../features/conversation/preview.md)
- [`src/frontend/features/conversation/tools/`](../../features/conversation/tools.md)
- [`src/frontend/features/editor/`](../../features/editor.md)
- [`src/frontend/features/editor/diff/`](../../features/editor/diff.md)
- [`src/frontend/features/factory/`](../../features/factory.md)
- [`src/frontend/features/pi/`](../../features/pi.md)
- [`src/frontend/features/pi/session-page/`](../../features/pi/session-page.md)
- [`src/frontend/features/sharing/`](../../features/sharing.md)
- [`src/frontend/features/sign-in/`](../../features/sign-in.md)
- [`src/frontend/features/store/`](../../features/store.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)
- [`src/frontend/lib/`](../../lib.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`copyText`](src/copyText.ts.md#interface-copyText) | function | ×10 | ×10 | Rejects when the text could not be copied. | `src/frontend/packages/chat-ui/src/copyText.ts:4-12` |
| [`fenceCode`](src/fenceCode.ts.md#interface-fenceCode) | function | ×6 | ×7 |  | `src/frontend/packages/chat-ui/src/fenceCode.ts:3-7` |
| [`fenceCode`](src/fenceCode.ts.md#interface-fenceCode) | re-export | ×6 | ×7 | from src/frontend/packages/chat-ui/src/fenceCode.ts | `src/frontend/packages/chat-ui/src/index.ts:9` |
| [`useActionFeedback`](src/useActionFeedback.ts.md#interface-useActionFeedback) | function | ×5 | ×5 | Runs an action and reports its outcome for a moment once it has settled; a rejection counts as failed. | `src/frontend/packages/chat-ui/src/useActionFeedback.ts:15-28` |
| [`COPY_ICONS`](src/useActionFeedback.ts.md#interface-COPY_ICONS) | constant | ×3 | ×3 |  | `src/frontend/packages/chat-ui/src/useActionFeedback.ts:12` |
| [`CodeBlock`](src/CodeBlock.tsx.md#interface-CodeBlock) | function | ×3 | ×3 | Highlighted code with numbered lines under a header with its language and a copy button. Needs `code.css`. | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:24-56` |
| [`CodeBlock`](src/CodeBlock.tsx.md#interface-CodeBlock) | re-export | ×3 | ×3 | from src/frontend/packages/chat-ui/src/CodeBlock.tsx | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`TurnSurface`](src/Turn.tsx.md#interface-TurnSurface) | function | ×3 | ×8 | Inset surface inside an expanded card: the answer, or a tool call. | `src/frontend/packages/chat-ui/src/Turn.tsx:72-74` |
| [`TurnSurface`](src/Turn.tsx.md#interface-TurnSurface) | re-export | ×3 | ×8 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`handleListKey`](src/listEditing.ts.md#interface-handleListKey) | re-export | ×3 | ×3 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`handleListKey`](src/listEditing.ts.md#interface-handleListKey) | function | ×3 | ×3 | Applies Enter, Tab and Shift+Tab inside a list of a markdown textarea. Answers whether it took the key. | `src/frontend/packages/chat-ui/src/listEditing.ts:109-119` |
| [`CodeBlockProps`](src/CodeBlock.tsx.md#interface-CodeBlockProps) | interface | ×2 | ×2 |  | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:12-17` |
| [`CodeBlockProps`](src/CodeBlock.tsx.md#interface-CodeBlockProps) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/CodeBlock.tsx | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`PREVIEW_HEAD_CHARS`](src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`PREVIEW_HEAD_CHARS`](src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS) | constant | ×2 | ×2 | A few times what the preview shows, so that it can still scroll. | `src/frontend/packages/chat-ui/src/previewHead.ts:5` |
| [`TurnCard`](src/Turn.tsx.md#interface-TurnCard) | function | ×2 | ×4 | Card around one question and its answer. Needs `turn.css`. | `src/frontend/packages/chat-ui/src/Turn.tsx:22-34` |
| [`TurnCard`](src/Turn.tsx.md#interface-TurnCard) | re-export | ×2 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`TurnPreview`](src/Turn.tsx.md#interface-TurnPreview) | function | ×2 | ×4 | Collapsed answer: one row per tool, then the answer in a scrollable surface. A click in it does not expand the card. | `src/frontend/packages/chat-ui/src/Turn.tsx:48-69` |
| [`TurnPreview`](src/Turn.tsx.md#interface-TurnPreview) | re-export | ×2 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`previewHead`](src/previewHead.ts.md#interface-previewHead) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`previewHead`](src/previewHead.ts.md#interface-previewHead) | function | ×2 | ×2 | The start of `markdown`, a little more than `limit` characters: it ends between two blocks, so it parses like the start… | `src/frontend/packages/chat-ui/src/previewHead.ts:13-26` |
| [`toRgba`](src/themeColors.ts.md#interface-toRgba) | function | ×2 | ×2 | `color` resolved to RGBA, null when it is invisible or no canvas can read it. | `src/frontend/packages/chat-ui/src/themeColors.ts:10-19` |
| [`CopyAction`](src/Turn.tsx.md#interface-CopyAction) | function | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:140-150` |
| [`CopyAction`](src/Turn.tsx.md#interface-CopyAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`DiagramFrameProps`](src/diagramFrame.ts.md#interface-DiagramFrameProps) | interface | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/diagramFrame.ts:4-11` |
| [`DiagramFrameProps`](src/diagramFrame.ts.md#interface-DiagramFrameProps) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/diagramFrame.ts | `src/frontend/packages/chat-ui/src/index.ts:4` |
| [`ForkAction`](src/Turn.tsx.md#interface-ForkAction) | function | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:152-154` |
| [`ForkAction`](src/Turn.tsx.md#interface-ForkAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`MarkmapDiagram`](src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram) | function | ×1 | ×1 | A markmap fence as a mind map, its source as a code block when it cannot be drawn. Needs `code.css`. | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:36-83` |
| [`MarkmapDiagram`](src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:6` |
| [`MermaidDiagram`](src/MermaidDiagram.tsx.md#interface-MermaidDiagram) | function | ×1 | ×1 | A mermaid fence as a diagram, its source as a code block while it grows or when it cannot be drawn. Needs `code.css`. | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:90-125` |
| [`MermaidDiagram`](src/MermaidDiagram.tsx.md#interface-MermaidDiagram) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MermaidDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`TextEdit`](src/listEditing.ts.md#interface-TextEdit) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`TextEdit`](src/listEditing.ts.md#interface-TextEdit) | interface | ×1 | ×1 | Replaces `from`-`to` with `insert`, the caret goes to `caret`. | `src/frontend/packages/chat-ui/src/listEditing.ts:8` |
| [`TurnAction`](src/Turn.tsx.md#interface-TurnAction) | function | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:117-138` |
| [`TurnAction`](src/Turn.tsx.md#interface-TurnAction) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`TurnHeader`](src/Turn.tsx.md#interface-TurnHeader) | function | ×1 | ×1 | Header of a collapsed turn, a click expands it. | `src/frontend/packages/chat-ui/src/Turn.tsx:37-45` |
| [`TurnHeader`](src/Turn.tsx.md#interface-TurnHeader) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`TurnRegion`](src/Turn.tsx.md#interface-TurnRegion) | function | ×1 | ×4 | Content and hover actions for one side of a turn. | `src/frontend/packages/chat-ui/src/Turn.tsx:77-115` |
| [`TurnRegion`](src/Turn.tsx.md#interface-TurnRegion) | re-export | ×1 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`drawDiagramForPrint`](src/diagramPrint.ts.md#interface-drawDiagramForPrint) | function | ×1 | ×1 | Draws a whole Markdown fence, a mind map with every branch open. Rejects when it is no diagram or cannot be drawn. | `src/frontend/packages/chat-ui/src/diagramPrint.ts:14-18` |
| [`drawDiagramForPrint`](src/diagramPrint.ts.md#interface-drawDiagramForPrint) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/diagramPrint.ts | `src/frontend/packages/chat-ui/src/index.ts:5` |
| [`installClickHints`](src/hints.ts.md#interface-installClickHints) | function | ×1 | ×1 | Listen for `f` on this window until the returned cleanup runs. | `src/frontend/packages/chat-ui/src/hints.ts:180-197` |
| [`itemEnd`](src/listEditing.ts.md#interface-itemEnd) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`itemEnd`](src/listEditing.ts.md#interface-itemEnd) | function | ×1 | ×1 | The end of the `index`-th list item's first line in `text`, or the end of `text`. | `src/frontend/packages/chat-ui/src/listEditing.ts:21-31` |
| [`listEnter`](src/listEditing.ts.md#interface-listEnter) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`listEnter`](src/listEditing.ts.md#interface-listEnter) | function | ×1 | ×1 | What Enter does with the caret at the end of a list item, null outside of one. | `src/frontend/packages/chat-ui/src/listEditing.ts:64-71` |
| [`listTab`](src/listEditing.ts.md#interface-listTab) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`listTab`](src/listEditing.ts.md#interface-listTab) | function | ×1 | ×2 | What Tab does in a list item, null outside of one. An item that can't move answers an edit without change. | `src/frontend/packages/chat-ui/src/listEditing.ts:74-89` |
| [`useHighlightedHtml`](src/useHighlightedHtml.ts.md#interface-useHighlightedHtml) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/useHighlightedHtml.ts | `src/frontend/packages/chat-ui/src/index.ts:11` |
| [`useHighlightedHtml`](src/useHighlightedHtml.ts.md#interface-useHighlightedHtml) | function | ×1 | ×1 | Highlighted HTML of `code`, "" until the first highlight is ready or when Shiki fails to load. Changed code shows the… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:8-22` |
| [`useHighlightedLines`](src/useHighlightedHtml.ts.md#interface-useHighlightedLines) | function | ×1 | ×1 | Like `useHighlightedHtml` for code that grows at its end, such as a streamed fence. Null instead of "", also while not… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:25-41` |
| [`usePreviewInteraction`](src/previewHead.ts.md#interface-usePreviewInteraction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`usePreviewInteraction`](src/previewHead.ts.md#interface-usePreviewInteraction) | function | ×1 | ×1 | `full` turns true with the reader's first scroll or focus in a collapsed turn's preview. `attach` is the ref of an… | `src/frontend/packages/chat-ui/src/previewHead.ts:32-46` |

**`copyText`** · `src/frontend/packages/chat-ui/src/copyText.ts:4-12` · function · ×10 files · ×10 uses

```ts
export async function copyText(text: string): Promise<void>
```

Rejects when the text could not be copied.

**`fenceCode`** · `src/frontend/packages/chat-ui/src/fenceCode.ts:3-7` · function · ×6 files · ×7 uses

```ts
export function fenceCode(language: string, code: string): string
```

**`fenceCode`** · `src/frontend/packages/chat-ui/src/index.ts:9` · re-export · ×6 files · ×7 uses

Defined in [`src/frontend/packages/chat-ui/src/fenceCode.ts`](src/fenceCode.ts.md#interface-fenceCode)

**`useActionFeedback`** · `src/frontend/packages/chat-ui/src/useActionFeedback.ts:15-28` · function · ×5 files · ×5 uses

```ts
export function useActionFeedback(): { outcome: ActionOutcome; run: (action: () => Promise<void>) => void }
```

Runs an action and reports its outcome for a moment once it has settled; a rejection counts as failed.

**`COPY_ICONS`** · `src/frontend/packages/chat-ui/src/useActionFeedback.ts:12` · constant · ×3 files · ×3 uses

```ts
export const COPY_ICONS
```

**`CodeBlock`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:24-56` · function · ×3 files · ×3 uses

```tsx
export function CodeBlock({ codeString, language, plain = false, theme }: ThemedCodeBlockProps)
```

Highlighted code with numbered lines under a header with its language and a copy button. Needs `code.css`.

**`CodeBlock`** · `src/frontend/packages/chat-ui/src/index.ts:2` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](src/CodeBlock.tsx.md#interface-CodeBlock)

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/Turn.tsx:72-74` · function · ×3 files · ×8 uses

```tsx
export function TurnSurface({ children }: { children: ReactNode })
```

Inset surface inside an expanded card: the answer, or a tool call.

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×3 files · ×8 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnSurface)

**`handleListKey`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](src/listEditing.ts.md#interface-handleListKey)

**`handleListKey`** · `src/frontend/packages/chat-ui/src/listEditing.ts:109-119` · function · ×3 files · ×3 uses

```ts
export function handleListKey(event: KeyboardEvent<HTMLTextAreaElement>): boolean
```

Applies Enter, Tab and Shift+Tab inside a list of a markdown textarea. Answers whether it took the key.

**`CodeBlockProps`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:12-17` · interface · ×2 files · ×2 uses

```tsx
export interface CodeBlockProps
```

**`CodeBlockProps`** · `src/frontend/packages/chat-ui/src/index.ts:2` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](src/CodeBlock.tsx.md#interface-CodeBlockProps)

**`PREVIEW_HEAD_CHARS`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS)

**`PREVIEW_HEAD_CHARS`** · `src/frontend/packages/chat-ui/src/previewHead.ts:5` · constant · ×2 files · ×2 uses

```ts
export const PREVIEW_HEAD_CHARS
```

A few times what the preview shows, so that it can still scroll.

**`TurnCard`** · `src/frontend/packages/chat-ui/src/Turn.tsx:22-34` · function · ×2 files · ×4 uses

```tsx
export function TurnCard({ expanded, focused, ref, children }: {
  expanded: boolean
  /** Keyboard focus is on this turn. */
  focused?: boolean
  ref?: Ref<HTMLDivElement>
  children: ReactNode
})
```

Card around one question and its answer. Needs `turn.css`.

**`TurnCard`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnCard)

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/Turn.tsx:48-69` · function · ×2 files · ×4 uses

```tsx
export function TurnPreview({ tools, children }: { tools: TurnPreviewTool[]; children?: ReactNode })
```

Collapsed answer: one row per tool, then the answer in a scrollable surface. A click in it does not expand the card.

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnPreview)

**`previewHead`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](src/previewHead.ts.md#interface-previewHead)

**`previewHead`** · `src/frontend/packages/chat-ui/src/previewHead.ts:13-26` · function · ×2 files · ×2 uses

```ts
export function previewHead(markdown: string, limit: number): string
```

The start of `markdown`, a little more than `limit` characters: it ends between two blocks, so it parses like the start of the whole.
A code fence or `$$` block that runs past four times the limit is cut at a line end.

**`toRgba`** · `src/frontend/packages/chat-ui/src/themeColors.ts:10-19` · function · ×2 files · ×2 uses

```ts
export function toRgba(color: string): Rgba | null
```

`color` resolved to RGBA, null when it is invisible or no canvas can read it.

**`CopyAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:140-150` · function · ×1 files · ×1 uses

```tsx
export function CopyAction({ text, label }: { text: string; label: string })
```

**`CopyAction`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-CopyAction)

**`DiagramFrameProps`** · `src/frontend/packages/chat-ui/src/diagramFrame.ts:4-11` · interface · ×1 files · ×2 uses

```ts
export interface DiagramFrameProps
```

**`DiagramFrameProps`** · `src/frontend/packages/chat-ui/src/index.ts:4` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/diagramFrame.ts`](src/diagramFrame.ts.md#interface-DiagramFrameProps)

**`ForkAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:152-154` · function · ×1 files · ×1 uses

```tsx
export function ForkAction({ label, onFork }: { label: string; onFork: () => void })
```

**`ForkAction`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-ForkAction)

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:36-83` · function · ×1 files · ×1 uses

```tsx
export function MarkmapDiagram({ code, theme, paletteKey, Frame }: { code: string; /** The page's: the colors come from `<html>`. */ theme: ColorScheme; /** Changes when the role colors did within one theme: redraws. */ paletteKey?: string; Frame: DiagramFrame })
```

A markmap fence as a mind map, its source as a code block when it cannot be drawn. Needs `code.css`.

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram)

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:90-125` · function · ×1 files · ×1 uses

```tsx
export function MermaidDiagram({ code, theme, paletteKey, Frame }: { code: string; /** The page's: the colors come from `<html>`. */ theme: ColorScheme; /** Changes when the role colors did within one theme: redraws. */ paletteKey?: string; Frame: DiagramFrame })
```

A mermaid fence as a diagram, its source as a code block while it grows or when it cannot be drawn. Needs `code.css`.

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](src/MermaidDiagram.tsx.md#interface-MermaidDiagram)

**`TextEdit`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](src/listEditing.ts.md#interface-TextEdit)

**`TextEdit`** · `src/frontend/packages/chat-ui/src/listEditing.ts:8` · interface · ×1 files · ×1 uses

```ts
export interface TextEdit
```

Replaces `from`-`to` with `insert`, the caret goes to `caret`.

**`TurnAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:117-138` · function · ×1 files · ×2 uses

```tsx
export function TurnAction({ label, icon, onClick, tone }: {
  label: string
  icon: ReactNode
  onClick: () => void
  /** "failed" keeps the action in sight and red. */
  tone?: "danger" | "failed"
})
```

**`TurnAction`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnAction)

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/Turn.tsx:37-45` · function · ×1 files · ×1 uses

```tsx
export function TurnHeader({ label, icon, onExpand, ref }: { label: string; /** Marks a question that is no typed prompt. */ icon?: ReactNode; onExpand: () => void; ref?: Ref<HTMLButtonElement> })
```

Header of a collapsed turn, a click expands it.

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnHeader)

**`TurnRegion`** · `src/frontend/packages/chat-ui/src/Turn.tsx:77-115` · function · ×1 files · ×4 uses

```tsx
export function TurnRegion({ role, tail = "text", actions, onCollapse, icon, children }: {
  role: TurnRole
  /** What the content ends in. With "text" the last line of a paragraph also holds the actions. */
  tail?: "text" | "activity"
  actions?: ReactNode
  onCollapse?: () => void
  /** Marks a question that is no typed prompt. */
  icon?: ReactNode
  children: ReactNode
})
```

Content and hover actions for one side of a turn.

**`TurnRegion`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](src/Turn.tsx.md#interface-TurnRegion)

**`drawDiagramForPrint`** · `src/frontend/packages/chat-ui/src/diagramPrint.ts:14-18` · function · ×1 files · ×1 uses

```ts
export async function drawDiagramForPrint(fence: string): Promise<PrintedDiagram>
```

Draws a whole Markdown fence, a mind map with every branch open. Rejects when it is no diagram or cannot be drawn.

**`drawDiagramForPrint`** · `src/frontend/packages/chat-ui/src/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/diagramPrint.ts`](src/diagramPrint.ts.md#interface-drawDiagramForPrint)

**`installClickHints`** · `src/frontend/packages/chat-ui/src/hints.ts:180-197` · function · ×1 files · ×1 uses

```ts
export function installClickHints(): () => void
```

Listen for `f` on this window until the returned cleanup runs.

**`itemEnd`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](src/listEditing.ts.md#interface-itemEnd)

**`itemEnd`** · `src/frontend/packages/chat-ui/src/listEditing.ts:21-31` · function · ×1 files · ×1 uses

```ts
export function itemEnd(text: string, index: number): number
```

The end of the `index`-th list item's first line in `text`, or the end of `text`.

**`listEnter`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](src/listEditing.ts.md#interface-listEnter)

**`listEnter`** · `src/frontend/packages/chat-ui/src/listEditing.ts:64-71` · function · ×1 files · ×1 uses

```ts
export function listEnter(text: string, cursor: number): TextEdit | null
```

What Enter does with the caret at the end of a list item, null outside of one.

**`listTab`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](src/listEditing.ts.md#interface-listTab)

**`listTab`** · `src/frontend/packages/chat-ui/src/listEditing.ts:74-89` · function · ×1 files · ×2 uses

```ts
export function listTab(text: string, cursor: number, isShiftHeld: boolean): TextEdit | null
```

What Tab does in a list item, null outside of one. An item that can't move answers an edit without change.

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](src/useHighlightedHtml.ts.md#interface-useHighlightedHtml)

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:8-22` · function · ×1 files · ×1 uses

```ts
export function useHighlightedHtml(code: string, lang: string): string
```

Highlighted HTML of `code`, "" until the first highlight is ready or when Shiki fails to load. Changed code shows the previous HTML meanwhile.

**`useHighlightedLines`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:25-41` · function · ×1 files · ×1 uses

```ts
export function useHighlightedLines(code: string, lang: string, enabled = true): HighlightedLines | null
```

Like `useHighlightedHtml` for code that grows at its end, such as a streamed fence. Null instead of "", also while not `enabled` and after a change of `lang` until its first highlight.

**`usePreviewInteraction`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](src/previewHead.ts.md#interface-usePreviewInteraction)

**`usePreviewInteraction`** · `src/frontend/packages/chat-ui/src/previewHead.ts:32-46` · function · ×1 files · ×1 uses

```ts
export function usePreviewInteraction(): { full: boolean; attach: (host: HTMLElement | null) => (() => void) | undefined }
```

`full` turns true with the reader's first scroll or focus in a collapsed turn's preview.
`attach` is the ref of an element inside `TurnPreview`'s scroll region.
