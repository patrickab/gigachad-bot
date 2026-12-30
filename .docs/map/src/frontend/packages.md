# `src/frontend/packages`

Holds the web frontend's libraries: the shared display of conversations with a model and the app's animated background.

Chats, agent threads, the editor and the factory screens all show model output. They take its look and behaviour from one library here, `chat-ui`, so a code block or diagram is the same in each of them, and an answer card is the same in the desktop's chats, agent threads and factory agent sessions. That library displays and also handles input, such as copying, list typing and keyboard labels that activate controls: the view using it assembles the cards, passes in the color scheme and keeps which cards are open. The other library, `deepfocus-ambient`, draws the night ocean behind the app and is a git submodule with a repository of its own.

## Where to change

- Change how an answer card or its action buttons look in the desktop's conversations: `src/frontend/packages/chat-ui/src/Turn.tsx`, `src/frontend/packages/chat-ui/src/turn.css`
- Change what is copied when text is selected across messages: `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts`
- Change how much of a long answer a collapsed card renders: `src/frontend/packages/chat-ui/src/previewHead.ts`

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                              | Description |
| --------------------------------- | --- |
| [`chat-ui/`](packages/chat-ui.md) | The frontend's shared library `@gigachad/chat-ui` for showing conversations: answer cards, code, diagrams. |

## Imported by

- [`src/frontend/app/_components/`](app/_components.md)
- [`src/frontend/components/content/`](components/content.md)
- [`src/frontend/components/content/markdown/`](components/content/markdown.md)
- [`src/frontend/components/content/passages/`](components/content/passages.md)
- [`src/frontend/components/diagram/`](components/diagram.md)
- [`src/frontend/components/ui/`](components/ui.md)
- [`src/frontend/components/ui/composerEditor/`](components/ui/composerEditor.md)
- [`src/frontend/features/ambient/`](features/ambient.md)
- [`src/frontend/features/chat/`](features/chat.md)
- [`src/frontend/features/conversation/`](features/conversation.md)
- [`src/frontend/features/conversation/preview/`](features/conversation/preview.md)
- [`src/frontend/features/conversation/tools/`](features/conversation/tools.md)
- [`src/frontend/features/editor/`](features/editor.md)
- [`src/frontend/features/editor/diff/`](features/editor/diff.md)
- [`src/frontend/features/factory/`](features/factory.md)
- [`src/frontend/features/pi/`](features/pi.md)
- [`src/frontend/features/pi/session-page/`](features/pi/session-page.md)
- [`src/frontend/features/sharing/`](features/sharing.md)
- [`src/frontend/features/sign-in/`](features/sign-in.md)
- [`src/frontend/features/store/`](features/store.md)
- [`src/frontend/features/workbench/`](features/workbench.md)
- [`src/frontend/lib/`](lib.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`copyText`](packages/chat-ui/src/copyText.ts.md#interface-copyText) | function | ×10 | ×10 | Rejects when the text could not be copied. | `src/frontend/packages/chat-ui/src/copyText.ts:4-12` |
| [`fenceCode`](packages/chat-ui/src/fenceCode.ts.md#interface-fenceCode) | function | ×6 | ×7 |  | `src/frontend/packages/chat-ui/src/fenceCode.ts:3-7` |
| [`fenceCode`](packages/chat-ui/src/fenceCode.ts.md#interface-fenceCode) | re-export | ×6 | ×7 | from src/frontend/packages/chat-ui/src/fenceCode.ts | `src/frontend/packages/chat-ui/src/index.ts:9` |
| [`useActionFeedback`](packages/chat-ui/src/useActionFeedback.ts.md#interface-useActionFeedback) | function | ×5 | ×5 | Runs an action and reports its outcome for a moment once it has settled; a rejection counts as failed. | `src/frontend/packages/chat-ui/src/useActionFeedback.ts:15-28` |
| [`COPY_ICONS`](packages/chat-ui/src/useActionFeedback.ts.md#interface-COPY_ICONS) | constant | ×3 | ×3 |  | `src/frontend/packages/chat-ui/src/useActionFeedback.ts:12` |
| [`CodeBlock`](packages/chat-ui/src/CodeBlock.tsx.md#interface-CodeBlock) | function | ×3 | ×3 | Highlighted code with numbered lines under a header with its language and a copy button. Needs `code.css`. | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:24-56` |
| [`CodeBlock`](packages/chat-ui/src/CodeBlock.tsx.md#interface-CodeBlock) | re-export | ×3 | ×3 | from src/frontend/packages/chat-ui/src/CodeBlock.tsx | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`TurnSurface`](packages/chat-ui/src/Turn.tsx.md#interface-TurnSurface) | function | ×3 | ×8 | Inset surface inside an expanded card: the answer, or a tool call. | `src/frontend/packages/chat-ui/src/Turn.tsx:72-74` |
| [`TurnSurface`](packages/chat-ui/src/Turn.tsx.md#interface-TurnSurface) | re-export | ×3 | ×8 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`handleListKey`](packages/chat-ui/src/listEditing.ts.md#interface-handleListKey) | re-export | ×3 | ×3 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`handleListKey`](packages/chat-ui/src/listEditing.ts.md#interface-handleListKey) | function | ×3 | ×3 | Applies Enter, Tab and Shift+Tab inside a list of a markdown textarea. Answers whether it took the key. | `src/frontend/packages/chat-ui/src/listEditing.ts:109-119` |
| [`CodeBlockProps`](packages/chat-ui/src/CodeBlock.tsx.md#interface-CodeBlockProps) | interface | ×2 | ×2 |  | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:12-17` |
| [`CodeBlockProps`](packages/chat-ui/src/CodeBlock.tsx.md#interface-CodeBlockProps) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/CodeBlock.tsx | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`PREVIEW_HEAD_CHARS`](packages/chat-ui/src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`PREVIEW_HEAD_CHARS`](packages/chat-ui/src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS) | constant | ×2 | ×2 | A few times what the preview shows, so that it can still scroll. | `src/frontend/packages/chat-ui/src/previewHead.ts:5` |
| [`TurnCard`](packages/chat-ui/src/Turn.tsx.md#interface-TurnCard) | function | ×2 | ×4 | Card around one question and its answer. Needs `turn.css`. | `src/frontend/packages/chat-ui/src/Turn.tsx:22-34` |
| [`TurnCard`](packages/chat-ui/src/Turn.tsx.md#interface-TurnCard) | re-export | ×2 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`TurnPreview`](packages/chat-ui/src/Turn.tsx.md#interface-TurnPreview) | function | ×2 | ×4 | Collapsed answer: one row per tool, then the answer in a scrollable surface. A click in it does not expand the card. | `src/frontend/packages/chat-ui/src/Turn.tsx:48-69` |
| [`TurnPreview`](packages/chat-ui/src/Turn.tsx.md#interface-TurnPreview) | re-export | ×2 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`previewHead`](packages/chat-ui/src/previewHead.ts.md#interface-previewHead) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`previewHead`](packages/chat-ui/src/previewHead.ts.md#interface-previewHead) | function | ×2 | ×2 | The start of `markdown`, a little more than `limit` characters: it ends between two blocks, so it parses like the start… | `src/frontend/packages/chat-ui/src/previewHead.ts:13-26` |
| [`toRgba`](packages/chat-ui/src/themeColors.ts.md#interface-toRgba) | function | ×2 | ×2 | `color` resolved to RGBA, null when it is invisible or no canvas can read it. | `src/frontend/packages/chat-ui/src/themeColors.ts:10-19` |
| [`CopyAction`](packages/chat-ui/src/Turn.tsx.md#interface-CopyAction) | function | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:140-150` |
| [`CopyAction`](packages/chat-ui/src/Turn.tsx.md#interface-CopyAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`DiagramFrameProps`](packages/chat-ui/src/diagramFrame.ts.md#interface-DiagramFrameProps) | interface | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/diagramFrame.ts:4-11` |
| [`DiagramFrameProps`](packages/chat-ui/src/diagramFrame.ts.md#interface-DiagramFrameProps) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/diagramFrame.ts | `src/frontend/packages/chat-ui/src/index.ts:4` |
| [`ForkAction`](packages/chat-ui/src/Turn.tsx.md#interface-ForkAction) | function | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:152-154` |
| [`ForkAction`](packages/chat-ui/src/Turn.tsx.md#interface-ForkAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`MarkmapDiagram`](packages/chat-ui/src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram) | function | ×1 | ×1 | A markmap fence as a mind map, its source as a code block when it cannot be drawn. Needs `code.css`. | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:36-83` |
| [`MarkmapDiagram`](packages/chat-ui/src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:6` |
| [`MermaidDiagram`](packages/chat-ui/src/MermaidDiagram.tsx.md#interface-MermaidDiagram) | function | ×1 | ×1 | A mermaid fence as a diagram, its source as a code block while it grows or when it cannot be drawn. Needs `code.css`. | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:90-125` |
| [`MermaidDiagram`](packages/chat-ui/src/MermaidDiagram.tsx.md#interface-MermaidDiagram) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MermaidDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`TextEdit`](packages/chat-ui/src/listEditing.ts.md#interface-TextEdit) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`TextEdit`](packages/chat-ui/src/listEditing.ts.md#interface-TextEdit) | interface | ×1 | ×1 | Replaces `from`-`to` with `insert`, the caret goes to `caret`. | `src/frontend/packages/chat-ui/src/listEditing.ts:8` |
| [`TurnAction`](packages/chat-ui/src/Turn.tsx.md#interface-TurnAction) | function | ×1 | ×2 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:117-138` |
| [`TurnAction`](packages/chat-ui/src/Turn.tsx.md#interface-TurnAction) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`TurnHeader`](packages/chat-ui/src/Turn.tsx.md#interface-TurnHeader) | function | ×1 | ×1 | Header of a collapsed turn, a click expands it. | `src/frontend/packages/chat-ui/src/Turn.tsx:37-45` |
| [`TurnHeader`](packages/chat-ui/src/Turn.tsx.md#interface-TurnHeader) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`TurnRegion`](packages/chat-ui/src/Turn.tsx.md#interface-TurnRegion) | function | ×1 | ×4 | Content and hover actions for one side of a turn. | `src/frontend/packages/chat-ui/src/Turn.tsx:77-115` |
| [`TurnRegion`](packages/chat-ui/src/Turn.tsx.md#interface-TurnRegion) | re-export | ×1 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`drawDiagramForPrint`](packages/chat-ui/src/diagramPrint.ts.md#interface-drawDiagramForPrint) | function | ×1 | ×1 | Draws a whole Markdown fence, a mind map with every branch open. Rejects when it is no diagram or cannot be drawn. | `src/frontend/packages/chat-ui/src/diagramPrint.ts:14-18` |
| [`drawDiagramForPrint`](packages/chat-ui/src/diagramPrint.ts.md#interface-drawDiagramForPrint) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/diagramPrint.ts | `src/frontend/packages/chat-ui/src/index.ts:5` |
| [`installClickHints`](packages/chat-ui/src/hints.ts.md#interface-installClickHints) | function | ×1 | ×1 | Listen for `f` on this window until the returned cleanup runs. | `src/frontend/packages/chat-ui/src/hints.ts:180-197` |
| [`itemEnd`](packages/chat-ui/src/listEditing.ts.md#interface-itemEnd) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`itemEnd`](packages/chat-ui/src/listEditing.ts.md#interface-itemEnd) | function | ×1 | ×1 | The end of the `index`-th list item's first line in `text`, or the end of `text`. | `src/frontend/packages/chat-ui/src/listEditing.ts:21-31` |
| [`listEnter`](packages/chat-ui/src/listEditing.ts.md#interface-listEnter) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`listEnter`](packages/chat-ui/src/listEditing.ts.md#interface-listEnter) | function | ×1 | ×1 | What Enter does with the caret at the end of a list item, null outside of one. | `src/frontend/packages/chat-ui/src/listEditing.ts:64-71` |
| [`listTab`](packages/chat-ui/src/listEditing.ts.md#interface-listTab) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`listTab`](packages/chat-ui/src/listEditing.ts.md#interface-listTab) | function | ×1 | ×2 | What Tab does in a list item, null outside of one. An item that can't move answers an edit without change. | `src/frontend/packages/chat-ui/src/listEditing.ts:74-89` |
| [`useHighlightedHtml`](packages/chat-ui/src/useHighlightedHtml.ts.md#interface-useHighlightedHtml) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/useHighlightedHtml.ts | `src/frontend/packages/chat-ui/src/index.ts:11` |
| [`useHighlightedHtml`](packages/chat-ui/src/useHighlightedHtml.ts.md#interface-useHighlightedHtml) | function | ×1 | ×1 | Highlighted HTML of `code`, "" until the first highlight is ready or when Shiki fails to load. Changed code shows the… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:8-22` |
| [`useHighlightedLines`](packages/chat-ui/src/useHighlightedHtml.ts.md#interface-useHighlightedLines) | function | ×1 | ×1 | Like `useHighlightedHtml` for code that grows at its end, such as a streamed fence. Null instead of "", also while not… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:25-41` |
| [`usePreviewInteraction`](packages/chat-ui/src/previewHead.ts.md#interface-usePreviewInteraction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`usePreviewInteraction`](packages/chat-ui/src/previewHead.ts.md#interface-usePreviewInteraction) | function | ×1 | ×1 | `full` turns true with the reader's first scroll or focus in a collapsed turn's preview. `attach` is the ref of an… | `src/frontend/packages/chat-ui/src/previewHead.ts:32-46` |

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

Defined in [`src/frontend/packages/chat-ui/src/fenceCode.ts`](packages/chat-ui/src/fenceCode.ts.md#interface-fenceCode)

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

Defined in [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](packages/chat-ui/src/CodeBlock.tsx.md#interface-CodeBlock)

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/Turn.tsx:72-74` · function · ×3 files · ×8 uses

```tsx
export function TurnSurface({ children }: { children: ReactNode })
```

Inset surface inside an expanded card: the answer, or a tool call.

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×3 files · ×8 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](packages/chat-ui/src/Turn.tsx.md#interface-TurnSurface)

**`handleListKey`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](packages/chat-ui/src/listEditing.ts.md#interface-handleListKey)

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

Defined in [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](packages/chat-ui/src/CodeBlock.tsx.md#interface-CodeBlockProps)

**`PREVIEW_HEAD_CHARS`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](packages/chat-ui/src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS)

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

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](packages/chat-ui/src/Turn.tsx.md#interface-TurnCard)

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/Turn.tsx:48-69` · function · ×2 files · ×4 uses

```tsx
export function TurnPreview({ tools, children }: { tools: TurnPreviewTool[]; children?: ReactNode })
```

Collapsed answer: one row per tool, then the answer in a scrollable surface. A click in it does not expand the card.

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](packages/chat-ui/src/Turn.tsx.md#interface-TurnPreview)

**`previewHead`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](packages/chat-ui/src/previewHead.ts.md#interface-previewHead)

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

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](packages/chat-ui/src/Turn.tsx.md#interface-CopyAction)

**`DiagramFrameProps`** · `src/frontend/packages/chat-ui/src/diagramFrame.ts:4-11` · interface · ×1 files · ×2 uses

```ts
export interface DiagramFrameProps
```

**`DiagramFrameProps`** · `src/frontend/packages/chat-ui/src/index.ts:4` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/diagramFrame.ts`](packages/chat-ui/src/diagramFrame.ts.md#interface-DiagramFrameProps)

**`ForkAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:152-154` · function · ×1 files · ×1 uses

```tsx
export function ForkAction({ label, onFork }: { label: string; onFork: () => void })
```

**`ForkAction`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](packages/chat-ui/src/Turn.tsx.md#interface-ForkAction)

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:36-83` · function · ×1 files · ×1 uses

```tsx
export function MarkmapDiagram({ code, theme, paletteKey, Frame }: { code: string; /** The page's: the colors come from `<html>`. */ theme: ColorScheme; /** Changes when the role colors did within one theme: redraws. */ paletteKey?: string; Frame: DiagramFrame })
```

A markmap fence as a mind map, its source as a code block when it cannot be drawn. Needs `code.css`.

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](packages/chat-ui/src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram)

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:90-125` · function · ×1 files · ×1 uses

```tsx
export function MermaidDiagram({ code, theme, paletteKey, Frame }: { code: string; /** The page's: the colors come from `<html>`. */ theme: ColorScheme; /** Changes when the role colors did within one theme: redraws. */ paletteKey?: string; Frame: DiagramFrame })
```

A mermaid fence as a diagram, its source as a code block while it grows or when it cannot be drawn. Needs `code.css`.

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](packages/chat-ui/src/MermaidDiagram.tsx.md#interface-MermaidDiagram)

**`TextEdit`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](packages/chat-ui/src/listEditing.ts.md#interface-TextEdit)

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

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](packages/chat-ui/src/Turn.tsx.md#interface-TurnAction)

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/Turn.tsx:37-45` · function · ×1 files · ×1 uses

```tsx
export function TurnHeader({ label, icon, onExpand, ref }: { label: string; /** Marks a question that is no typed prompt. */ icon?: ReactNode; onExpand: () => void; ref?: Ref<HTMLButtonElement> })
```

Header of a collapsed turn, a click expands it.

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](packages/chat-ui/src/Turn.tsx.md#interface-TurnHeader)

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

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](packages/chat-ui/src/Turn.tsx.md#interface-TurnRegion)

**`drawDiagramForPrint`** · `src/frontend/packages/chat-ui/src/diagramPrint.ts:14-18` · function · ×1 files · ×1 uses

```ts
export async function drawDiagramForPrint(fence: string): Promise<PrintedDiagram>
```

Draws a whole Markdown fence, a mind map with every branch open. Rejects when it is no diagram or cannot be drawn.

**`drawDiagramForPrint`** · `src/frontend/packages/chat-ui/src/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/diagramPrint.ts`](packages/chat-ui/src/diagramPrint.ts.md#interface-drawDiagramForPrint)

**`installClickHints`** · `src/frontend/packages/chat-ui/src/hints.ts:180-197` · function · ×1 files · ×1 uses

```ts
export function installClickHints(): () => void
```

Listen for `f` on this window until the returned cleanup runs.

**`itemEnd`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](packages/chat-ui/src/listEditing.ts.md#interface-itemEnd)

**`itemEnd`** · `src/frontend/packages/chat-ui/src/listEditing.ts:21-31` · function · ×1 files · ×1 uses

```ts
export function itemEnd(text: string, index: number): number
```

The end of the `index`-th list item's first line in `text`, or the end of `text`.

**`listEnter`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](packages/chat-ui/src/listEditing.ts.md#interface-listEnter)

**`listEnter`** · `src/frontend/packages/chat-ui/src/listEditing.ts:64-71` · function · ×1 files · ×1 uses

```ts
export function listEnter(text: string, cursor: number): TextEdit | null
```

What Enter does with the caret at the end of a list item, null outside of one.

**`listTab`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](packages/chat-ui/src/listEditing.ts.md#interface-listTab)

**`listTab`** · `src/frontend/packages/chat-ui/src/listEditing.ts:74-89` · function · ×1 files · ×2 uses

```ts
export function listTab(text: string, cursor: number, isShiftHeld: boolean): TextEdit | null
```

What Tab does in a list item, null outside of one. An item that can't move answers an edit without change.

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](packages/chat-ui/src/useHighlightedHtml.ts.md#interface-useHighlightedHtml)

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

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](packages/chat-ui/src/previewHead.ts.md#interface-usePreviewInteraction)

**`usePreviewInteraction`** · `src/frontend/packages/chat-ui/src/previewHead.ts:32-46` · function · ×1 files · ×1 uses

```ts
export function usePreviewInteraction(): { full: boolean; attach: (host: HTMLElement | null) => (() => void) | undefined }
```

`full` turns true with the reader's first scroll or focus in a collapsed turn's preview.
`attach` is the ref of an element inside `TurnPreview`'s scroll region.
