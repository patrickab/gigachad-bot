# `src/frontend/packages/chat-ui`

The frontend's shared library `@gigachad/chat-ui` for showing conversations: answer cards, code, diagrams, copying.

Chats, agent threads, the editor and the factory views all show model output and take the look of its text, code blocks and diagrams from here, so that these are alike in them; the answer cards serve the desktop conversations, not the phone UI. The library displays and also handles input, such as copying, list typing in text fields and keyboard labels that activate controls; the view using it assembles the cards, passes in the color scheme and keeps which cards are open.

## Boundaries

- The package declares no dependencies: React, Shiki, mermaid, markmap and turndown must come from the surrounding frontend

## Parent

- [`src/frontend/packages/`](../packages.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`src/`](chat-ui/src.md)                  | Shared display library for conversations: code blocks, diagrams, answer cards, markdown styles, list typing and copying. |
| [`package.json`](chat-ui/package.json.md) | Package manifest of the frontend's shared chat rendering library, `@gigachad/chat-ui`. |

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/composerEditor/`](../components/ui/composerEditor.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/chat/preview/`](../features/chat/preview.md)
- [`src/frontend/features/conversation/`](../features/conversation.md)
- [`src/frontend/features/conversation/tools/`](../features/conversation/tools.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/lib/`](../lib.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fenceCode`](chat-ui/src/selectionToMarkdown.ts.md#interface-fenceCode) | re-export | ×4 | ×4 | from src/frontend/packages/chat-ui/src/selectionToMarkdown.ts | `src/frontend/packages/chat-ui/src/index.ts:6` |
| [`fenceCode`](chat-ui/src/selectionToMarkdown.ts.md#interface-fenceCode) | function | ×4 | ×4 | Fence `code` with a backtick run longer than any run inside it. | `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:8-12` |
| [`handleListKey`](chat-ui/src/listEditing.ts.md#interface-handleListKey) | re-export | ×4 | ×4 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`handleListKey`](chat-ui/src/listEditing.ts.md#interface-handleListKey) | function | ×4 | ×4 | Handles Enter, Tab and Shift+Tab of a markdown textarea inside a list. True: the key was taken. | `src/frontend/packages/chat-ui/src/listEditing.ts:109-119` |
| [`CodeBlock`](chat-ui/src/CodeBlock.tsx.md#interface-CodeBlock) | function | ×3 | ×3 | Syntax-highlighted code under a header with its language and a copy button, lines numbered. Shared by markdown-rendered… | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:26-60` |
| [`CodeBlock`](chat-ui/src/CodeBlock.tsx.md#interface-CodeBlock) | re-export | ×3 | ×3 | from src/frontend/packages/chat-ui/src/CodeBlock.tsx | `src/frontend/packages/chat-ui/src/index.ts:1` |
| [`CodeBlockProps`](chat-ui/src/CodeBlock.tsx.md#interface-CodeBlockProps) | interface | ×2 | ×2 | A code fence. `plain` skips highlighting, for diagrams drawn with text characters. | `src/frontend/packages/chat-ui/src/CodeBlock.tsx:12-16` |
| [`CodeBlockProps`](chat-ui/src/CodeBlock.tsx.md#interface-CodeBlockProps) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/CodeBlock.tsx | `src/frontend/packages/chat-ui/src/index.ts:1` |
| [`PREVIEW_HEAD_CHARS`](chat-ui/src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:5` |
| [`PREVIEW_HEAD_CHARS`](chat-ui/src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS) | constant | ×2 | ×2 | Characters of an answer a collapsed turn renders: a few times what its preview shows, so the preview can still scroll. | `src/frontend/packages/chat-ui/src/previewHead.ts:4` |
| [`TurnPreview`](chat-ui/src/Turn.tsx.md#interface-TurnPreview) | function | ×2 | ×4 | Collapsed answer: one row per tool, then the answer in a scrollable surface that never toggles the card. | `src/frontend/packages/chat-ui/src/Turn.tsx:45-66` |
| [`TurnPreview`](chat-ui/src/Turn.tsx.md#interface-TurnPreview) | re-export | ×2 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`TurnSurface`](chat-ui/src/Turn.tsx.md#interface-TurnSurface) | function | ×2 | ×6 | Inset surface inside an expanded card: the answer, or a tool call. | `src/frontend/packages/chat-ui/src/Turn.tsx:69-71` |
| [`TurnSurface`](chat-ui/src/Turn.tsx.md#interface-TurnSurface) | re-export | ×2 | ×6 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`previewHead`](chat-ui/src/previewHead.ts.md#interface-previewHead) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:5` |
| [`previewHead`](chat-ui/src/previewHead.ts.md#interface-previewHead) | function | ×2 | ×2 | The head of `markdown` for a collapsed turn's preview: cut at the first blank line past `limit` characters that is… | `src/frontend/packages/chat-ui/src/previewHead.ts:14-27` |
| [`selectionToMarkdown`](chat-ui/src/selectionToMarkdown.ts.md#interface-selectionToMarkdown) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/selectionToMarkdown.ts | `src/frontend/packages/chat-ui/src/index.ts:6` |
| [`selectionToMarkdown`](chat-ui/src/selectionToMarkdown.ts.md#interface-selectionToMarkdown) | function | ×2 | ×2 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:142-151` |
| [`CopyAction`](chat-ui/src/Turn.tsx.md#interface-CopyAction) | function | ×1 | ×1 | Copy `text` as markdown, confirmed by a check mark. | `src/frontend/packages/chat-ui/src/Turn.tsx:143-146` |
| [`CopyAction`](chat-ui/src/Turn.tsx.md#interface-CopyAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`ForkAction`](chat-ui/src/Turn.tsx.md#interface-ForkAction) | function | ×1 | ×1 | Start a new session or branch from this point. | `src/frontend/packages/chat-ui/src/Turn.tsx:149-151` |
| [`ForkAction`](chat-ui/src/Turn.tsx.md#interface-ForkAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`MarkmapDiagram`](chat-ui/src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram) | function | ×1 | ×1 | A markmap fence as a pannable, zoomable mind map in the host's color scheme, the source as a code block when it fails.… | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:54-177` |
| [`MarkmapDiagram`](chat-ui/src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`MarkmapViewport`](chat-ui/src/MarkmapDiagram.tsx.md#interface-MarkmapViewport) | interface | ×1 | ×1 | The map's viewport, for a host that moves its camera (e.g. keeps it centered while an embedding canvas zooms). The map… | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:44-51` |
| [`MarkmapViewport`](chat-ui/src/MarkmapDiagram.tsx.md#interface-MarkmapViewport) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`MermaidDiagram`](chat-ui/src/MermaidDiagram.tsx.md#interface-MermaidDiagram) | function | ×1 | ×1 | A mermaid fence rendered to SVG in the host's color scheme, the source as a code block while it grows or when it fails.… | `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:74-109` |
| [`MermaidDiagram`](chat-ui/src/MermaidDiagram.tsx.md#interface-MermaidDiagram) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MermaidDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:4` |
| [`TextEdit`](chat-ui/src/listEditing.ts.md#interface-TextEdit) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`TextEdit`](chat-ui/src/listEditing.ts.md#interface-TextEdit) | interface | ×1 | ×1 | Replaces `from`-`to` with `insert`, the caret goes to `caret`. | `src/frontend/packages/chat-ui/src/listEditing.ts:8` |
| [`TurnAction`](chat-ui/src/Turn.tsx.md#interface-TurnAction) | function | ×1 | ×1 | Icon button in a region's action row. | `src/frontend/packages/chat-ui/src/Turn.tsx:120-140` |
| [`TurnAction`](chat-ui/src/Turn.tsx.md#interface-TurnAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`TurnCard`](chat-ui/src/Turn.tsx.md#interface-TurnCard) | function | ×1 | ×2 | Card around one question and its answer. Pair with `turn.css`. | `src/frontend/packages/chat-ui/src/Turn.tsx:19-31` |
| [`TurnCard`](chat-ui/src/Turn.tsx.md#interface-TurnCard) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`TurnHeader`](chat-ui/src/Turn.tsx.md#interface-TurnHeader) | function | ×1 | ×1 | Collapsed header: `icon` (a question that is no typed prompt), one-line label and the expand chevron. | `src/frontend/packages/chat-ui/src/Turn.tsx:34-42` |
| [`TurnHeader`](chat-ui/src/Turn.tsx.md#interface-TurnHeader) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`TurnRegion`](chat-ui/src/Turn.tsx.md#interface-TurnRegion) | function | ×1 | ×4 | Content and hover actions for one side of a turn. | `src/frontend/packages/chat-ui/src/Turn.tsx:81-117` |
| [`TurnRegion`](chat-ui/src/Turn.tsx.md#interface-TurnRegion) | re-export | ×1 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`copyAcrossTexts`](chat-ui/src/selectionToMarkdown.ts.md#interface-copyAcrossTexts) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/selectionToMarkdown.ts | `src/frontend/packages/chat-ui/src/index.ts:6` |
| [`copyAcrossTexts`](chat-ui/src/selectionToMarkdown.ts.md#interface-copyAcrossTexts) | function | ×1 | ×1 | Document-level `copy` handler for a selection no single text contains: across messages, or begun beside one. Leaves… | `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:157-168` |
| [`installClickHints`](chat-ui/src/hints.ts.md#interface-installClickHints) | function | ×1 | ×1 | Listen for `f` on this window until the returned cleanup runs. | `src/frontend/packages/chat-ui/src/hints.ts:190-207` |
| [`itemEnd`](chat-ui/src/listEditing.ts.md#interface-itemEnd) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`itemEnd`](chat-ui/src/listEditing.ts.md#interface-itemEnd) | function | ×1 | ×1 | The end of the `index`-th list item's first line in `text`, or the end of `text`. | `src/frontend/packages/chat-ui/src/listEditing.ts:21-31` |
| [`listEnter`](chat-ui/src/listEditing.ts.md#interface-listEnter) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`listEnter`](chat-ui/src/listEditing.ts.md#interface-listEnter) | function | ×1 | ×1 | What Enter does with the caret at the end of a list item, null outside of one. | `src/frontend/packages/chat-ui/src/listEditing.ts:64-71` |
| [`listTab`](chat-ui/src/listEditing.ts.md#interface-listTab) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`listTab`](chat-ui/src/listEditing.ts.md#interface-listTab) | function | ×1 | ×2 | What Tab (`outdent`: Shift+Tab) does in a list item, null outside of one. An item that can't move answers an edit… | `src/frontend/packages/chat-ui/src/listEditing.ts:74-89` |
| [`useHighlightedHtml`](chat-ui/src/useHighlightedHtml.ts.md#interface-useHighlightedHtml) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/useHighlightedHtml.ts | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`useHighlightedHtml`](chat-ui/src/useHighlightedHtml.ts.md#interface-useHighlightedHtml) | function | ×1 | ×1 | Highlighted HTML of `code`, "" until the async highlight resolves (and while not `enabled`); superseded results are… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:7-22` |
| [`useHighlightedLines`](chat-ui/src/useHighlightedHtml.ts.md#interface-useHighlightedLines) | function | ×1 | ×1 | Highlighted lines of `code`, null until the async highlight resolves (and while not `enabled`). For code that grows at… | `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:28-45` |
| [`usePreviewInteraction`](chat-ui/src/previewHead.ts.md#interface-usePreviewInteraction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:5` |
| [`usePreviewInteraction`](chat-ui/src/previewHead.ts.md#interface-usePreviewInteraction) | function | ×1 | ×1 | Whether a collapsed turn's preview shows the whole answer: from the reader's first scroll or focus in it on. `attach`… | `src/frontend/packages/chat-ui/src/previewHead.ts:33-47` |

**`fenceCode`** · `src/frontend/packages/chat-ui/src/index.ts:6` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/selectionToMarkdown.ts`](chat-ui/src/selectionToMarkdown.ts.md#interface-fenceCode)

**`fenceCode`** · `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:8-12` · function · ×4 files · ×4 uses

```ts
export function fenceCode(language: string, code: string): string
```

Fence `code` with a backtick run longer than any run inside it.

**`handleListKey`** · `src/frontend/packages/chat-ui/src/index.ts:2` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](chat-ui/src/listEditing.ts.md#interface-handleListKey)

**`handleListKey`** · `src/frontend/packages/chat-ui/src/listEditing.ts:109-119` · function · ×4 files · ×4 uses

```ts
export function handleListKey(event: KeyboardEvent<HTMLTextAreaElement>): boolean
```

Handles Enter, Tab and Shift+Tab of a markdown textarea inside a list. True: the key was taken.

**`CodeBlock`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:26-60` · function · ×3 files · ×3 uses

```tsx
export function CodeBlock({ codeString, language, plain = false, theme }: ThemedCodeBlockProps)
```

Syntax-highlighted code under a header with its language and a copy button, lines numbered. Shared by
 markdown-rendered fenced code and any other surface that needs to show a script (e.g. a tool call's source).
 `plain` skips highlighting and line numbers, for diagrams drawn with text characters. Styled by `code.css`.

**`CodeBlock`** · `src/frontend/packages/chat-ui/src/index.ts:1` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](chat-ui/src/CodeBlock.tsx.md#interface-CodeBlock)

**`CodeBlockProps`** · `src/frontend/packages/chat-ui/src/CodeBlock.tsx:12-16` · interface · ×2 files · ×2 uses

```tsx
export interface CodeBlockProps
```

A code fence. `plain` skips highlighting, for diagrams drawn with text characters.

**`CodeBlockProps`** · `src/frontend/packages/chat-ui/src/index.ts:1` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](chat-ui/src/CodeBlock.tsx.md#interface-CodeBlockProps)

**`PREVIEW_HEAD_CHARS`** · `src/frontend/packages/chat-ui/src/index.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](chat-ui/src/previewHead.ts.md#interface-PREVIEW_HEAD_CHARS)

**`PREVIEW_HEAD_CHARS`** · `src/frontend/packages/chat-ui/src/previewHead.ts:4` · constant · ×2 files · ×2 uses

```ts
export const PREVIEW_HEAD_CHARS
```

Characters of an answer a collapsed turn renders: a few times what its preview shows, so the preview can still scroll.

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/Turn.tsx:45-66` · function · ×2 files · ×4 uses

```tsx
export function TurnPreview({ tools, children }: { tools: TurnPreviewTool[]; children?: ReactNode })
```

Collapsed answer: one row per tool, then the answer in a scrollable surface that never toggles the card.

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](chat-ui/src/Turn.tsx.md#interface-TurnPreview)

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/Turn.tsx:69-71` · function · ×2 files · ×6 uses

```tsx
export function TurnSurface({ children }: { children: ReactNode })
```

Inset surface inside an expanded card: the answer, or a tool call.

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×2 files · ×6 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](chat-ui/src/Turn.tsx.md#interface-TurnSurface)

**`previewHead`** · `src/frontend/packages/chat-ui/src/index.ts:5` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](chat-ui/src/previewHead.ts.md#interface-previewHead)

**`previewHead`** · `src/frontend/packages/chat-ui/src/previewHead.ts:14-27` · function · ×2 files · ×2 uses

```ts
export function previewHead(markdown: string, limit: number = PREVIEW_HEAD_CHARS): string
```

The head of `markdown` for a collapsed turn's preview: cut at the first blank line past `limit` characters that is
outside code fences and `$$` blocks, so the head parses like the start of the whole. Shorter markdown is returned as is.

A block still open four limits in is cut at a line end.

**`selectionToMarkdown`** · `src/frontend/packages/chat-ui/src/index.ts:6` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/selectionToMarkdown.ts`](chat-ui/src/selectionToMarkdown.ts.md#interface-selectionToMarkdown)

**`selectionToMarkdown`** · `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:142-151` · function · ×2 files · ×2 uses

```ts
export function selectionToMarkdown(selection: Selection, root: HTMLElement): string | null
```

Markdown for the current selection inside `root`, or null when nothing is selected.

**`CopyAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:143-146` · function · ×1 files · ×1 uses

```tsx
export function CopyAction({ text, label }: { text: string; label: string })
```

Copy `text` as markdown, confirmed by a check mark.

**`CopyAction`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](chat-ui/src/Turn.tsx.md#interface-CopyAction)

**`ForkAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:149-151` · function · ×1 files · ×1 uses

```tsx
export function ForkAction({ label, onFork }: { label: string; onFork: () => void })
```

Start a new session or branch from this point.

**`ForkAction`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](chat-ui/src/Turn.tsx.md#interface-ForkAction)

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:54-177` · function · ×1 files · ×1 uses

```tsx
export function MarkmapDiagram({ code, theme, viewportRef }: { code: string; theme: ColorScheme; viewportRef?: Ref<MarkmapViewport> })
```

A markmap fence as a pannable, zoomable mind map in the host's color scheme, the source as a code block when it fails. Styled by `code.css`.

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](chat-ui/src/MarkmapDiagram.tsx.md#interface-MarkmapDiagram)

**`MarkmapViewport`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:44-51` · interface · ×1 files · ×1 uses

```tsx
export interface MarkmapViewport
```

The map's viewport, for a host that moves its camera (e.g. keeps it centered while an embedding canvas zooms).
The map is a viewport pinned to its top-left corner, like React Flow.

**`MarkmapViewport`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](chat-ui/src/MarkmapDiagram.tsx.md#interface-MarkmapViewport)

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/MermaidDiagram.tsx:74-109` · function · ×1 files · ×1 uses

```tsx
export function MermaidDiagram({ code, theme }: { code: string; theme: ColorScheme })
```

A mermaid fence rendered to SVG in the host's color scheme, the source as a code block while it grows or when it fails. Styled by `code.css`.

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:4` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](chat-ui/src/MermaidDiagram.tsx.md#interface-MermaidDiagram)

**`TextEdit`** · `src/frontend/packages/chat-ui/src/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](chat-ui/src/listEditing.ts.md#interface-TextEdit)

**`TextEdit`** · `src/frontend/packages/chat-ui/src/listEditing.ts:8` · interface · ×1 files · ×1 uses

```ts
export interface TextEdit
```

Replaces `from`-`to` with `insert`, the caret goes to `caret`.

**`TurnAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:120-140` · function · ×1 files · ×1 uses

```tsx
export function TurnAction({ label, icon, onClick, tone }: {
  label: string
  icon: ReactNode
  onClick: () => void
  tone?: "danger"
})
```

Icon button in a region's action row.

**`TurnAction`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](chat-ui/src/Turn.tsx.md#interface-TurnAction)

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

**`TurnCard`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](chat-ui/src/Turn.tsx.md#interface-TurnCard)

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/Turn.tsx:34-42` · function · ×1 files · ×1 uses

```tsx
export function TurnHeader({ label, icon, onExpand, ref }: { label: string; icon?: ReactNode; onExpand: () => void; ref?: Ref<HTMLButtonElement> })
```

Collapsed header: `icon` (a question that is no typed prompt), one-line label and the expand chevron.

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](chat-ui/src/Turn.tsx.md#interface-TurnHeader)

**`TurnRegion`** · `src/frontend/packages/chat-ui/src/Turn.tsx:81-117` · function · ×1 files · ×4 uses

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
- A question's actions stand under the chevron, an answer's below its content

**`TurnRegion`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](chat-ui/src/Turn.tsx.md#interface-TurnRegion)

**`copyAcrossTexts`** · `src/frontend/packages/chat-ui/src/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/selectionToMarkdown.ts`](chat-ui/src/selectionToMarkdown.ts.md#interface-copyAcrossTexts)

**`copyAcrossTexts`** · `src/frontend/packages/chat-ui/src/selectionToMarkdown.ts:157-168` · function · ×1 files · ×1 uses

```ts
export function copyAcrossTexts(event: ClipboardEvent): void
```

Document-level `copy` handler for a selection no single text contains: across messages, or begun beside one.
Leaves editors and selections without rendered markdown to the browser.

**`installClickHints`** · `src/frontend/packages/chat-ui/src/hints.ts:190-207` · function · ×1 files · ×1 uses

```ts
export function installClickHints(): () => void
```

Listen for `f` on this window until the returned cleanup runs.

**`itemEnd`** · `src/frontend/packages/chat-ui/src/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](chat-ui/src/listEditing.ts.md#interface-itemEnd)

**`itemEnd`** · `src/frontend/packages/chat-ui/src/listEditing.ts:21-31` · function · ×1 files · ×1 uses

```ts
export function itemEnd(text: string, index: number): number
```

The end of the `index`-th list item's first line in `text`, or the end of `text`.

**`listEnter`** · `src/frontend/packages/chat-ui/src/index.ts:2` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](chat-ui/src/listEditing.ts.md#interface-listEnter)

**`listEnter`** · `src/frontend/packages/chat-ui/src/listEditing.ts:64-71` · function · ×1 files · ×1 uses

```ts
export function listEnter(text: string, cursor: number): TextEdit | null
```

What Enter does with the caret at the end of a list item, null outside of one.

**`listTab`** · `src/frontend/packages/chat-ui/src/index.ts:2` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](chat-ui/src/listEditing.ts.md#interface-listTab)

**`listTab`** · `src/frontend/packages/chat-ui/src/listEditing.ts:74-89` · function · ×1 files · ×2 uses

```ts
export function listTab(text: string, cursor: number, outdent: boolean): TextEdit | null
```

What Tab (`outdent`: Shift+Tab) does in a list item, null outside of one. An item that can't move answers an edit without change.

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](chat-ui/src/useHighlightedHtml.ts.md#interface-useHighlightedHtml)

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:7-22` · function · ×1 files · ×1 uses

```ts
export function useHighlightedHtml(code: string, lang: string, enabled = true): string
```

Highlighted HTML of `code`, "" until the async highlight resolves (and while not `enabled`); superseded results are dropped.

**`useHighlightedLines`** · `src/frontend/packages/chat-ui/src/useHighlightedHtml.ts:28-45` · function · ×1 files · ×1 uses

```ts
export function useHighlightedLines(code: string, lang: string, enabled = true): HighlightedLines | null
```

Highlighted lines of `code`, null until the async highlight resolves (and while not `enabled`).
For code that grows at its end: a streamed fence tokenizes each line once, not the whole block per character.

**`usePreviewInteraction`** · `src/frontend/packages/chat-ui/src/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](chat-ui/src/previewHead.ts.md#interface-usePreviewInteraction)

**`usePreviewInteraction`** · `src/frontend/packages/chat-ui/src/previewHead.ts:33-47` · function · ×1 files · ×1 uses

```ts
export function usePreviewInteraction(): { full: boolean; attach: (host: HTMLElement | null) => (() => void) | undefined }
```

Whether a collapsed turn's preview shows the whole answer: from the reader's first scroll or focus in it on.
`attach` is the ref of an element inside `TurnPreview`'s scroll region.
