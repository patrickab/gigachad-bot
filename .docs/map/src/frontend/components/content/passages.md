# `src/frontend/components/content/passages`

?

## Parent

- [`src/frontend/components/content/`](../content.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`CommentTray.tsx`](passages/CommentTray.tsx.md)       | The bar of the comments waiting for one recipient: how many, the list on a press, and Send where it is not a composer's. |
| [`PassageActions.tsx`](passages/PassageActions.tsx.md) | The two buttons at a selected passage: Ask and Comment. Pressing one keeps the selection. |
| [`PassageCards.tsx`](passages/PassageCards.tsx.md)     | The cards at a passage: a note being written or changed, and a question with its answer streaming in. |
| [`Passages.tsx`](passages/Passages.tsx.md)             | Ask about or comment on text selected in rendered content: the one primitive for it. |
| [`commentStore.ts`](passages/commentStore.ts.md)       | The comments waiting to be sent, per recipient (a composer's draft key, a document's chat): they survive a reload. |
| [`passage.ts`](passages/passage.ts.md)                 | A commented passage: how it is remembered, found again in a changed text, and told to an agent. Pure functions, no DOM. |
| [`passageText.ts`](passages/passageText.ts.md)         | The selected passage of rendered Markdown as the agent reads it: Markdown, with formulas and code as their source. |
| [`shownText.ts`](passages/shownText.ts.md)             | The text a container shows, with the way between its offsets and DOM ranges: what a passage's anchor is kept against. |
| [`sourceLines.ts`](passages/sourceLines.ts.md)         | The source lines of a passage selected in rendered Markdown, for the agent and for showing it in Neovim. |
| [`usePassageMarks.ts`](passages/usePassageMarks.ts.md) | Highlights the commented passages of a container with the CSS Custom Highlight API: the content's DOM stays as it is,… |
| [`useSendComments.ts`](passages/useSendComments.ts.md) | Sending every waiting comment of a recipient as one message: they leave the bar only once the message went out. |

## Imports from

- [`src/frontend/components/content/`](../content.md)
- [`src/frontend/components/content/markdown/`](markdown.md)
- [`src/frontend/components/ui/`](../ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/packages/chat-ui/src/`](../../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/components/content/pdf/`](pdf.md)
- [`src/frontend/features/chat/`](../../features/chat.md)
- [`src/frontend/features/conversation/`](../../features/conversation.md)
- [`src/frontend/features/conversation/composer/`](../../features/conversation/composer.md)
- [`src/frontend/features/editor/diff/`](../../features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](../../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../../features/factory.md)
- [`src/frontend/features/factory/panel/`](../../features/factory/panel.md)
- [`src/frontend/features/latex/`](../../features/latex.md)
- [`src/frontend/features/pi/`](../../features/pi.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AskProps`](passages/Passages.tsx.md#interface-AskProps) | interface | ×6 | ×7 | What an ask surface draws at the passage, `AskCard` with its own way to an answer. | `src/frontend/components/content/passages/Passages.tsx:34` |
| [`Passages`](passages/Passages.tsx.md#interface-Passages) | function | ×6 | ×6 |  | `src/frontend/components/content/passages/Passages.tsx:68-183` |
| [`CommentTray`](passages/CommentTray.tsx.md#interface-CommentTray) | function | ×4 | ×4 |  | `src/frontend/components/content/passages/CommentTray.tsx:15-53` |
| [`commentsFor`](passages/commentStore.ts.md#interface-commentsFor) | function | ×4 | ×5 |  | `src/frontend/components/content/passages/commentStore.ts:32-39` |
| [`ReadPassage`](passages/Passages.tsx.md#interface-ReadPassage) | interface | ×3 | ×3 | What a surface knows about a selected range. | `src/frontend/components/content/passages/Passages.tsx:23-29` |
| [`commentsMessage`](passages/passage.ts.md#interface-commentsMessage) | function | ×3 | ×3 | `comments` as one message to an agent. | `src/frontend/components/content/passages/passage.ts:162-169` |
| [`useSendComments`](passages/useSendComments.ts.md#interface-useSendComments) | function | ×3 | ×3 | `prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message. | `src/frontend/components/content/passages/useSendComments.ts:10-31` |
| [`AskCard`](passages/PassageCards.tsx.md#interface-AskCard) | function | ×2 | ×2 | Asks and shows the answer in place; another question may follow, the card stays until it is closed. | `src/frontend/components/content/passages/PassageCards.tsx:60-98` |
| [`SelectedPassage`](passages/Passages.tsx.md#interface-SelectedPassage) | interface | ×2 | ×3 |  | `src/frontend/components/content/passages/Passages.tsx:31` |
| [`passageText`](passages/passageText.ts.md#interface-passageText) | function | ×2 | ×2 | The text of `range`, the current selection, when it lies in `container`; a triple click's range may end at the start of… | `src/frontend/components/content/passages/passageText.ts:21-30` |
| [`useComments`](passages/commentStore.ts.md#interface-useComments) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:128-130` |
| [`LineRange`](passages/passage.ts.md#interface-LineRange) | interface | ×1 | ×1 | 1-based and inclusive. | `src/frontend/components/content/passages/passage.ts:27` |
| [`PassageActions`](passages/PassageActions.tsx.md#interface-PassageActions) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/PassageActions.tsx:20-34` |
| [`PassageAnchor`](passages/passage.ts.md#interface-PassageAnchor) | interface | ×1 | ×1 | Where a quote lies in a text, with what is needed to find it once that text changed. | `src/frontend/components/content/passages/passage.ts:17-24` |
| [`PassageComment`](passages/passage.ts.md#interface-PassageComment) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:29-44` |
| [`PassageDocument`](passages/passage.ts.md#interface-PassageDocument) | interface | ×1 | ×1 | What a comment is about, e.g. one file, one answer, one plan. | `src/frontend/components/content/passages/passage.ts:7-14` |
| [`PassageScopes`](passages/usePassageMarks.ts.md#interface-PassageScopes) | re-export | ×1 | ×1 | from src/frontend/components/content/passages/usePassageMarks.ts | `src/frontend/components/content/passages/Passages.tsx:20` |
| [`PassageScopes`](passages/usePassageMarks.ts.md#interface-PassageScopes) | interface | ×1 | ×1 | The parts of a container whose text is kept apart, e.g. the pages of a PDF, of which only some are drawn. | `src/frontend/components/content/passages/usePassageMarks.ts:40-44` |
| [`SourcePlace`](passages/sourceLines.ts.md#interface-SourcePlace) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/sourceLines.ts:8` |
| [`anchorOfLines`](passages/passage.ts.md#interface-anchorOfLines) | function | ×1 | ×1 | The whole lines `start` to `end` of `text`, null when it has none such or they are blank: nothing would find them again. | `src/frontend/components/content/passages/passage.ts:100-107` |
| [`clearComments`](passages/commentStore.ts.md#interface-clearComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:81-83` |
| [`elementOf`](passages/passageText.ts.md#interface-elementOf) | constant | ×1 | ×1 |  | `src/frontend/components/content/passages/passageText.ts:5` |
| [`holdsWordsOf`](passages/passage.ts.md#interface-holdsWordsOf) | function | ×1 | ×1 | Whether `source` can be what `shown` was made from: it holds the first, the last and most of the shown words. False… | `src/frontend/components/content/passages/passage.ts:115-120` |
| [`linesOf`](passages/passage.ts.md#interface-linesOf) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:122-126` |
| [`locate`](passages/passage.ts.md#interface-locate) | function | ×1 | ×1 | Where `text` holds the passage now, null when it is gone or no single place fits best. `currentHash`: the text's, for a… | `src/frontend/components/content/passages/passage.ts:81-97` |
| [`moveComments`](passages/commentStore.ts.md#interface-moveComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:85-90` |
| [`relocateComments`](passages/commentStore.ts.md#interface-relocateComments) | function | ×1 | ×2 | Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path. | `src/frontend/components/content/passages/commentStore.ts:109-121` |
| [`restoreComments`](passages/commentStore.ts.md#interface-restoreComments) | function | ×1 | ×3 | Puts `comments` back before those written since; one that is there again already is not doubled. | `src/frontend/components/content/passages/commentStore.ts:75-79` |
| [`rowAndColumn`](passages/sourceLines.ts.md#interface-rowAndColumn) | function | ×1 | ×2 | A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column. | `src/frontend/components/content/passages/sourceLines.ts:11-14` |
| [`shownText`](passages/shownText.ts.md#interface-shownText) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/shownText.ts:9-22` |
| [`sourcePlaceOf`](passages/sourceLines.ts.md#interface-sourcePlaceOf) | function | ×1 | ×1 | Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it. | `src/frontend/components/content/passages/sourceLines.ts:37-55` |
| [`takeComments`](passages/commentStore.ts.md#interface-takeComments) | function | ×1 | ×1 | Takes every comment of `recipient`; `restore` puts them back before those written since. | `src/frontend/components/content/passages/commentStore.ts:68-72` |
| [`updateComment`](passages/commentStore.ts.md#interface-updateComment) | function | ×1 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:53-55` |
| [`wholeWords`](passages/shownText.ts.md#interface-wholeWords) | function | ×1 | ×1 | `range` with the words it begins and ends in taken whole. | `src/frontend/components/content/passages/shownText.ts:62-69` |

**`AskProps`** · `src/frontend/components/content/passages/Passages.tsx:34` · interface · ×6 files · ×7 uses

```tsx
export interface AskProps
```

What an ask surface draws at the passage, `AskCard` with its own way to an answer.

**`Passages`** · `src/frontend/components/content/passages/Passages.tsx:68-183` · function · ×6 files · ×6 uses

```tsx
export function Passages({ root, recipient, read, documentKey, isPartial = false, scopes, onAdded, linesAt, canComment = true, isShown = true, renderAsk, onPoint }: PassagesProps)
```

**`CommentTray`** · `src/frontend/components/content/passages/CommentTray.tsx:15-53` · function · ×4 files · ×4 uses

```tsx
export function CommentTray({ recipient, onSend, isSending = false, className }: {
  recipient: string
  /** Absent above a composer, whose next message takes them along. */
  onSend?: () => void
  isSending?: boolean
  className?: string
})
```

**`commentsFor`** · `src/frontend/components/content/passages/commentStore.ts:32-39` · function · ×4 files · ×5 uses

```ts
export function commentsFor(recipient: string): readonly PassageComment[]
```

**`ReadPassage`** · `src/frontend/components/content/passages/Passages.tsx:23-29` · interface · ×3 files · ×3 uses

```tsx
export interface ReadPassage
```

What a surface knows about a selected range.

**`commentsMessage`** · `src/frontend/components/content/passages/passage.ts:162-169` · function · ×3 files · ×3 uses

```ts
export function commentsMessage(comments: readonly PassageComment[]): string
```

`comments` as one message to an agent.

It never starts with a note: one starting with `/` or `!` would run as a command.

**`useSendComments`** · `src/frontend/components/content/passages/useSendComments.ts:10-31` · function · ×3 files · ×3 uses

```ts
export function useSendComments(recipient: string, { prepare, submit, onError }: {
  prepare?: () => Promise<void>
  submit: (message: string) => Promise<boolean>
  onError: (message: string | null) => void
})
```

`prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message.

**`AskCard`** · `src/frontend/components/content/passages/PassageCards.tsx:60-98` · function · ×2 files · ×2 uses

```tsx
export function AskCard({ answer: { answer, isStreaming, error, ask, stop }, onClose, ...card }: CardProps & { answer: PassageAnswer })
```

Asks and shows the answer in place; another question may follow, the card stays until it is closed.

**`SelectedPassage`** · `src/frontend/components/content/passages/Passages.tsx:31` · interface · ×2 files · ×3 uses

```tsx
export interface SelectedPassage extends ReadPassage
```

**`passageText`** · `src/frontend/components/content/passages/passageText.ts:21-30` · function · ×2 files · ×2 uses

```ts
export function passageText(range: Range, container: HTMLElement): string | null
```

The text of `range`, the current selection, when it lies in `container`; a triple click's range may end at the start of whatever follows it.

**`useComments`** · `src/frontend/components/content/passages/commentStore.ts:128-130` · function · ×2 files · ×2 uses

```ts
export function useComments(recipient: string): readonly PassageComment[]
```

**`LineRange`** · `src/frontend/components/content/passages/passage.ts:27` · interface · ×1 files · ×1 uses

```ts
export interface LineRange
```

1-based and inclusive.

**`PassageActions`** · `src/frontend/components/content/passages/PassageActions.tsx:20-34` · function · ×1 files · ×1 uses

```tsx
export function PassageActions({ bounds, onAsk, onComment }: { bounds: DOMRect; onAsk?: () => void; onComment?: () => void })
```

**`PassageAnchor`** · `src/frontend/components/content/passages/passage.ts:17-24` · interface · ×1 files · ×1 uses

```ts
export interface PassageAnchor
```

Where a quote lies in a text, with what is needed to find it once that text changed.

**`PassageComment`** · `src/frontend/components/content/passages/passage.ts:29-44` · interface · ×1 files · ×1 uses

```ts
export interface PassageComment
```

**`PassageDocument`** · `src/frontend/components/content/passages/passage.ts:7-14` · interface · ×1 files · ×1 uses

```ts
export interface PassageDocument
```

What a comment is about, e.g. one file, one answer, one plan.

**`PassageScopes`** · `src/frontend/components/content/passages/Passages.tsx:20` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/components/content/passages/usePassageMarks.ts`](passages/usePassageMarks.ts.md#interface-PassageScopes)

**`PassageScopes`** · `src/frontend/components/content/passages/usePassageMarks.ts:40-44` · interface · ×1 files · ×1 uses

```ts
export interface PassageScopes
```

The parts of a container whose text is kept apart, e.g. the pages of a PDF, of which only some are drawn.

**`SourcePlace`** · `src/frontend/components/content/passages/sourceLines.ts:8` · interface · ×1 files · ×1 uses

```ts
export interface SourcePlace extends LineRange
```

**`anchorOfLines`** · `src/frontend/components/content/passages/passage.ts:100-107` · function · ×1 files · ×1 uses

```ts
export function anchorOfLines(text: string, { start, end }: LineRange): PassageAnchor | null
```

The whole lines `start` to `end` of `text`, null when it has none such or they are blank: nothing would find them again.

**`clearComments`** · `src/frontend/components/content/passages/commentStore.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function clearComments(recipient: string)
```

**`elementOf`** · `src/frontend/components/content/passages/passageText.ts:5` · constant · ×1 files · ×1 uses

```ts
export const elementOf
```

**`holdsWordsOf`** · `src/frontend/components/content/passages/passage.ts:115-120` · function · ×1 files · ×1 uses

```ts
export function holdsWordsOf(source: string, shown: string): boolean
```

Whether `source` can be what `shown` was made from: it holds the first, the last and most of the shown words. False with too few words to tell by.

**`linesOf`** · `src/frontend/components/content/passages/passage.ts:122-126` · function · ×1 files · ×1 uses

```ts
export function linesOf(text: string, from: number, to: number): LineRange
```

**`locate`** · `src/frontend/components/content/passages/passage.ts:81-97` · function · ×1 files · ×1 uses

```ts
export function locate(text: string, { quote, before, after, at, hash }: PassageAnchor, currentHash = textHash(text)): number | null
```

Where `text` holds the passage now, null when it is gone or no single place fits best. `currentHash`: the text's, for a caller that looks for many.

**`moveComments`** · `src/frontend/components/content/passages/commentStore.ts:85-90` · function · ×1 files · ×1 uses

```ts
export function moveComments(from: string, to: string)
```

**`relocateComments`** · `src/frontend/components/content/passages/commentStore.ts:109-121` · function · ×1 files · ×2 uses

```ts
export function relocateComments(relocated: (path: string) => string)
```

Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path.

**`restoreComments`** · `src/frontend/components/content/passages/commentStore.ts:75-79` · function · ×1 files · ×3 uses

```ts
export function restoreComments(recipient: string, comments: readonly PassageComment[])
```

Puts `comments` back before those written since; one that is there again already is not doubled.

**`rowAndColumn`** · `src/frontend/components/content/passages/sourceLines.ts:11-14` · function · ×1 files · ×2 uses

```ts
export function rowAndColumn(text: string, offset: number): [number, number]
```

A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column.

**`shownText`** · `src/frontend/components/content/passages/shownText.ts:9-22` · function · ×1 files · ×1 uses

```ts
export function shownText(root: HTMLElement): ShownText
```

**`sourcePlaceOf`** · `src/frontend/components/content/passages/sourceLines.ts:37-55` · function · ×1 files · ×1 uses

```ts
export function sourcePlaceOf(markdownRoot: HTMLElement, source: string, range: Range): SourcePlace | null
```

Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it.

**`takeComments`** · `src/frontend/components/content/passages/commentStore.ts:68-72` · function · ×1 files · ×1 uses

```ts
export function takeComments(recipient: string): { comments: readonly PassageComment[]; restore: () => void }
```

Takes every comment of `recipient`; `restore` puts them back before those written since.

**`updateComment`** · `src/frontend/components/content/passages/commentStore.ts:53-55` · function · ×1 files · ×2 uses

```ts
export function updateComment(recipient: string, id: string, change: Partial<Omit<PassageComment, "id">>)
```

**`wholeWords`** · `src/frontend/components/content/passages/shownText.ts:62-69` · function · ×1 files · ×1 uses

```ts
export function wholeWords(range: Range): Range
```

`range` with the words it begins and ends in taken whole.
