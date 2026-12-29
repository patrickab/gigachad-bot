# `src/frontend/components/content/passages`

Lets users ask about or comment on text selected in shown content, and sends the comments to an agent.

A passage is a piece of text the user selected in content the app shows, such as a chat, a PDF, a diff or a document. This directory gives those surfaces one shared way to ask about a passage or to collect comments on passages for a recipient, the one a set of comments is meant for. A surface names its content root, the recipient and how to read a selection.

`Passages.tsx` then puts Ask and Comment buttons at a selection, shows a question's answer streaming in a card at the passage and highlights commented passages. Comments wait in a store that is mirrored to the browser's local storage, so they survive a reload. Each comment remembers its passage by the quoted text and what surrounds it, so it can be found again after the text changed, unless the surface shows only part of the document or gives no document key. Sending turns a recipient's waiting comments into one message: a message box takes them out with its message and puts them back if that fails, while the comment bar removes them only once the agent has them.

## Where to change

- Change the text an agent receives for a set of comments: `src/frontend/components/content/passages/passage.ts`
- Change how a commented passage is found again in a changed text: `src/frontend/components/content/passages/passage.ts`
- Change when waiting comments are removed or put back on sending: `src/frontend/components/content/passages/commentStore.ts`, `src/frontend/components/content/passages/useSendComments.ts`

## Parent

- [`src/frontend/components/content/`](../content.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`CommentTray.tsx`](passages/CommentTray.tsx.md)       | Bar of the comments waiting to be sent to one recipient, with their list and a Send button. |
| [`PassageActions.tsx`](passages/PassageActions.tsx.md) | The Ask and Comment buttons shown next to selected text. |
| [`PassageCards.tsx`](passages/PassageCards.tsx.md)     | Floating cards at selected text: one to write a comment, one to ask about it and read the streamed answer. |
| [`Passages.tsx`](passages/Passages.tsx.md)             | Lets a user ask about or comment on text selected in rendered content, on any surface. |
| [`commentStore.ts`](passages/commentStore.ts.md)       | Keeps the comments on selected passages that wait to be sent, per recipient, across reloads. |
| [`passage.ts`](passages/passage.ts.md)                 | Defines a commented passage: how it is anchored, found again in a changed text and worded for an agent. |
| [`passageText.ts`](passages/passageText.ts.md)         | Gives the selected passage of rendered markdown as markdown for an agent to read. |
| [`shownText.ts`](passages/shownText.ts.md)             | Reads the text a container shows and converts between text offsets and selections in the page. |
| [`sourceLines.ts`](passages/sourceLines.ts.md)         | Finds where the markdown source holds a passage selected in the rendered view. |
| [`usePassageMarks.ts`](passages/usePassageMarks.ts.md) | Highlights commented passages in a view and finds them again when its content changes. |
| [`useSendComments.ts`](passages/useSendComments.ts.md) | Sends all waiting comments of one recipient to the agent as a single message. |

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
- [`src/frontend/components/content/markdown/`](markdown.md)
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
| [`Passages`](passages/Passages.tsx.md#interface-Passages) | function | ×6 | ×6 |  | `src/frontend/components/content/passages/Passages.tsx:62-178` |
| [`AskProps`](passages/Passages.tsx.md#interface-AskProps) | interface | ×5 | ×6 |  | `src/frontend/components/content/passages/Passages.tsx:30` |
| [`CommentTray`](passages/CommentTray.tsx.md#interface-CommentTray) | function | ×4 | ×4 |  | `src/frontend/components/content/passages/CommentTray.tsx:15-53` |
| [`ReadPassage`](passages/Passages.tsx.md#interface-ReadPassage) | interface | ×3 | ×3 | What a surface knows about a selected range. | `src/frontend/components/content/passages/Passages.tsx:20-26` |
| [`commentsFor`](passages/commentStore.ts.md#interface-commentsFor) | function | ×3 | ×4 |  | `src/frontend/components/content/passages/commentStore.ts:29-36` |
| [`elementOf`](passages/shownText.ts.md#interface-elementOf) | constant | ×3 | ×5 | `node` itself, or the element around a text. | `src/frontend/components/content/passages/shownText.ts:7` |
| [`useSendComments`](passages/useSendComments.ts.md#interface-useSendComments) | function | ×3 | ×3 | `prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message. | `src/frontend/components/content/passages/useSendComments.ts:10-31` |
| [`AskCard`](passages/PassageCards.tsx.md#interface-AskCard) | function | ×2 | ×2 | Asks and shows the answer in place; another question may follow, the card stays until it is closed. | `src/frontend/components/content/passages/PassageCards.tsx:59-97` |
| [`SelectedPassage`](passages/Passages.tsx.md#interface-SelectedPassage) | interface | ×2 | ×3 |  | `src/frontend/components/content/passages/Passages.tsx:28` |
| [`commentsMessage`](passages/passage.ts.md#interface-commentsMessage) | function | ×2 | ×2 | `comments` as one message to an agent: each document named once, then its comments in reading order. | `src/frontend/components/content/passages/passage.ts:151-159` |
| [`passageText`](passages/passageText.ts.md#interface-passageText) | function | ×2 | ×2 | The Markdown of `range`, the current selection, null when it reaches out of `container`. | `src/frontend/components/content/passages/passageText.ts:20-30` |
| [`useComments`](passages/commentStore.ts.md#interface-useComments) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:124-126` |
| [`LineRange`](passages/passage.ts.md#interface-LineRange) | interface | ×1 | ×1 | 1-based and inclusive. | `src/frontend/components/content/passages/passage.ts:22` |
| [`PassageActions`](passages/PassageActions.tsx.md#interface-PassageActions) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/PassageActions.tsx:20-34` |
| [`PassageAnchor`](passages/passage.ts.md#interface-PassageAnchor) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:12-19` |
| [`PassageDocument`](passages/passage.ts.md#interface-PassageDocument) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:3-10` |
| [`PassageScopes`](passages/usePassageMarks.ts.md#interface-PassageScopes) | re-export | ×1 | ×1 | from src/frontend/components/content/passages/usePassageMarks.ts | `src/frontend/components/content/passages/Passages.tsx:17` |
| [`PassageScopes`](passages/usePassageMarks.ts.md#interface-PassageScopes) | interface | ×1 | ×1 | The parts of a container whose text is kept apart, e.g. the pages of a PDF, of which only some are drawn. | `src/frontend/components/content/passages/usePassageMarks.ts:38-42` |
| [`SourcePlace`](passages/sourceLines.ts.md#interface-SourcePlace) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/sourceLines.ts:6` |
| [`anchorOfLines`](passages/passage.ts.md#interface-anchorOfLines) | function | ×1 | ×1 | The whole lines `start` to `end` of `text`, null when it has none such or they are blank. | `src/frontend/components/content/passages/passage.ts:94-101` |
| [`clearComments`](passages/commentStore.ts.md#interface-clearComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:78-80` |
| [`holdsWordsOf`](passages/passage.ts.md#interface-holdsWordsOf) | function | ×1 | ×1 | Whether `source` can be what `shown` was made from, judged by the words they share. False with too few words to tell by. | `src/frontend/components/content/passages/passage.ts:108-113` |
| [`linesOf`](passages/passage.ts.md#interface-linesOf) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:115-119` |
| [`locate`](passages/passage.ts.md#interface-locate) | function | ×1 | ×1 | Where `text`, whose hash is `currentHash`, holds the passage now, null when it is gone or no single place fits best. | `src/frontend/components/content/passages/passage.ts:75-91` |
| [`moveComments`](passages/commentStore.ts.md#interface-moveComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:82-87` |
| [`relocateComments`](passages/commentStore.ts.md#interface-relocateComments) | function | ×1 | ×2 | Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path. | `src/frontend/components/content/passages/commentStore.ts:105-117` |
| [`rowAndColumn`](passages/sourceLines.ts.md#interface-rowAndColumn) | function | ×1 | ×2 | A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column. | `src/frontend/components/content/passages/sourceLines.ts:9-12` |
| [`shownText`](passages/shownText.ts.md#interface-shownText) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/shownText.ts:12-25` |
| [`sourcePlaceOf`](passages/sourceLines.ts.md#interface-sourcePlaceOf) | function | ×1 | ×1 | Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it. A passage not found… | `src/frontend/components/content/passages/sourceLines.ts:38-56` |
| [`takeComments`](passages/commentStore.ts.md#interface-takeComments) | function | ×1 | ×1 | Takes every comment of `recipient`; `restore` puts them back before those written since. | `src/frontend/components/content/passages/commentStore.ts:65-69` |
| [`updateComment`](passages/commentStore.ts.md#interface-updateComment) | function | ×1 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:50-52` |
| [`wholeWords`](passages/shownText.ts.md#interface-wholeWords) | function | ×1 | ×1 | `range` with the words it begins and ends in taken whole. | `src/frontend/components/content/passages/shownText.ts:65-72` |

**`Passages`** · `src/frontend/components/content/passages/Passages.tsx:62-178` · function · ×6 files · ×6 uses

```tsx
export function Passages({ root, recipient, read, documentKey, isPartial = false, scopes, onAdded, linesAt, canComment = true, isShown = true, renderAsk, onPoint }: PassagesProps)
```

**`AskProps`** · `src/frontend/components/content/passages/Passages.tsx:30` · interface · ×5 files · ×6 uses

```tsx
export interface AskProps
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

**`ReadPassage`** · `src/frontend/components/content/passages/Passages.tsx:20-26` · interface · ×3 files · ×3 uses

```tsx
export interface ReadPassage
```

What a surface knows about a selected range.

**`commentsFor`** · `src/frontend/components/content/passages/commentStore.ts:29-36` · function · ×3 files · ×4 uses

```ts
export function commentsFor(recipient: string): readonly PassageComment[]
```

**`elementOf`** · `src/frontend/components/content/passages/shownText.ts:7` · constant · ×3 files · ×5 uses

```ts
export const elementOf
```

`node` itself, or the element around a text.

**`useSendComments`** · `src/frontend/components/content/passages/useSendComments.ts:10-31` · function · ×3 files · ×3 uses

```ts
export function useSendComments(recipient: string, { prepare, submit, onError }: {
  prepare?: () => Promise<void>
  submit: (message: string) => Promise<boolean>
  onError: (message: string | null) => void
})
```

`prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message.

**`AskCard`** · `src/frontend/components/content/passages/PassageCards.tsx:59-97` · function · ×2 files · ×2 uses

```tsx
export function AskCard({ answer: { answer, isStreaming, error, ask, stop }, onClose, ...card }: CardProps & { answer: PassageAnswer })
```

Asks and shows the answer in place; another question may follow, the card stays until it is closed.

**`SelectedPassage`** · `src/frontend/components/content/passages/Passages.tsx:28` · interface · ×2 files · ×3 uses

```tsx
export interface SelectedPassage extends ReadPassage
```

**`commentsMessage`** · `src/frontend/components/content/passages/passage.ts:151-159` · function · ×2 files · ×2 uses

```ts
export function commentsMessage(comments: readonly PassageComment[]): string
```

`comments` as one message to an agent: each document named once, then its comments in reading order.

**`passageText`** · `src/frontend/components/content/passages/passageText.ts:20-30` · function · ×2 files · ×2 uses

```ts
export function passageText(range: Range, container: HTMLElement): string | null
```

The Markdown of `range`, the current selection, null when it reaches out of `container`.

**`useComments`** · `src/frontend/components/content/passages/commentStore.ts:124-126` · function · ×2 files · ×2 uses

```ts
export function useComments(recipient: string): readonly PassageComment[]
```

**`LineRange`** · `src/frontend/components/content/passages/passage.ts:22` · interface · ×1 files · ×1 uses

```ts
export interface LineRange
```

1-based and inclusive.

**`PassageActions`** · `src/frontend/components/content/passages/PassageActions.tsx:20-34` · function · ×1 files · ×1 uses

```tsx
export function PassageActions({ bounds, onAsk, onComment }: { bounds: DOMRect; onAsk?: () => void; onComment?: () => void })
```

**`PassageAnchor`** · `src/frontend/components/content/passages/passage.ts:12-19` · interface · ×1 files · ×1 uses

```ts
export interface PassageAnchor
```

**`PassageDocument`** · `src/frontend/components/content/passages/passage.ts:3-10` · interface · ×1 files · ×1 uses

```ts
export interface PassageDocument
```

**`PassageScopes`** · `src/frontend/components/content/passages/Passages.tsx:17` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/components/content/passages/usePassageMarks.ts`](passages/usePassageMarks.ts.md#interface-PassageScopes)

**`PassageScopes`** · `src/frontend/components/content/passages/usePassageMarks.ts:38-42` · interface · ×1 files · ×1 uses

```ts
export interface PassageScopes
```

The parts of a container whose text is kept apart, e.g. the pages of a PDF, of which only some are drawn.

**`SourcePlace`** · `src/frontend/components/content/passages/sourceLines.ts:6` · interface · ×1 files · ×1 uses

```ts
export interface SourcePlace extends LineRange
```

**`anchorOfLines`** · `src/frontend/components/content/passages/passage.ts:94-101` · function · ×1 files · ×1 uses

```ts
export function anchorOfLines(text: string, { start, end }: LineRange): PassageAnchor | null
```

The whole lines `start` to `end` of `text`, null when it has none such or they are blank.

**`clearComments`** · `src/frontend/components/content/passages/commentStore.ts:78-80` · function · ×1 files · ×1 uses

```ts
export function clearComments(recipient: string)
```

**`holdsWordsOf`** · `src/frontend/components/content/passages/passage.ts:108-113` · function · ×1 files · ×1 uses

```ts
export function holdsWordsOf(source: string, shown: string): boolean
```

Whether `source` can be what `shown` was made from, judged by the words they share. False with too few words to tell by.

**`linesOf`** · `src/frontend/components/content/passages/passage.ts:115-119` · function · ×1 files · ×1 uses

```ts
export function linesOf(text: string, from: number, to: number): LineRange
```

**`locate`** · `src/frontend/components/content/passages/passage.ts:75-91` · function · ×1 files · ×1 uses

```ts
export function locate(text: string, { quote, before, after, at, hash }: PassageAnchor, currentHash = textHash(text)): number | null
```

Where `text`, whose hash is `currentHash`, holds the passage now, null when it is gone or no single place fits best.

**`moveComments`** · `src/frontend/components/content/passages/commentStore.ts:82-87` · function · ×1 files · ×1 uses

```ts
export function moveComments(from: string, to: string)
```

**`relocateComments`** · `src/frontend/components/content/passages/commentStore.ts:105-117` · function · ×1 files · ×2 uses

```ts
export function relocateComments(relocated: (path: string) => string)
```

Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path.

**`rowAndColumn`** · `src/frontend/components/content/passages/sourceLines.ts:9-12` · function · ×1 files · ×2 uses

```ts
export function rowAndColumn(text: string, offset: number): [number, number]
```

A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column.

**`shownText`** · `src/frontend/components/content/passages/shownText.ts:12-25` · function · ×1 files · ×1 uses

```ts
export function shownText(root: HTMLElement): ShownText
```

**`sourcePlaceOf`** · `src/frontend/components/content/passages/sourceLines.ts:38-56` · function · ×1 files · ×1 uses

```ts
export function sourcePlaceOf(markdownRoot: HTMLElement, source: string, range: Range): SourcePlace | null
```

Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it.
A passage not found inside its blocks (a formula, an entity) gets the place of the whole blocks.

**`takeComments`** · `src/frontend/components/content/passages/commentStore.ts:65-69` · function · ×1 files · ×1 uses

```ts
export function takeComments(recipient: string): { comments: readonly PassageComment[]; restore: () => void }
```

Takes every comment of `recipient`; `restore` puts them back before those written since.

**`updateComment`** · `src/frontend/components/content/passages/commentStore.ts:50-52` · function · ×1 files · ×2 uses

```ts
export function updateComment(recipient: string, id: string, change: Partial<Omit<PassageComment, "id">>)
```

**`wholeWords`** · `src/frontend/components/content/passages/shownText.ts:65-72` · function · ×1 files · ×1 uses

```ts
export function wholeWords(range: Range): Range
```

`range` with the words it begins and ends in taken whole.
