# `src/frontend/components/content/passages/passage.ts`

A commented passage: how it is remembered, found again in a changed text, and told to an agent. Pure functions, no DOM.

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imported by

- [`src/frontend/components/content/passages/CommentTray.tsx`](CommentTray.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](Passages.tsx.md)
- [`src/frontend/components/content/passages/commentStore.ts`](commentStore.ts.md)
- [`src/frontend/components/content/passages/sourceLines.ts`](sourceLines.ts.md)
- [`src/frontend/components/content/passages/usePassageMarks.ts`](usePassageMarks.ts.md)
- [`src/frontend/components/content/passages/useSendComments.ts`](useSendComments.ts.md)
- [`src/frontend/components/content/pdf/pdfPassages.ts`](../pdf/pdfPassages.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../../../features/conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/latex/LatexComments.tsx`](../../../features/latex/LatexComments.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PassageComment`](#interface-PassageComment) | interface | ×4 | ×18 |  | `src/frontend/components/content/passages/passage.ts:29-44` |
| [`commentsMessage`](#interface-commentsMessage) | function | ×4 | ×4 | `comments` as one message to an agent. | `src/frontend/components/content/passages/passage.ts:162-169` |
| [`LineRange`](#interface-LineRange) | interface | ×3 | ×4 | 1-based and inclusive. | `src/frontend/components/content/passages/passage.ts:27` |
| [`PassageAnchor`](#interface-PassageAnchor) | interface | ×2 | ×2 | Where a quote lies in a text, with what is needed to find it once that text changed. | `src/frontend/components/content/passages/passage.ts:17-24` |
| [`PassageDocument`](#interface-PassageDocument) | interface | ×2 | ×2 | What a comment is about, e.g. one file, one answer, one plan. | `src/frontend/components/content/passages/passage.ts:7-14` |
| [`linesOf`](#interface-linesOf) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/passage.ts:122-126` |
| [`locate`](#interface-locate) | function | ×2 | ×2 | Where `text` holds the passage now, null when it is gone or no single place fits best. `currentHash`: the text's, for a… | `src/frontend/components/content/passages/passage.ts:81-97` |
| [`anchorAt`](#interface-anchorAt) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:58-66` |
| [`anchorOfLines`](#interface-anchorOfLines) | function | ×1 | ×1 | The whole lines `start` to `end` of `text`, null when it has none such or they are blank: nothing would find them again. | `src/frontend/components/content/passages/passage.ts:100-107` |
| [`holdsWordsOf`](#interface-holdsWordsOf) | function | ×1 | ×1 | Whether `source` can be what `shown` was made from: it holds the first, the last and most of the shown words. False… | `src/frontend/components/content/passages/passage.ts:115-120` |
| [`textHash`](#interface-textHash) | function | ×1 | ×1 | A short fingerprint (FNV-1a) with the length: tells whether a text changed, nothing more. | `src/frontend/components/content/passages/passage.ts:52-56` |

<a id="interface-PassageComment"></a>

**`PassageComment`** · `src/frontend/components/content/passages/passage.ts:29-44` · interface · ×4 files · ×18 uses

```ts
export interface PassageComment
```

<a id="interface-commentsMessage"></a>

**`commentsMessage`** · `src/frontend/components/content/passages/passage.ts:162-169` · function · ×4 files · ×4 uses

```ts
export function commentsMessage(comments: readonly PassageComment[]): string
```

`comments` as one message to an agent.

It never starts with a note: one starting with `/` or `!` would run as a command.

<a id="interface-LineRange"></a>

**`LineRange`** · `src/frontend/components/content/passages/passage.ts:27` · interface · ×3 files · ×4 uses

```ts
export interface LineRange
```

1-based and inclusive.

<a id="interface-PassageAnchor"></a>

**`PassageAnchor`** · `src/frontend/components/content/passages/passage.ts:17-24` · interface · ×2 files · ×2 uses

```ts
export interface PassageAnchor
```

Where a quote lies in a text, with what is needed to find it once that text changed.

<a id="interface-PassageDocument"></a>

**`PassageDocument`** · `src/frontend/components/content/passages/passage.ts:7-14` · interface · ×2 files · ×2 uses

```ts
export interface PassageDocument
```

What a comment is about, e.g. one file, one answer, one plan.

<a id="interface-linesOf"></a>

**`linesOf`** · `src/frontend/components/content/passages/passage.ts:122-126` · function · ×2 files · ×2 uses

```ts
export function linesOf(text: string, from: number, to: number): LineRange
```

<a id="interface-locate"></a>

**`locate`** · `src/frontend/components/content/passages/passage.ts:81-97` · function · ×2 files · ×2 uses

```ts
export function locate(text: string, { quote, before, after, at, hash }: PassageAnchor, currentHash = textHash(text)): number | null
```

Where `text` holds the passage now, null when it is gone or no single place fits best. `currentHash`: the text's, for a caller that looks for many.

<a id="interface-anchorAt"></a>

**`anchorAt`** · `src/frontend/components/content/passages/passage.ts:58-66` · function · ×1 files · ×1 uses

```ts
export function anchorAt(text: string, from: number, to: number): PassageAnchor
```

<a id="interface-anchorOfLines"></a>

**`anchorOfLines`** · `src/frontend/components/content/passages/passage.ts:100-107` · function · ×1 files · ×1 uses

```ts
export function anchorOfLines(text: string, { start, end }: LineRange): PassageAnchor | null
```

The whole lines `start` to `end` of `text`, null when it has none such or they are blank: nothing would find them again.

<a id="interface-holdsWordsOf"></a>

**`holdsWordsOf`** · `src/frontend/components/content/passages/passage.ts:115-120` · function · ×1 files · ×1 uses

```ts
export function holdsWordsOf(source: string, shown: string): boolean
```

Whether `source` can be what `shown` was made from: it holds the first, the last and most of the shown words. False with too few words to tell by.

<a id="interface-textHash"></a>

**`textHash`** · `src/frontend/components/content/passages/passage.ts:52-56` · function · ×1 files · ×1 uses

```ts
export function textHash(text: string): string
```

A short fingerprint (FNV-1a) with the length: tells whether a text changed, nothing more.
