# `src/frontend/components/content/passages/passage.ts`

Defines a commented passage: how it is anchored, found again in a changed text and worded for an agent.

Provides:
- The comment and anchor types
- Finding a quote again by its surroundings, with no result when it is gone or two places fit equally
- One message for several comments, grouped by document in reading order

Invariants:
- The message never starts with a note: one starting with `/` or `!` would run as a command

Facts:
- An unchanged text is recognised by a fingerprint, which is no secure hash, and the stored offset is used
- Long quotes are shortened only when the agent can read the document, the lines are known and the text is unchanged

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
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LineRange`](#interface-LineRange) | interface | ×3 | ×4 | 1-based and inclusive. | `src/frontend/components/content/passages/passage.ts:22` |
| [`PassageComment`](#interface-PassageComment) | interface | ×3 | ×17 |  | `src/frontend/components/content/passages/passage.ts:24-39` |
| [`commentsMessage`](#interface-commentsMessage) | function | ×3 | ×3 | `comments` as one message to an agent: each document named once, then its comments in reading order. | `src/frontend/components/content/passages/passage.ts:151-159` |
| [`PassageAnchor`](#interface-PassageAnchor) | interface | ×2 | ×2 |  | `src/frontend/components/content/passages/passage.ts:12-19` |
| [`PassageDocument`](#interface-PassageDocument) | interface | ×2 | ×2 |  | `src/frontend/components/content/passages/passage.ts:3-10` |
| [`linesOf`](#interface-linesOf) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/passage.ts:115-119` |
| [`locate`](#interface-locate) | function | ×2 | ×2 | Where `text`, whose hash is `currentHash`, holds the passage now, null when it is gone or no single place fits best. | `src/frontend/components/content/passages/passage.ts:75-91` |
| [`anchorAt`](#interface-anchorAt) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:52-60` |
| [`anchorOfLines`](#interface-anchorOfLines) | function | ×1 | ×1 | The whole lines `start` to `end` of `text`, null when it has none such or they are blank. | `src/frontend/components/content/passages/passage.ts:94-101` |
| [`holdsWordsOf`](#interface-holdsWordsOf) | function | ×1 | ×1 | Whether `source` can be what `shown` was made from, judged by the words they share. False with too few words to tell by. | `src/frontend/components/content/passages/passage.ts:108-113` |
| [`textHash`](#interface-textHash) | function | ×1 | ×1 | A short fingerprint that tells whether a text changed, no secure hash. | `src/frontend/components/content/passages/passage.ts:46-50` |

<a id="interface-LineRange"></a>

**`LineRange`** · `src/frontend/components/content/passages/passage.ts:22` · interface · ×3 files · ×4 uses

```ts
export interface LineRange
```

1-based and inclusive.

<a id="interface-PassageComment"></a>

**`PassageComment`** · `src/frontend/components/content/passages/passage.ts:24-39` · interface · ×3 files · ×17 uses

```ts
export interface PassageComment
```

<a id="interface-commentsMessage"></a>

**`commentsMessage`** · `src/frontend/components/content/passages/passage.ts:151-159` · function · ×3 files · ×3 uses

```ts
export function commentsMessage(comments: readonly PassageComment[]): string
```

`comments` as one message to an agent: each document named once, then its comments in reading order.

<a id="interface-PassageAnchor"></a>

**`PassageAnchor`** · `src/frontend/components/content/passages/passage.ts:12-19` · interface · ×2 files · ×2 uses

```ts
export interface PassageAnchor
```

<a id="interface-PassageDocument"></a>

**`PassageDocument`** · `src/frontend/components/content/passages/passage.ts:3-10` · interface · ×2 files · ×2 uses

```ts
export interface PassageDocument
```

<a id="interface-linesOf"></a>

**`linesOf`** · `src/frontend/components/content/passages/passage.ts:115-119` · function · ×2 files · ×2 uses

```ts
export function linesOf(text: string, from: number, to: number): LineRange
```

<a id="interface-locate"></a>

**`locate`** · `src/frontend/components/content/passages/passage.ts:75-91` · function · ×2 files · ×2 uses

```ts
export function locate(text: string, { quote, before, after, at, hash }: PassageAnchor, currentHash = textHash(text)): number | null
```

Where `text`, whose hash is `currentHash`, holds the passage now, null when it is gone or no single place fits best.

<a id="interface-anchorAt"></a>

**`anchorAt`** · `src/frontend/components/content/passages/passage.ts:52-60` · function · ×1 files · ×1 uses

```ts
export function anchorAt(text: string, from: number, to: number): PassageAnchor
```

<a id="interface-anchorOfLines"></a>

**`anchorOfLines`** · `src/frontend/components/content/passages/passage.ts:94-101` · function · ×1 files · ×1 uses

```ts
export function anchorOfLines(text: string, { start, end }: LineRange): PassageAnchor | null
```

The whole lines `start` to `end` of `text`, null when it has none such or they are blank.

<a id="interface-holdsWordsOf"></a>

**`holdsWordsOf`** · `src/frontend/components/content/passages/passage.ts:108-113` · function · ×1 files · ×1 uses

```ts
export function holdsWordsOf(source: string, shown: string): boolean
```

Whether `source` can be what `shown` was made from, judged by the words they share. False with too few words to tell by.

<a id="interface-textHash"></a>

**`textHash`** · `src/frontend/components/content/passages/passage.ts:46-50` · function · ×1 files · ×1 uses

```ts
export function textHash(text: string): string
```

A short fingerprint that tells whether a text changed, no secure hash.
