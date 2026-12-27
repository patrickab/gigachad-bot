# `src/frontend/components/content/passages/commentStore.ts`

Keeps the comments on selected passages that wait to be sent, per recipient, across reloads.

Consumes:
- Browser storage through the shared helper that falls back to memory

Provides:
- Adding, changing, removing and moving comments of a recipient
- Taking all comments for a message with a way to put them back
- Comments follow renamed files

State:
- A module map per recipient, mirrored to localStorage

Facts:
- Sent comments are removed only if their note is unchanged since sending
- Listing all recipients reads localStorage keys directly, so comments of recipients not yet read are found

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imports

- [`src/frontend/components/content/passages/passage.ts`](passage.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/components/content/passages/CommentTray.tsx`](CommentTray.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](Passages.tsx.md)
- [`src/frontend/components/content/passages/useSendComments.ts`](useSendComments.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../../../features/conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/latex/LatexComments.tsx`](../../../features/latex/LatexComments.tsx.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commentsFor`](#interface-commentsFor) | function | ×5 | ×7 |  | `src/frontend/components/content/passages/commentStore.ts:32-39` |
| [`useComments`](#interface-useComments) | function | ×4 | ×4 |  | `src/frontend/components/content/passages/commentStore.ts:128-130` |
| [`removeComment`](#interface-removeComment) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:57-59` |
| [`updateComment`](#interface-updateComment) | function | ×2 | ×5 |  | `src/frontend/components/content/passages/commentStore.ts:53-55` |
| [`addComment`](#interface-addComment) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:47-51` |
| [`clearComments`](#interface-clearComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:81-83` |
| [`moveComments`](#interface-moveComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:85-90` |
| [`relocateComments`](#interface-relocateComments) | function | ×1 | ×2 | Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path. | `src/frontend/components/content/passages/commentStore.ts:109-121` |
| [`removeSentComments`](#interface-removeSentComments) | function | ×1 | ×1 | Takes `sent` out once the agent has them; a note rewritten meanwhile stays, the agent has not seen it. | `src/frontend/components/content/passages/commentStore.ts:62-65` |
| [`restoreComments`](#interface-restoreComments) | function | ×1 | ×3 | Puts `comments` back before those written since; one that is there again already is not doubled. | `src/frontend/components/content/passages/commentStore.ts:75-79` |
| [`takeComments`](#interface-takeComments) | function | ×1 | ×1 | Takes every comment of `recipient`; `restore` puts them back before those written since. | `src/frontend/components/content/passages/commentStore.ts:68-72` |

<a id="interface-commentsFor"></a>

**`commentsFor`** · `src/frontend/components/content/passages/commentStore.ts:32-39` · function · ×5 files · ×7 uses

```ts
export function commentsFor(recipient: string): readonly PassageComment[]
```

<a id="interface-useComments"></a>

**`useComments`** · `src/frontend/components/content/passages/commentStore.ts:128-130` · function · ×4 files · ×4 uses

```ts
export function useComments(recipient: string): readonly PassageComment[]
```

<a id="interface-removeComment"></a>

**`removeComment`** · `src/frontend/components/content/passages/commentStore.ts:57-59` · function · ×2 files · ×2 uses

```ts
export function removeComment(recipient: string, id: string)
```

<a id="interface-updateComment"></a>

**`updateComment`** · `src/frontend/components/content/passages/commentStore.ts:53-55` · function · ×2 files · ×5 uses

```ts
export function updateComment(recipient: string, id: string, change: Partial<Omit<PassageComment, "id">>)
```

<a id="interface-addComment"></a>

**`addComment`** · `src/frontend/components/content/passages/commentStore.ts:47-51` · function · ×1 files · ×1 uses

```ts
export function addComment(recipient: string, comment: Omit<PassageComment, "id">): string
```

<a id="interface-clearComments"></a>

**`clearComments`** · `src/frontend/components/content/passages/commentStore.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function clearComments(recipient: string)
```

<a id="interface-moveComments"></a>

**`moveComments`** · `src/frontend/components/content/passages/commentStore.ts:85-90` · function · ×1 files · ×1 uses

```ts
export function moveComments(from: string, to: string)
```

<a id="interface-relocateComments"></a>

**`relocateComments`** · `src/frontend/components/content/passages/commentStore.ts:109-121` · function · ×1 files · ×2 uses

```ts
export function relocateComments(relocated: (path: string) => string)
```

Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path.

<a id="interface-removeSentComments"></a>

**`removeSentComments`** · `src/frontend/components/content/passages/commentStore.ts:62-65` · function · ×1 files · ×1 uses

```ts
export function removeSentComments(recipient: string, sent: readonly PassageComment[])
```

Takes `sent` out once the agent has them; a note rewritten meanwhile stays, the agent has not seen it.

<a id="interface-restoreComments"></a>

**`restoreComments`** · `src/frontend/components/content/passages/commentStore.ts:75-79` · function · ×1 files · ×3 uses

```ts
export function restoreComments(recipient: string, comments: readonly PassageComment[])
```

Puts `comments` back before those written since; one that is there again already is not doubled.

<a id="interface-takeComments"></a>

**`takeComments`** · `src/frontend/components/content/passages/commentStore.ts:68-72` · function · ×1 files · ×1 uses

```ts
export function takeComments(recipient: string): { comments: readonly PassageComment[]; restore: () => void }
```

Takes every comment of `recipient`; `restore` puts them back before those written since.
