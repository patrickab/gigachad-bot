# `src/frontend/components/content/passages/commentStore.ts`

Keeps the comments on selected passages that wait to be sent, per recipient, across reloads and browser tabs.

Consumes:
- The shared store for unsent drafts, which keeps a value per key in browser storage and tells subscribers of changes, also from other browser tabs
- The list of stored keys under a prefix, to find every recipient

Provides:
- Adding, changing, removing and moving comments of a recipient
- Taking all comments for a message with a way to put them back
- Comments follow renamed files
- Every browser tab sees the same waiting comments

State:
- One localStorage entry per recipient with comments; a value the browser refuses stays in this tab's memory

Facts:
- Sent comments are removed only if their note is unchanged since sending
- Following renamed files lists recipients from storage keys, so comments of recipients not yet read are found
- A composer takes the comments out with its message and restores them on failure, while a comment bar removes them only once the agent has them, so closing the page loses none

## Directory

- [`src/frontend/components/content/passages/`](../passages.md)

## Imports

- [`src/frontend/components/content/passages/passage.ts`](passage.ts.md)
- [`src/frontend/lib/draftStore.ts`](../../../lib/draftStore.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/components/content/passages/CommentTray.tsx`](CommentTray.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](Passages.tsx.md)
- [`src/frontend/components/content/passages/useSendComments.ts`](useSendComments.ts.md)
- [`src/frontend/features/conversation/composer/ChatInput.tsx`](../../../features/conversation/composer/ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../../../features/conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/latex/LatexComments.tsx`](../../../features/latex/LatexComments.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commentsFor`](#interface-commentsFor) | constant | ×4 | ×5 |  | `src/frontend/components/content/passages/commentStore.ts:36` |
| [`useComments`](#interface-useComments) | function | ×4 | ×4 |  | `src/frontend/components/content/passages/commentStore.ts:102-104` |
| [`removeComment`](#interface-removeComment) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:49-51` |
| [`updateComment`](#interface-updateComment) | function | ×2 | ×5 |  | `src/frontend/components/content/passages/commentStore.ts:45-47` |
| [`addComment`](#interface-addComment) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:39-43` |
| [`clearComments`](#interface-clearComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:73-75` |
| [`moveComments`](#interface-moveComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:77-82` |
| [`relocateComments`](#interface-relocateComments) | function | ×1 | ×2 | Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path. | `src/frontend/components/content/passages/commentStore.ts:87-100` |
| [`removeSentComments`](#interface-removeSentComments) | function | ×1 | ×1 | Takes `sent` out once the agent has them; a note rewritten meanwhile stays, the agent has not seen it. | `src/frontend/components/content/passages/commentStore.ts:54-57` |
| [`takeComments`](#interface-takeComments) | function | ×1 | ×1 | Takes every comment of `recipient`; `restore` puts them back before those written since. | `src/frontend/components/content/passages/commentStore.ts:60-64` |
| [`restoreComments`](#interface-restoreComments) | function | ×0 | ×0 | Puts `comments` back before those written since; one that is there again already is not doubled. | `src/frontend/components/content/passages/commentStore.ts:67-71` |

<a id="interface-commentsFor"></a>

**`commentsFor`** · `src/frontend/components/content/passages/commentStore.ts:36` · constant · ×4 files · ×5 uses

```ts
export const commentsFor
```

<a id="interface-useComments"></a>

**`useComments`** · `src/frontend/components/content/passages/commentStore.ts:102-104` · function · ×4 files · ×4 uses

```ts
export function useComments(recipient: string): readonly PassageComment[]
```

<a id="interface-removeComment"></a>

**`removeComment`** · `src/frontend/components/content/passages/commentStore.ts:49-51` · function · ×2 files · ×2 uses

```ts
export function removeComment(recipient: string, id: string)
```

<a id="interface-updateComment"></a>

**`updateComment`** · `src/frontend/components/content/passages/commentStore.ts:45-47` · function · ×2 files · ×5 uses

```ts
export function updateComment(recipient: string, id: string, change: Partial<Omit<PassageComment, "id">>)
```

<a id="interface-addComment"></a>

**`addComment`** · `src/frontend/components/content/passages/commentStore.ts:39-43` · function · ×1 files · ×1 uses

```ts
export function addComment(recipient: string, comment: Omit<PassageComment, "id">): string
```

<a id="interface-clearComments"></a>

**`clearComments`** · `src/frontend/components/content/passages/commentStore.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function clearComments(recipient: string)
```

<a id="interface-moveComments"></a>

**`moveComments`** · `src/frontend/components/content/passages/commentStore.ts:77-82` · function · ×1 files · ×1 uses

```ts
export function moveComments(from: string, to: string)
```

<a id="interface-relocateComments"></a>

**`relocateComments`** · `src/frontend/components/content/passages/commentStore.ts:87-100` · function · ×1 files · ×2 uses

```ts
export function relocateComments(relocated: (path: string) => string)
```

Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path.

<a id="interface-removeSentComments"></a>

**`removeSentComments`** · `src/frontend/components/content/passages/commentStore.ts:54-57` · function · ×1 files · ×1 uses

```ts
export function removeSentComments(recipient: string, sent: readonly PassageComment[])
```

Takes `sent` out once the agent has them; a note rewritten meanwhile stays, the agent has not seen it.

<a id="interface-takeComments"></a>

**`takeComments`** · `src/frontend/components/content/passages/commentStore.ts:60-64` · function · ×1 files · ×1 uses

```ts
export function takeComments(recipient: string): { comments: readonly PassageComment[]; restore: () => void }
```

Takes every comment of `recipient`; `restore` puts them back before those written since.

<a id="interface-restoreComments"></a>

**`restoreComments`** · `src/frontend/components/content/passages/commentStore.ts:67-71` · function · ×0 files · ×0 uses

```ts
export function restoreComments(recipient: string, comments: readonly PassageComment[])
```

Puts `comments` back before those written since; one that is there again already is not doubled.
