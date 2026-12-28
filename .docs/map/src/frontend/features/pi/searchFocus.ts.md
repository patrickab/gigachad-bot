# `src/frontend/features/pi/searchFocus.ts`

Jumps a thread's transcript to a picked search hit, highlights the matches and steps to the next or previous one.

The session picker searches across threads and hands the picked hit over here; the opened thread view then scrolls to it and shows a hit bar. The search engine reports only a thread's first match, by message and position, while the rendered transcript marks only whole turns (a prompt with its answers), so this file finds the other matches itself and translates each into its turn.

Consumes:
- The picked hit of `GET /api/threads/search`: item id (null when the engine names no item), ordinal of the match inside that item's whole text, snippet
- The thread's loaded items, in which the matches to step over are found
- The turn marker `data-turn-key` that the conversation column puts on each turn

Provides:
- The thread view's `search` prop: what to reveal, the scroll container and the hit bar as header
- Enter and Shift+Enter step, Escape clears, while the tab is active and a search is set
- A hit whose match is not found in the rendered text scrolls to the start of its turn

Invariants:
- Turn keys come from `threadTurnKey`, which the transcript uses too
- Matches are looked for case-insensitive, non-overlapping, and in user and assistant text only
- A hit's ordinal counts the skill file a prompt opens with; the ordinal within a turn leaves those matches out, as the transcript folds the file away

State:
- One module-wide focus (thread, query, known hits, current index): only one thread shows a search at a time, and it is lost on reload

Facts:
- While a search is set and the thread has earlier items not loaded, they are loaded, as the hits are counted over the whole transcript
- A match in a skill file is neither counted nor stepped to
- Matches in link targets and math source are counted although they are not rendered, which can shift the later ordinals of their turn
- The keys act only from the page body or the transcript, never from a field, button or editable element
- Every change of the items recounts all matches over all loaded items

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/contexts/KeyScope.tsx`](../../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/useTextHighlights.ts`](../conversation/useTextHighlights.ts.md)
- [`src/frontend/features/pi/PiSearchBar.tsx`](PiSearchBar.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/threads/skillText.ts`](../threads/skillText.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSearchHit`](#interface-ThreadSearchHit) | interface | ×1 | ×3 | The `ordinal`-th match in the whole text of item `itemId`, the skill file it opens with included. | `src/frontend/features/pi/searchFocus.ts:19-23` |
| [`focusThreadSearchHit`](#interface-focusThreadSearchHit) | function | ×1 | ×1 | Shows `hit` in thread `threadId`; `listed` are the thread's known hits. | `src/frontend/features/pi/searchFocus.ts:56-59` |
| [`useThreadSearch`](#interface-useThreadSearch) | function | ×1 | ×1 | Jumps to and paints the hit shown in `threadId`; `header` is the bar over its hits. | `src/frontend/features/pi/searchFocus.ts:162-224` |
| [`ThreadSearchFocus`](#interface-ThreadSearchFocus) | interface | ×0 | ×0 |  | `src/frontend/features/pi/searchFocus.ts:25-33` |
| [`clearThreadSearchHit`](#interface-clearThreadSearchHit) | function | ×0 | ×0 |  | `src/frontend/features/pi/searchFocus.ts:68-70` |
| [`findQuery`](#interface-findQuery) | function | ×0 | ×0 | Case-insensitive occurrences of the query, never overlapping. | `src/frontend/features/pi/searchFocus.ts:78-89` |
| [`locateThreadHit`](#interface-locateThreadHit) | function | ×0 | ×0 | The turn of `items` that holds `hit`, and the hit's ordinal among the query's shown matches in that turn: null for a… | `src/frontend/features/pi/searchFocus.ts:130-147` |
| [`stepThreadSearchHit`](#interface-stepThreadSearchHit) | function | ×0 | ×0 | The next (`1`) or previous (`-1`) known hit of the shown thread, wrapping. | `src/frontend/features/pi/searchFocus.ts:62-66` |
| [`useThreadSearchFocus`](#interface-useThreadSearchFocus) | function | ×0 | ×0 |  | `src/frontend/features/pi/searchFocus.ts:72-75` |

<a id="interface-ThreadSearchHit"></a>

**`ThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:19-23` · interface · ×1 files · ×3 uses

```ts
export interface ThreadSearchHit
```

The `ordinal`-th match in the whole text of item `itemId`, the skill file it opens with included.

<a id="interface-focusThreadSearchHit"></a>

**`focusThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:56-59` · function · ×1 files · ×1 uses

```ts
export function focusThreadSearchHit(threadId: string, query: string, hit: ThreadSearchHit, listed: readonly ThreadSearchHit[] = [hit]): void
```

Shows `hit` in thread `threadId`; `listed` are the thread's known hits.

<a id="interface-useThreadSearch"></a>

**`useThreadSearch`** · `src/frontend/features/pi/searchFocus.ts:162-224` · function · ×1 files · ×1 uses

```ts
export function useThreadSearch(threadId: string): ThreadTranscriptSearch | undefined
```

Jumps to and paints the hit shown in `threadId`; `header` is the bar over its hits.

<a id="interface-ThreadSearchFocus"></a>

**`ThreadSearchFocus`** · `src/frontend/features/pi/searchFocus.ts:25-33` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSearchFocus
```

<a id="interface-clearThreadSearchHit"></a>

**`clearThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:68-70` · function · ×0 files · ×0 uses

```ts
export function clearThreadSearchHit(): void
```

<a id="interface-findQuery"></a>

**`findQuery`** · `src/frontend/features/pi/searchFocus.ts:78-89` · function · ×0 files · ×0 uses

```ts
export function findQuery(query: string): TextFinder | null
```

Case-insensitive occurrences of the query, never overlapping.

<a id="interface-locateThreadHit"></a>

**`locateThreadHit`** · `src/frontend/features/pi/searchFocus.ts:130-147` · function · ×0 files · ×0 uses

```ts
export function locateThreadHit(items: readonly ThreadItem[], hit: ThreadSearchHit, query: string): { turnKey: string; ordinal: number | null } | null
```

The turn of `items` that holds `hit`, and the hit's ordinal among the query's shown matches in that turn: null for a hidden
match. Null when the hit is absent.

<a id="interface-stepThreadSearchHit"></a>

**`stepThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:62-66` · function · ×0 files · ×0 uses

```ts
export function stepThreadSearchHit(delta: 1 | -1): void
```

The next (`1`) or previous (`-1`) known hit of the shown thread, wrapping.

<a id="interface-useThreadSearchFocus"></a>

**`useThreadSearchFocus`** · `src/frontend/features/pi/searchFocus.ts:72-75` · function · ×0 files · ×0 uses

```ts
export function useThreadSearchFocus(threadId: string): ThreadSearchFocus | null
```
