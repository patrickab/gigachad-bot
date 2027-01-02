# `src/frontend/features/pi/searchFocus.ts`

Jumps a thread's transcript to a picked search hit, highlights the matches and steps to the next or previous one.

The session picker searches across threads and hands the picked hit over here; the opened thread view then scrolls to it and shows a hit bar. The search engine reports only a thread's first match, by message and position, while the rendered transcript marks only whole turns (a prompt with its answers), so this file finds the other matches itself and translates each into its turn.

Consumes:
- The picked hit of `GET /api/threads/search`: item id (null when the engine names no item), ordinal of the match inside that item's whole text, snippet
- The thread's loaded items, in which the matches to step over are found
- The turn marker `data-turn-key` that the conversation column puts on each turn
- The shared hit bar (`features/conversation/searchHits`), which also takes the step and clear keys
- The split of a prompt into typed text and what the app added (`features/threads/skillText`)

Provides:
- The thread view's `search` prop: what to reveal, the scroll container and the hit bar as header
- Enter and Shift+Enter step, Escape clears, while the tab is active and a search is set
- A hit whose match is not found in the rendered text scrolls to the start of its turn

Invariants:
- Turn keys come from `threadTurnKey`, which the transcript uses too
- Matches are looked for case-insensitive, non-overlapping, and in user and assistant text only
- A hit's ordinal counts the skill file and agent notices a prompt holds; the ordinal within a turn leaves those matches out, as the transcript does not show them

State:
- One module-wide focus (thread, query, known hits, current index): only one thread shows a search at a time, and it is lost on reload

Facts:
- Matches in the skill file and notices are taken to be an item's first ones: a notice further down the text, as in joined messages, shifts the hit's ordinal
- While a search is set and the thread has earlier items not loaded, they are loaded, as the hits are counted over the whole transcript
- A match in a skill file or notice is not among the hits counted or stepped to
- Matches in link targets and math source are counted although they are not rendered, which can shift the later ordinals of their turn
- Every change of the items recounts all matches over all loaded items

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/ConversationColumn.tsx`](../conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/conversation/searchHits.tsx`](../conversation/searchHits.tsx.md)
- [`src/frontend/features/conversation/useTextHighlights.ts`](../conversation/useTextHighlights.ts.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/threads/skillText.ts`](../threads/skillText.ts.md)
- [`src/frontend/features/threads/useThread.ts`](../threads/useThread.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSearchHit`](#interface-ThreadSearchHit) | interface | ×1 | ×3 | The `ordinal`-th match in the whole text of item `itemId`, the skill file it opens with included. | `src/frontend/features/pi/searchFocus.ts:16-20` |
| [`focusThreadSearchHit`](#interface-focusThreadSearchHit) | function | ×1 | ×1 | Shows `hit` in thread `threadId`; `listed` are the thread's known hits. | `src/frontend/features/pi/searchFocus.ts:53-56` |
| [`useThreadSearch`](#interface-useThreadSearch) | function | ×1 | ×1 | Jumps to and paints the hit shown in `threadId`; `header` is the bar over its hits. | `src/frontend/features/pi/searchFocus.ts:150-204` |
| [`ThreadSearchFocus`](#interface-ThreadSearchFocus) | interface | ×0 | ×0 |  | `src/frontend/features/pi/searchFocus.ts:22-30` |
| [`clearThreadSearchHit`](#interface-clearThreadSearchHit) | function | ×0 | ×0 |  | `src/frontend/features/pi/searchFocus.ts:65-67` |
| [`findQuery`](#interface-findQuery) | function | ×0 | ×0 | Case-insensitive occurrences of the query, never overlapping. | `src/frontend/features/pi/searchFocus.ts:75-86` |
| [`locateThreadHit`](#interface-locateThreadHit) | function | ×0 | ×0 | The turn of `items` that holds `hit`, and the hit's ordinal among the query's shown matches in that turn: null for a… | `src/frontend/features/pi/searchFocus.ts:127-144` |
| [`stepThreadSearchHit`](#interface-stepThreadSearchHit) | function | ×0 | ×0 | The next (`1`) or previous (`-1`) known hit of the shown thread, wrapping. | `src/frontend/features/pi/searchFocus.ts:59-63` |
| [`useThreadSearchFocus`](#interface-useThreadSearchFocus) | function | ×0 | ×0 |  | `src/frontend/features/pi/searchFocus.ts:69-72` |

<a id="interface-ThreadSearchHit"></a>

**`ThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:16-20` · interface · ×1 files · ×3 uses

```ts
export interface ThreadSearchHit
```

The `ordinal`-th match in the whole text of item `itemId`, the skill file it opens with included.

<a id="interface-focusThreadSearchHit"></a>

**`focusThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:53-56` · function · ×1 files · ×1 uses

```ts
export function focusThreadSearchHit(threadId: string, query: string, hit: ThreadSearchHit, listed: readonly ThreadSearchHit[] = [hit]): void
```

Shows `hit` in thread `threadId`; `listed` are the thread's known hits.

<a id="interface-useThreadSearch"></a>

**`useThreadSearch`** · `src/frontend/features/pi/searchFocus.ts:150-204` · function · ×1 files · ×1 uses

```ts
export function useThreadSearch(threadId: string): ThreadTranscriptSearch | undefined
```

Jumps to and paints the hit shown in `threadId`; `header` is the bar over its hits.

<a id="interface-ThreadSearchFocus"></a>

**`ThreadSearchFocus`** · `src/frontend/features/pi/searchFocus.ts:22-30` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSearchFocus
```

<a id="interface-clearThreadSearchHit"></a>

**`clearThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:65-67` · function · ×0 files · ×0 uses

```ts
export function clearThreadSearchHit(): void
```

<a id="interface-findQuery"></a>

**`findQuery`** · `src/frontend/features/pi/searchFocus.ts:75-86` · function · ×0 files · ×0 uses

```ts
export function findQuery(query: string): TextFinder | null
```

Case-insensitive occurrences of the query, never overlapping.

<a id="interface-locateThreadHit"></a>

**`locateThreadHit`** · `src/frontend/features/pi/searchFocus.ts:127-144` · function · ×0 files · ×0 uses

```ts
export function locateThreadHit(items: readonly ThreadItem[], hit: ThreadSearchHit, query: string): { turnKey: string; ordinal: number | null } | null
```

The turn of `items` that holds `hit`, and the hit's ordinal among the query's shown matches in that turn: null for a hidden
match. Null when the hit is absent.

<a id="interface-stepThreadSearchHit"></a>

**`stepThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:59-63` · function · ×0 files · ×0 uses

```ts
export function stepThreadSearchHit(delta: 1 | -1): void
```

The next (`1`) or previous (`-1`) known hit of the shown thread, wrapping.

<a id="interface-useThreadSearchFocus"></a>

**`useThreadSearchFocus`** · `src/frontend/features/pi/searchFocus.ts:69-72` · function · ×0 files · ×0 uses

```ts
export function useThreadSearchFocus(threadId: string): ThreadSearchFocus | null
```
