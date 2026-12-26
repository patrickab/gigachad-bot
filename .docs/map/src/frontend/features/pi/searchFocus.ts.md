# `src/frontend/features/pi/searchFocus.ts`

Jumps a thread's transcript to a picked search hit, highlights the matches and steps to the next or previous one.

The session picker searches across threads and hands the picked hit over here; the opened thread view then scrolls to it and shows a hit bar. The search engine reports only a thread's first match, by message and position, while the rendered transcript marks only whole turns (a prompt with its answers), so this file finds the other matches itself and translates each into its turn.

Consumes:
- The picked hit of `GET /api/threads/search`: item id, ordinal of the match inside that item's whole text, snippet
- The thread's loaded items, in which the matches to step over are found
- The turn marker `data-turn-key` that the conversation column puts on each turn

Provides:
- The thread view's `search` prop: what to reveal, the scroll container and the hit bar as header
- Enter and Shift+Enter step, Escape clears, while the tab is active and a search is set
- A hit whose match is not found in the rendered text scrolls to the start of its turn

Invariants:
- Turn keys computed here must equal the transcript's: the prompt's item id, or `before-<first item id>` for items before the first prompt
- Matches are looked for case-insensitive, non-overlapping, and in user and assistant text only
- A hit's ordinal counts the skill file a prompt opens with; the ordinal within a turn leaves those matches out, as the transcript folds the file away
- `seq` rises on every jump, so the transcript scrolls once per jump and not on every render

State:
- One module-wide focus (thread, query, known hits, current index): only one thread shows a search at a time, and it is lost on reload

Facts:
- A match in a skill file is neither counted nor stepped to; picked, it has no position in the bar and stepping goes on from its place in the thread
- Matches in link targets and math source are counted although they are not rendered, which can shift the later ordinals of their turn
- A skill fold the user opened adds its matches to the rendered text and shifts the painted hit of that turn
- The keys act only from the page body or the transcript, never from a field, button or editable element, so typing is not hijacked
- Before the thread's items are loaded there is no reveal and the bar counts the hits the search listed; the jump happens once the items arrive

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

## Imported by

- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ThreadSearchHit`](#interface-ThreadSearchHit) | interface | ×1 | ×3 | One search hit: the `ordinal`-th match in the whole text of item `itemId`, its skill file included. | `src/frontend/features/pi/searchFocus.ts:34-38` |
| [`focusThreadSearchHit`](#interface-focusThreadSearchHit) | function | ×1 | ×1 | Show `hit` of `threadId` for `query`; `listed` are the thread's known hits. | `src/frontend/features/pi/searchFocus.ts:70-73` |
| [`useThreadSearch`](#interface-useThreadSearch) | function | ×1 | ×1 | The thread view's `search`: jumps to and paints the hit `focusThreadSearchHit` set for `threadId`, with the hit bar as… | `src/frontend/features/pi/searchFocus.ts:179-241` |
| [`ThreadSearchFocus`](#interface-ThreadSearchFocus) | interface | ×0 | ×0 |  | `src/frontend/features/pi/searchFocus.ts:40-47` |
| [`clearThreadSearchHit`](#interface-clearThreadSearchHit) | function | ×0 | ×0 |  | `src/frontend/features/pi/searchFocus.ts:82-84` |
| [`findQuery`](#interface-findQuery) | function | ×0 | ×0 | Case-insensitive occurrences of the query, never overlapping. | `src/frontend/features/pi/searchFocus.ts:93-104` |
| [`locateThreadHit`](#interface-locateThreadHit) | function | ×0 | ×0 | Where `hit` sits in the transcript of `items`: its turn's key (as the thread transcript keys turns: the prompt's item… | `src/frontend/features/pi/searchFocus.ts:147-164` |
| [`stepThreadSearchHit`](#interface-stepThreadSearchHit) | function | ×0 | ×0 | The next (`1`) or previous (`-1`) known hit of the shown thread, wrapping. | `src/frontend/features/pi/searchFocus.ts:76-80` |
| [`useThreadSearchFocus`](#interface-useThreadSearchFocus) | function | ×0 | ×0 | The hit shown in `threadId`, null when the search is not on that thread. | `src/frontend/features/pi/searchFocus.ts:87-90` |

<a id="interface-ThreadSearchHit"></a>

**`ThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:34-38` · interface · ×1 files · ×3 uses

```ts
export interface ThreadSearchHit
```

One search hit: the `ordinal`-th match in the whole text of item `itemId`, its skill file included.

<a id="interface-focusThreadSearchHit"></a>

**`focusThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:70-73` · function · ×1 files · ×1 uses

```ts
export function focusThreadSearchHit(threadId: string, query: string, hit: ThreadSearchHit, listed: readonly ThreadSearchHit[] = [hit]): void
```

Show `hit` of `threadId` for `query`; `listed` are the thread's known hits.

<a id="interface-useThreadSearch"></a>

**`useThreadSearch`** · `src/frontend/features/pi/searchFocus.ts:179-241` · function · ×1 files · ×1 uses

```ts
export function useThreadSearch(threadId: string): ThreadTranscriptSearch | undefined
```

The thread view's `search`: jumps to and paints the hit `focusThreadSearchHit` set for `threadId`, with the hit bar as header.

<a id="interface-ThreadSearchFocus"></a>

**`ThreadSearchFocus`** · `src/frontend/features/pi/searchFocus.ts:40-47` · interface · ×0 files · ×0 uses

```ts
export interface ThreadSearchFocus
```

<a id="interface-clearThreadSearchHit"></a>

**`clearThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:82-84` · function · ×0 files · ×0 uses

```ts
export function clearThreadSearchHit(): void
```

<a id="interface-findQuery"></a>

**`findQuery`** · `src/frontend/features/pi/searchFocus.ts:93-104` · function · ×0 files · ×0 uses

```ts
export function findQuery(query: string): TextFinder | null
```

Case-insensitive occurrences of the query, never overlapping.

<a id="interface-locateThreadHit"></a>

**`locateThreadHit`** · `src/frontend/features/pi/searchFocus.ts:147-164` · function · ×0 files · ×0 uses

```ts
export function locateThreadHit(items: readonly ThreadItem[], hit: ThreadSearchHit, query: string): { turnKey: string; ordinal: number | null } | null
```

Where `hit` sits in the transcript of `items`: its turn's key (as the thread transcript keys turns: the prompt's item id,
`before-<first item id>` before the first prompt) and its ordinal among the query's shown matches in that turn, null for a
hidden match. Null when absent.

<a id="interface-stepThreadSearchHit"></a>

**`stepThreadSearchHit`** · `src/frontend/features/pi/searchFocus.ts:76-80` · function · ×0 files · ×0 uses

```ts
export function stepThreadSearchHit(delta: 1 | -1): void
```

The next (`1`) or previous (`-1`) known hit of the shown thread, wrapping.

<a id="interface-useThreadSearchFocus"></a>

**`useThreadSearchFocus`** · `src/frontend/features/pi/searchFocus.ts:87-90` · function · ×0 files · ×0 uses

```ts
export function useThreadSearchFocus(threadId: string): ThreadSearchFocus | null
```

The hit shown in `threadId`, null when the search is not on that thread.
