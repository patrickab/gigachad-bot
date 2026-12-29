# `src/frontend/lib/readerScroll.ts`

Lets a view tell scrolling done on the user's behalf from the browser's own layout scrolling.

It serves content the pointer cannot reach, such as a picker's preview, which is scrolled by code.

Provides:
- Scrolling an element by a distance, after notifying the listener registered for it
- Registering that listener, with a release

Facts:
- One listener per element: a new one replaces the former, whose release then does nothing

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](../components/ui/CommandPicker.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listenForReaderScroll`](#interface-listenForReaderScroll) | function | ×1 | ×1 | Call `listener` before each `scrollForReader` of `scroller`, in place of a former listener. Returns the release. | `src/frontend/lib/readerScroll.ts:7-12` |
| [`scrollForReader`](#interface-scrollForReader) | function | ×1 | ×1 | Scroll `scroller` by a distance the reader asked for. | `src/frontend/lib/readerScroll.ts:15-18` |

<a id="interface-listenForReaderScroll"></a>

**`listenForReaderScroll`** · `src/frontend/lib/readerScroll.ts:7-12` · function · ×1 files · ×1 uses

```ts
export function listenForReaderScroll(scroller: Element, listener: () => void): () => void
```

Call `listener` before each `scrollForReader` of `scroller`, in place of a former listener. Returns the release.

<a id="interface-scrollForReader"></a>

**`scrollForReader`** · `src/frontend/lib/readerScroll.ts:15-18` · function · ×1 files · ×1 uses

```ts
export function scrollForReader(scroller: Element, distance: { top: number; left: number }): void
```

Scroll `scroller` by a distance the reader asked for.
