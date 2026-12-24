# `src/frontend/features/pi/SessionCard.tsx`

Shows one agent session as a compact card: status dot, title, age, folder and worktree.

The common look of a session in the Alt+A session panel and in the sidebar's inbox. In search results the details line is replaced by the text the search found.

Consumes:
- A session row with its live status, and the repositories that tell its folder and worktree
- The current time from the caller, so all cards of a list age together

Provides:
- The card's content only: the caller wraps it in its own button and list row

Facts:
- The path is measured by writing it into the element, and shortened to its first and last folder only when it overflows; it is measured again on resize

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](SessionInbox.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionCard`](#interface-SessionCard) | function | ×2 | ×2 | A session's state dot and title over its age, directory and worktree, or over `snippet`, the text a search found in it. | `src/frontend/features/pi/SessionCard.tsx:34-49` |
| [`ROW_TEXT_WIDTH`](#interface-ROW_TEXT_WIDTH) | constant | ×1 | ×1 | Widest a row's title and its details line get, one value so both edges line up. | `src/frontend/features/pi/SessionCard.tsx:9` |

<a id="interface-SessionCard"></a>

**`SessionCard`** · `src/frontend/features/pi/SessionCard.tsx:34-49` · function · ×2 files · ×2 uses

```tsx
export function SessionCard({ row, status, repositories, now, snippet }: { row: SessionRow; status: SessionStatus | undefined; repositories: readonly PiRepository[]; now: number; snippet?: string })
```

A session's state dot and title over its age, directory and worktree, or over `snippet`, the text a search found in it.

<a id="interface-ROW_TEXT_WIDTH"></a>

**`ROW_TEXT_WIDTH`** · `src/frontend/features/pi/SessionCard.tsx:9` · constant · ×1 files · ×1 uses

```tsx
export const ROW_TEXT_WIDTH
```

Widest a row's title and its details line get, one value so both edges line up.
