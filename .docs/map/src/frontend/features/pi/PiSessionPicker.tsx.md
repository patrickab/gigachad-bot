# `src/frontend/features/pi/PiSessionPicker.tsx`

The Alt+A panel over every Pi coding session: the user's threads (`features/threads/threadSessions`).

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/SessionCard.tsx`](SessionCard.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useDebouncedSearch.ts`](../../hooks/useDebouncedSearch.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiSessionPicker`](#interface-PiSessionPicker) | function | ×1 | ×1 | Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first,… | `src/frontend/features/pi/PiSessionPicker.tsx:143-268` |

<a id="interface-PiSessionPicker"></a>

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:143-268` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's thread highlighted; a hovered session previews its transcript.

- Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
- Typing filters by title and directory and searches the threads' transcripts, matches show their snippet
- A content match lists the thread's hits, picking one opens the thread at that hit (`focusThreadSearchHit`)
- Picking a session opens it, or switches to the tab already showing it
- Delete at the search's end arms the highlighted row: Delete again deletes it, `a` archives it, any other key disarms. The front tab showing it falls back to the start page, the picker stays open
- The last Tab stop, Archive, lists the archived sessions; picking one restores it (back to the other stops) and opens it
