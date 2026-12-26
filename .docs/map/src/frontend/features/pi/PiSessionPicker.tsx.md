# `src/frontend/features/pi/PiSessionPicker.tsx`

The Alt+A panel to find, preview, open, archive and delete the user's coding-agent sessions

It gives one keyboard-driven place over all agent threads, whatever project they belong to. Typing filters by title and folder and also searches the transcripts; picking a content hit opens the thread at that passage.

Consumes:
- The live list of session rows with their statuses, newest first
- Archive, restore and delete that write their result into that list before they resolve
- Whole transcripts for the previews: from the live state of a loaded open thread, else requested
- The content search over threads, which answers none for a query under 2 characters
- The title and folder match shared with the phone's search
- Host access: without it the panel never opens

Provides:
- The session picker panel, which hands the chosen thread to its owner as a tab item
- A search focus for the picked hit, set before the thread opens

Invariants:
- Archived sessions show only at the Archive stop of the project filter; picking one there restores it first
- Previews are read only for the highlighted row and its neighbours once the highlight rests, and a read is aborted when its row leaves that set
- The preview cache holds more entries than one highlight reads (the row and its neighbours), else its reads would evict each other
- Delete acts only on its second press on the same row; any other key disarms it, except Tab and Shift+Tab, which switch the project filter
- A row is hidden only while its own archive, restore or delete request runs; afterwards the shared list alone decides where it shows

State:
- Read previews with their row version, in a module-level map that outlives the panel and holds the most recently used ones up to a fixed number; a dropped preview is read again
- Keys of the rows with a running archive, restore or delete, the armed row, the query and the last action error, per mounted picker

Facts:
- The shared list must hold an action's result before its row is unhidden, else the row flashes in its old list until the re-read answers; a failed action brings the row back unchanged
- A preview read in progress finishes before a newer version is read, else a running thread's preview would never arrive
- The preview of an open thread is a snapshot per row version, it does not stream
- A failed preview is not read again until it is retried or its row was left
- The project order comes from the list being newest first
- Content hits leave out threads already matched by title or folder
- Removing the thread of the front tab sends that tab to the start page while the picker stays open

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SessionCard.tsx`](../../components/ui/SessionCard.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useDebouncedSearch.ts`](../../hooks/useDebouncedSearch.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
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
| [`PiSessionPicker`](#interface-PiSessionPicker) | function | ×1 | ×1 | Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first,… | `src/frontend/features/pi/PiSessionPicker.tsx:180-336` |

<a id="interface-PiSessionPicker"></a>

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:180-336` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's thread highlighted; a hovered session previews its transcript.

- Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
- Typing filters by title and directory and searches the threads' transcripts, matches show their snippet
- A content match lists the thread's hits, picking one opens the thread at that hit (`focusThreadSearchHit`)
- Picking a session opens it, or switches to the tab already showing it
- Ctrl+P pins or unpins the highlighted row, with the panel closed the front tab's thread; a pinned one stays in the sidebar's inbox
- Delete at the search's end arms the highlighted row: Delete again deletes it, `a` archives it, any other key disarms. The front tab showing it falls back to the start page, the picker stays open
- The last Tab stop, Archive, lists the archived sessions; picking one restores it (back to the other stops) and opens it
