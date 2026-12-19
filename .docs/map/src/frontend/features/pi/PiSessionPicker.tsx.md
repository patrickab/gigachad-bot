# `src/frontend/features/pi/PiSessionPicker.tsx`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/pi/PiSessionPreview.tsx`](PiSessionPreview.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/sessionStore.ts`](sessionStore.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](usePiSidebar.tsx.md)
- [`src/frontend/hooks/useDebouncedSearch.ts`](../../hooks/useDebouncedSearch.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiSessionPicker`](#interface-PiSessionPicker) | function | ×1 | ×1 | Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first,… | `src/frontend/features/pi/PiSessionPicker.tsx:90-189` |

<a id="interface-PiSessionPicker"></a>

**`PiSessionPicker`** · `src/frontend/features/pi/PiSessionPicker.tsx:90-189` · function · ×1 files · ×1 uses

```tsx
export function PiSessionPicker({ onOpenItem }: { onOpenItem: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

Panel over every Pi coding session, opened by Alt+A (G5) and docked under the top bar, the most recently used first, the front tab's session highlighted; a hovered session previews its transcript.

- Tab / Shift+Tab cycles the project filter: All, then projects (repositories) by last use
- Typing filters by title and directory and searches the transcripts, matches show the text they matched
- A content match lists the session's best hits, picking one opens the session at that hit (`focusPiSearchHit`)
- Picking a session opens it, or switches to the tab already showing it; Delete at the search's end archives the highlighted one, the front tab showing it falls back to the start page, the picker stays open
