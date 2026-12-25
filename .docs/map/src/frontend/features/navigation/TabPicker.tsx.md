# `src/frontend/features/navigation/TabPicker.tsx`

The tab switcher opened with Space: searches, previews, switches, opens and closes the open tabs.

It lists every open tab, most recently active first, with a live preview of the highlighted one unless it is the tab in front, and a filter by project. A tab running a coding agent (Pi) is titled and placed by its agent thread and shows an unread mark.

Consumes:
- The tab strip context from the tab manager: tabs, activity times, loading state, selection and previews
- Agent thread rows and known repositories, for the title, checkout and last update of agent tabs

Provides:
- Opening tabs with Alt+T and closing tabs without leaving the picker; switching to a tab or its plus button closes it

Invariants:
- The order is frozen when the picker opens, so closing or opening tabs never reorders the list
- Its own Alt+T and Alt+W must stop propagation, or the tab manager's shortcuts would act too

Facts:
- Space opens on release and only when no pointer press came in between, since a held Space with a drag pans the canvas
- Space pressed on buttons, links, terminals or text fields is left to them
- Closing the front tab changes the front tab, which normally closes the picker; the stay-open flag keeps it open in that case
- An agent thread's update time counts as activity too, so it includes turns from before this session

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/SessionCard.tsx`](../../components/ui/SessionCard.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](tabs.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useNowMs.ts`](../../hooks/useNowMs.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabPicker`](#interface-TabPicker) | function | ×1 | ×1 | Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front,… | `src/frontend/features/navigation/TabPicker.tsx:104-192` |

<a id="interface-TabPicker"></a>

**`TabPicker`** · `src/frontend/features/navigation/TabPicker.tsx:104-192` · function · ×1 files · ×1 uses

```tsx
export function TabPicker()
```

Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front, the highlighted background tab shown live in the preview window. Closing the front tab leaves the start page in its place and keeps the picker open.
