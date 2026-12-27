# `src/frontend/components/ui/CommandPicker.tsx`

The search-list-and-preview picker behind the app's finders, opened by a button or a shortcut.

A picker shows a search field over grouped rows and, when asked, a live preview of the highlighted row in a large window over the dimmed page. Finders supply the rows, how to draw them and what picking does; this file owns keyboard and pointer behaviour, layout, closing, the project filter bar, the Alt+key open state and the performance records of openings and searches.

Consumes:
- Whether the surrounding tab is active, since the open list lies in a portal outside its tab
- The shared popover, sidebar card, backdrop and floating panel looks
- The performance helper `@/lib/perf`, under contract browser-records

Provides:
- One row is always highlighted while any is shown; the search field takes focus on opening and keeps it
- Filtering by every typed word, or a caller-owned search when no search text function is given
- Caller key handling runs first and can take a key from the list
- A project filter cycled with Tab and Shift+Tab
- Alt+key toggling that ignores terminal keys and inactive tabs
- Records `picker_<kind>.shown` and `.preview` per opening and, for sessions, chats, files and documents, `search_<kind>.results` unless the caller says the search failed
- `useReportPreview`, by which a preview that loads by itself says it has its content

Invariants:
- Item keys must be unique across all groups: highlight and row ids are looked up by key
- The finder card must be the direct parent of the list's root, since the preview positions that parent element
- The picker marks `preview` in its own effect after `shown`: a preview's effects run first, and `preview` ends the opening
- A preview that never calls `useReportPreview` leaves its opening unrecorded and running until the picker closes
- The effect that cancels a failed search is declared before the one that marks results: both react to the same commit

State:
- Highlight and locked list height live in the open list and reset on each opening, as does the query unless the caller owns it
- The chosen project filter lives in the caller's component and outlasts an opening unless the caller resets it

Facts:
- A caller whose search can fail passes `hasSearchFailed`, else the failure is recorded as results
- A caller that leaves `isLoading` unset keeps an empty list's opening running until the picker closes
- Every row is mounted; rows out of view skip layout and paint through content-visibility
- The list renders twice on opening, because its root element is kept in state to place the preview
- One Alt picker does not close another: each toggles on its own key only
- The preview window lets the pointer through, except for content that takes it back
- Wheel events over the preview are forwarded to its first scrollable content, including a copy of the event
- A pointer event at an unchanged position leaves the highlight alone
- The preview's corner radius constant repeats the panel class's rounded-2xl: change both together

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/AmbientCopy.tsx`](AmbientCopy.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](FloatingWindow.tsx.md)
- [`src/frontend/components/ui/ModalBackdrop.tsx`](ModalBackdrop.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](PillPopover.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](SidePanel.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useOutsidePress.ts`](../../hooks/useOutsidePress.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPicker.tsx`](../../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/ChatPreview.tsx`](../../features/chat/ChatPreview.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/InsertVisual.tsx`](../../features/editor/InsertVisual.tsx.md)
- [`src/frontend/features/latex/AddSlide.tsx`](../../features/latex/AddSlide.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](../../features/pi/AgentPicker.tsx.md)
- [`src/frontend/features/pi/HostPicker.tsx`](../../features/pi/HostPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../../features/pi/PiWorkspacePicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CommandPicker`](#interface-CommandPicker) | function | ×6 | ×6 | Picker behind a pill trigger: the list opens at the trigger, the preview floats over the page. See `PickerList` for the… | `src/frontend/components/ui/CommandPicker.tsx:449-480` |
| [`PickerGroup`](#interface-PickerGroup) | interface | ×5 | ×7 | Headed section of a picker list, `label` omitted for a list without headings. | `src/frontend/components/ui/CommandPicker.tsx:32` |
| [`FloatingPicker`](#interface-FloatingPicker) | function | ×4 | ×4 | Picker opened without a trigger (a shortcut): the list docks under the top bar's left end, `onClose` ends it. See… | `src/frontend/components/ui/CommandPicker.tsx:537-546` |
| [`useReportPreview`](#interface-useReportPreview) | function | ×4 | ×4 | Tell the picker around a preview that loads by itself that the preview shows its content. | `src/frontend/components/ui/CommandPicker.tsx:106-109` |
| [`useProjectFilter`](#interface-useProjectFilter) | function | ×3 | ×3 | Project filter of a picker: "All", then `projects` in the order given (most recently used first), then `extras` (views… | `src/frontend/components/ui/CommandPicker.tsx:491-514` |
| [`isRemoveRowKey`](#interface-isRemoveRowKey) | function | ×2 | ×2 | A bare Delete with the search caret at its end (before that it edits the search): the key that removes the highlighted… | `src/frontend/components/ui/CommandPicker.tsx:185-189` |
| [`neighbourKey`](#interface-neighbourKey) | function | ×2 | ×2 | The row after `key` in `list`, the one before it at the end: where the highlight goes once `key`'s row is removed. | `src/frontend/components/ui/CommandPicker.tsx:192-195` |
| [`useAltKeyPicker`](#interface-useAltKeyPicker) | function | ×2 | ×2 | Open state of a `FloatingPicker`: Alt+`key` (only modifier, not from a terminal) toggles it in the active tab while… | `src/frontend/components/ui/CommandPicker.tsx:520-534` |
| [`PICKER_PANEL_RADIUS_PX`](#interface-PICKER_PANEL_RADIUS_PX) | constant | ×1 | ×1 | Corner radius of `PICKER_PANEL_CLASS` (rounded-2xl), a tab previewed in the window is clipped to it. | `src/frontend/components/ui/CommandPicker.tsx:29` |
| [`PreviewControls`](#interface-PreviewControls) | function | ×1 | ×2 | The clickable part of a picker's preview, which lets the pointer through elsewhere: a press on it keeps the picker open… | `src/frontend/components/ui/CommandPicker.tsx:247-250` |
| [`Box`](#interface-Box) | interface | ×0 | ×0 |  | `src/frontend/components/ui/CommandPicker.tsx:214` |
| [`PickerKeyContext`](#interface-PickerKeyContext) | interface | ×0 | ×0 | The shown rows of a picker for a key handler: `keys` in order, `highlight` moves the highlight to one of them. | `src/frontend/components/ui/CommandPicker.tsx:182` |
| [`pickerLayout`](#interface-pickerLayout) | function | ×0 | ×0 | Where a picker with a preview goes: the preview of `aspect` centered on the window, the finder card beside it on its… | `src/frontend/components/ui/CommandPicker.tsx:222-233` |

<a id="interface-CommandPicker"></a>

**`CommandPicker`** · `src/frontend/components/ui/CommandPicker.tsx:449-480` · function · ×6 files · ×6 uses

```tsx
export function CommandPicker<T>({ triggerLabel, triggerContent, triggerClassName, disabled, placement = "above", panelClassName, popover: controlledPopover, ...list }: PickerListProps<T> & {
  triggerLabel: string
  triggerContent: ReactNode
  triggerClassName?: string
  /** The trigger opens nothing. */
  disabled?: boolean
  placement?: "above" | "below"
  panelClassName?: string
  /** Set when the caller opens the picker itself, e.g. from a shortcut. */
  popover?: PillPopoverState
})
```

Picker behind a pill trigger: the list opens at the trigger, the preview floats over the page. See `PickerList` for the rest.

<a id="interface-PickerGroup"></a>

**`PickerGroup`** · `src/frontend/components/ui/CommandPicker.tsx:32` · interface · ×5 files · ×7 uses

```tsx
export interface PickerGroup<T>
```

Headed section of a picker list, `label` omitted for a list without headings.

<a id="interface-FloatingPicker"></a>

**`FloatingPicker`** · `src/frontend/components/ui/CommandPicker.tsx:537-546` · function · ×4 files · ×4 uses

```tsx
export function FloatingPicker<T>({ onClose, panelClassName, ...list }: PickerListProps<T> & { onClose: () => void; panelClassName?: string })
```

Picker opened without a trigger (a shortcut): the list docks under the top bar's left end, `onClose` ends it. See `PickerList`.

<a id="interface-useReportPreview"></a>

**`useReportPreview`** · `src/frontend/components/ui/CommandPicker.tsx:106-109` · function · ×4 files · ×4 uses

```tsx
export function useReportPreview(hasContent: boolean): void
```

Tell the picker around a preview that loads by itself that the preview shows its content.

<a id="interface-useProjectFilter"></a>

**`useProjectFilter`** · `src/frontend/components/ui/CommandPicker.tsx:491-514` · function · ×3 files · ×3 uses

```tsx
export function useProjectFilter(projects: readonly string[], extras: readonly string[] = [])
```

Project filter of a picker: "All", then `projects` in the order given (most recently used first), then `extras` (views that are no
project, e.g. an archive), Tab / Shift+Tab cycles it.

- `active`: the chosen project or extra, null for All (also when the chosen one is gone)
- `bar`: the row to pass as the picker's `header`, its active entry kept centered; null while there is only one project and no extra
- `onKeyDown`: handles Tab / Shift+Tab, call it from the picker's `onKeyDown`
- `reset`: back to All

<a id="interface-isRemoveRowKey"></a>

**`isRemoveRowKey`** · `src/frontend/components/ui/CommandPicker.tsx:185-189` · function · ×2 files · ×2 uses

```tsx
export function isRemoveRowKey(event: KeyboardEvent<HTMLInputElement>): boolean
```

A bare Delete with the search caret at its end (before that it edits the search): the key that removes the highlighted row.

<a id="interface-neighbourKey"></a>

**`neighbourKey`** · `src/frontend/components/ui/CommandPicker.tsx:192-195` · function · ×2 files · ×2 uses

```tsx
export function neighbourKey(list: PickerKeyContext, key: string): string | undefined
```

The row after `key` in `list`, the one before it at the end: where the highlight goes once `key`'s row is removed.

<a id="interface-useAltKeyPicker"></a>

**`useAltKeyPicker`** · `src/frontend/components/ui/CommandPicker.tsx:520-534` · function · ×2 files · ×2 uses

```tsx
export function useAltKeyPicker(key: string, enabled = true): { open: boolean; show: () => void; close: () => void }
```

Open state of a `FloatingPicker`: Alt+`key` (only modifier, not from a terminal) toggles it in the active tab while `enabled`.
A tab sent to the background closes it, and so does another tab coming to the front of the app's chrome.

<a id="interface-PICKER_PANEL_RADIUS_PX"></a>

**`PICKER_PANEL_RADIUS_PX`** · `src/frontend/components/ui/CommandPicker.tsx:29` · constant · ×1 files · ×1 uses

```tsx
export const PICKER_PANEL_RADIUS_PX
```

Corner radius of `PICKER_PANEL_CLASS` (rounded-2xl), a tab previewed in the window is clipped to it.

<a id="interface-PreviewControls"></a>

**`PreviewControls`** · `src/frontend/components/ui/CommandPicker.tsx:247-250` · function · ×1 files · ×2 uses

```tsx
export function PreviewControls({ children }: { children: ReactNode })
```

The clickable part of a picker's preview, which lets the pointer through elsewhere: a press on it keeps the picker open and its search focused.

<a id="interface-Box"></a>

**`Box`** · `src/frontend/components/ui/CommandPicker.tsx:214` · interface · ×0 files · ×0 uses

```tsx
export interface Box
```

<a id="interface-PickerKeyContext"></a>

**`PickerKeyContext`** · `src/frontend/components/ui/CommandPicker.tsx:182` · interface · ×0 files · ×0 uses

```tsx
export interface PickerKeyContext
```

The shown rows of a picker for a key handler: `keys` in order, `highlight` moves the highlight to one of them.

<a id="interface-pickerLayout"></a>

**`pickerLayout`** · `src/frontend/components/ui/CommandPicker.tsx:222-233` · function · ×0 files · ×0 uses

```tsx
export function pickerLayout(viewport: { width: number; height: number }, aspect: number): { preview: Box; finder: Box }
```

Where a picker with a preview goes: the preview of `aspect` centered on the window, the finder card beside it on its left.

- The preview is the box of `aspect` within symmetric margins that keep the top bar and the finder clear, its height scaled by `PREVIEW_SHARE`
- The finder is `FINDER_WIDTH` wide, `PICKER_GAP` left of the preview, as tall as it
