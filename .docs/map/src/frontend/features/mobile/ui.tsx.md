# `src/frontend/features/mobile/ui.tsx`

The phone screens' shared building blocks: sheets, list rows, segmented choices, buttons and performance marks.

Consumes:
- The shared Escape-key layering

Provides:
- Touch-sized parts every phone screen uses
- A wrapper that renders its children in the browser only, for screens that read device storage
- Sheet choices whose detail is cut to one line, or wraps when marked as prose, and that can list their issues, each with a control of its own
- Hooks and a tap handler with which screens report their surface, a painted file and a session opening to the performance records

Facts:
- A sheet row's button spans the whole row through a pseudo-element, while its issues lie outside the button; a control in an issue must be positioned, or its presses go to the row
- A surface's `isReady` ends `app_load`: a screen passes false when the views inside it mark the paint

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/canvas/page.tsx`](../../app/m/canvas/page.tsx.md)
- [`src/frontend/app/m/file/page.tsx`](../../app/m/file/page.tsx.md)
- [`src/frontend/app/m/layout.tsx`](../../app/m/layout.tsx.md)
- [`src/frontend/app/m/task/page.tsx`](../../app/m/task/page.tsx.md)
- [`src/frontend/app/m/thread/page.tsx`](../../app/m/thread/page.tsx.md)
- [`src/frontend/app/m/wave/page.tsx`](../../app/m/wave/page.tsx.md)
- [`src/frontend/features/mobile/ModelSheet.tsx`](ModelSheet.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](files/PdfFileView.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](files/SourceEditor.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](review/DiffView.tsx.md)
- [`src/frontend/features/mobile/sessions/OpenAsks.tsx`](sessions/OpenAsks.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](sessions/SessionActions.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](sessions/sessionEntries.ts.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](thread/ShownView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadFactory.tsx`](thread/ThreadFactory.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](workbench/WorkbenchList.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EmptyNote`](#interface-EmptyNote) | function | ×17 | ×48 |  | `src/frontend/features/mobile/ui.tsx:250-252` |
| [`useShownSurface`](#interface-useShownSurface) | function | ×15 | ×17 | Report what a screen shows, with the `count` of what it lists; once `isReady` its content is painted, which ends… | `src/frontend/features/mobile/ui.tsx:29-32` |
| [`BottomSheet`](#interface-BottomSheet) | function | ×9 | ×22 |  | `src/frontend/features/mobile/ui.tsx:61-70` |
| [`SectionHeading`](#interface-SectionHeading) | function | ×9 | ×36 |  | `src/frontend/features/mobile/ui.tsx:241-248` |
| [`ICON_BUTTON`](#interface-ICON_BUTTON) | constant | ×8 | ×13 |  | `src/frontend/features/mobile/ui.tsx:22` |
| [`Segments`](#interface-Segments) | function | ×7 | ×7 | Views or filters side by side; scrolls sideways when they do not fit. | `src/frontend/features/mobile/ui.tsx:255-276` |
| [`SheetRow`](#interface-SheetRow) | function | ×7 | ×21 | One action or choice of a sheet. The issues lie beside the button, as a button must not hold their controls; its press… | `src/frontend/features/mobile/ui.tsx:142-172` |
| [`LinkRow`](#interface-LinkRow) | function | ×4 | ×9 | A list row leading to another screen. | `src/frontend/features/mobile/ui.tsx:221-239` |
| [`PRIMARY_BUTTON`](#interface-PRIMARY_BUTTON) | constant | ×4 | ×6 |  | `src/frontend/features/mobile/ui.tsx:20` |
| [`QUIET_BUTTON`](#interface-QUIET_BUTTON) | constant | ×4 | ×4 |  | `src/frontend/features/mobile/ui.tsx:21` |
| [`useFilePainted`](#interface-useFilePainted) | function | ×4 | ×4 | A file's content is painted: the end of its opening, or of the app's load. A failed load drops the opening. | `src/frontend/features/mobile/ui.tsx:35-44` |
| [`Choice`](#interface-Choice) | interface | ×3 | ×6 |  | `src/frontend/features/mobile/ui.tsx:174-181` |
| [`startSessionOpening`](#interface-startSessionOpening) | function | ×3 | ×3 | Call at the tap on a session's row: a thread whose transcript is loaded is returned to, another one is opened. | `src/frontend/features/mobile/ui.tsx:47-50` |
| [`FIELD`](#interface-FIELD) | constant | ×2 | ×2 | 16 px text: iOS zooms into smaller inputs on focus | `src/frontend/features/mobile/ui.tsx:24` |
| [`HeaderPicker`](#interface-HeaderPicker) | function | ×2 | ×2 | The choice a whole screen is about, in its header (`MobileScreen`'s `actions`); a tap opens the choices in a sheet. | `src/frontend/features/mobile/ui.tsx:210-218` |
| [`BrowserOnly`](#interface-BrowserOnly) | function | ×1 | ×2 | Renders `children` in the browser only. The phone's screens read this device's storage (drafts, last picks) and… | `src/frontend/features/mobile/ui.tsx:56-59` |
| [`ChoiceSheet`](#interface-ChoiceSheet) | function | ×1 | ×1 | The choices of one setting in a sheet; a pick closes it. | `src/frontend/features/mobile/ui.tsx:187-207` |
| [`IssueLine`](#interface-IssueLine) | function | ×1 | ×1 |  | `src/frontend/features/mobile/ui.tsx:131-136` |
| [`RowIssue`](#interface-RowIssue) | interface | ×1 | ×1 |  | `src/frontend/features/mobile/ui.tsx:125-129` |

<a id="interface-EmptyNote"></a>

**`EmptyNote`** · `src/frontend/features/mobile/ui.tsx:250-252` · function · ×17 files · ×48 uses

```tsx
export function EmptyNote({ children }: { children: ReactNode })
```

<a id="interface-useShownSurface"></a>

**`useShownSurface`** · `src/frontend/features/mobile/ui.tsx:29-32` · function · ×15 files · ×17 uses

```tsx
export function useShownSurface(surface: Surface, { count, isReady }: { count?: number; isReady: boolean })
```

Report what a screen shows, with the `count` of what it lists; once `isReady` its content is painted, which ends `app_load`.

<a id="interface-BottomSheet"></a>

**`BottomSheet`** · `src/frontend/features/mobile/ui.tsx:61-70` · function · ×9 files · ×22 uses

```tsx
export function BottomSheet({ title, isOpen, onClose, children, footer }: {
  title: string
  isOpen: boolean
  onClose: () => void
  children: ReactNode
  /** Stays below the scrolling content, e.g. the sheet's one action. */
  footer?: ReactNode
})
```

<a id="interface-SectionHeading"></a>

**`SectionHeading`** · `src/frontend/features/mobile/ui.tsx:241-248` · function · ×9 files · ×36 uses

```tsx
export function SectionHeading({ children, count }: { children: string; count?: number })
```

<a id="interface-ICON_BUTTON"></a>

**`ICON_BUTTON`** · `src/frontend/features/mobile/ui.tsx:22` · constant · ×8 files · ×13 uses

```tsx
export const ICON_BUTTON
```

<a id="interface-Segments"></a>

**`Segments`** · `src/frontend/features/mobile/ui.tsx:255-276` · function · ×7 files · ×7 uses

```tsx
export function Segments<T extends string>({ label, options, value, onChange, disabled = false, className }: {
  label: string
  options: readonly { value: T; label: string; count?: number }[]
  value: T
  onChange: (value: T) => void
  disabled?: boolean
  className?: string
})
```

Views or filters side by side; scrolls sideways when they do not fit.

<a id="interface-SheetRow"></a>

**`SheetRow`** · `src/frontend/features/mobile/ui.tsx:142-172` · function · ×7 files · ×21 uses

```tsx
export function SheetRow({ icon: Icon, label, detail, isProse = false, issues = [], selected, danger = false, disabled, onClick, trailing }: {
  icon?: LucideIcon
  label: string
  detail?: string
  /** The detail is text to read, not a path: it wraps instead of being cut to one line. */
  isProse?: boolean
  /** What does not work with this choice, each shown whole. */
  issues?: readonly RowIssue[]
  /** For a choice: whether it is the current one. */
  selected?: boolean
  danger?: boolean
  disabled?: boolean
  onClick: () => void
  trailing?: ReactNode
})
```

One action or choice of a sheet. The issues lie beside the button, as a button must not hold their controls; its
press area (`after:`) spans them all the same, below the controls.

<a id="interface-LinkRow"></a>

**`LinkRow`** · `src/frontend/features/mobile/ui.tsx:221-239` · function · ×4 files · ×9 uses

```tsx
export function LinkRow({ href, onClick, icon: Icon, label, detail, trailing }: {
  href: string
  onClick?: () => void
  icon?: LucideIcon
  label: string
  detail?: ReactNode
  trailing?: ReactNode
})
```

A list row leading to another screen.

<a id="interface-PRIMARY_BUTTON"></a>

**`PRIMARY_BUTTON`** · `src/frontend/features/mobile/ui.tsx:20` · constant · ×4 files · ×6 uses

```tsx
export const PRIMARY_BUTTON
```

<a id="interface-QUIET_BUTTON"></a>

**`QUIET_BUTTON`** · `src/frontend/features/mobile/ui.tsx:21` · constant · ×4 files · ×4 uses

```tsx
export const QUIET_BUTTON
```

<a id="interface-useFilePainted"></a>

**`useFilePainted`** · `src/frontend/features/mobile/ui.tsx:35-44` · function · ×4 files · ×4 uses

```tsx
export function useFilePainted(isPainted: boolean, hasFailed = false)
```

A file's content is painted: the end of its opening, or of the app's load. A failed load drops the opening.

<a id="interface-Choice"></a>

**`Choice`** · `src/frontend/features/mobile/ui.tsx:174-181` · interface · ×3 files · ×6 uses

```tsx
export interface Choice
```

<a id="interface-startSessionOpening"></a>

**`startSessionOpening`** · `src/frontend/features/mobile/ui.tsx:47-50` · function · ×3 files · ×3 uses

```tsx
export function startSessionOpening(threadId: string)
```

Call at the tap on a session's row: a thread whose transcript is loaded is returned to, another one is opened.

<a id="interface-FIELD"></a>

**`FIELD`** · `src/frontend/features/mobile/ui.tsx:24` · constant · ×2 files · ×2 uses

```tsx
export const FIELD
```

16 px text: iOS zooms into smaller inputs on focus

<a id="interface-HeaderPicker"></a>

**`HeaderPicker`** · `src/frontend/features/mobile/ui.tsx:210-218` · function · ×2 files · ×2 uses

```tsx
export function HeaderPicker({ label, choices, current, onChange }: { label: string; choices: readonly Choice[]; current: Choice; onChange: (value: string) => void })
```

The choice a whole screen is about, in its header (`MobileScreen`'s `actions`); a tap opens the choices in a sheet.

<a id="interface-BrowserOnly"></a>

**`BrowserOnly`** · `src/frontend/features/mobile/ui.tsx:56-59` · function · ×1 files · ×2 uses

```tsx
export function BrowserOnly({ children }: { children: ReactNode })
```

Renders `children` in the browser only. The phone's screens read this device's storage (drafts, last picks) and abilities
(microphone) in their first render, which the prerendered page cannot know.

<a id="interface-ChoiceSheet"></a>

**`ChoiceSheet`** · `src/frontend/features/mobile/ui.tsx:187-207` · function · ×1 files · ×1 uses

```tsx
export function ChoiceSheet({ label, choices, value, isOpen, onChange, onClose }: {
  label: string
  choices: readonly Choice[]
  value: string | null
  isOpen: boolean
  onChange: (value: string) => void
  onClose: () => void
})
```

The choices of one setting in a sheet; a pick closes it.

<a id="interface-IssueLine"></a>

**`IssueLine`** · `src/frontend/features/mobile/ui.tsx:131-136` · function · ×1 files · ×1 uses

```tsx
export function IssueLine({ text, action }: RowIssue)
```

<a id="interface-RowIssue"></a>

**`RowIssue`** · `src/frontend/features/mobile/ui.tsx:125-129` · interface · ×1 files · ×1 uses

```tsx
export interface RowIssue
```
