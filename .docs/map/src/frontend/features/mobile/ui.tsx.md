# `src/frontend/features/mobile/ui.tsx`

The phone screens' shared building blocks: sheets, list rows, choices, buttons, fields, notes and performance marks.

Consumes:
- The shared Escape-key layering

Provides:
- Touch-sized parts the phone screens share, the search field and the empty and failed-load notes among them
- A wrapper that renders its children in the browser only, for screens that read device storage
- Sheet choices whose detail is cut to one line, or wraps when marked as prose, and that can list their issues, each with a control of its own
- Hooks and a tap handler with which screens report their surface, a painted file and a session opening to the performance records

Facts:
- A sheet row's button spans the whole row through a pseudo-element, while its issues lie outside the button; a control in an issue must be positioned, or its presses go to the row
- A surface's `isReady` ends `app_load`: a screen passes false when the views inside it mark the paint
- Text fields use 16 px text because iOS zooms into smaller inputs on focus

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useIsHydrated.ts`](../../hooks/useIsHydrated.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/canvas/page.tsx`](../../app/m/canvas/page.tsx.md)
- [`src/frontend/app/m/chat/page.tsx`](../../app/m/chat/page.tsx.md)
- [`src/frontend/app/m/document/page.tsx`](../../app/m/document/page.tsx.md)
- [`src/frontend/app/m/file/page.tsx`](../../app/m/file/page.tsx.md)
- [`src/frontend/app/m/layout.tsx`](../../app/m/layout.tsx.md)
- [`src/frontend/app/m/task/page.tsx`](../../app/m/task/page.tsx.md)
- [`src/frontend/app/m/thread/page.tsx`](../../app/m/thread/page.tsx.md)
- [`src/frontend/app/m/wave/page.tsx`](../../app/m/wave/page.tsx.md)
- [`src/frontend/features/mobile/MobileComposer.tsx`](MobileComposer.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](MobileScreen.tsx.md)
- [`src/frontend/features/mobile/ModelSheet.tsx`](ModelSheet.tsx.md)
- [`src/frontend/features/mobile/PhoneOffer.tsx`](PhoneOffer.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/factory/retryCancelMenu.tsx`](factory/retryCancelMenu.tsx.md)
- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](files/ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](files/PdfFileView.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](files/SourceEditor.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](review/DiffView.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](sessions/SessionActions.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](sessions/sessionEntries.ts.md)
- [`src/frontend/features/mobile/thread/ShownView.tsx`](thread/ShownView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadChanges.tsx`](thread/ThreadChanges.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadConversation.tsx`](thread/ThreadConversation.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadFactory.tsx`](thread/ThreadFactory.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadRequests.tsx`](thread/ThreadRequests.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](thread/ThreadScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentChatSheet.tsx`](workbench/DocumentChatSheet.tsx.md)
- [`src/frontend/features/mobile/workbench/DocumentScreen.tsx`](workbench/DocumentScreen.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](workbench/WorkbenchList.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useShownSurface`](#interface-useShownSurface) | function | ×15 | ×17 | Records what a screen shows, `count` being what it lists; `isReady` once that content is painted. | `src/frontend/features/mobile/ui.tsx:26-29` |
| [`EmptyNote`](#interface-EmptyNote) | function | ×14 | ×42 |  | `src/frontend/features/mobile/ui.tsx:236-238` |
| [`ICON_BUTTON`](#interface-ICON_BUTTON) | constant | ×12 | ×18 |  | `src/frontend/features/mobile/ui.tsx:19` |
| [`AlertNote`](#interface-AlertNote) | function | ×10 | ×28 | Why a screen has nothing to show: a failed load, or a link that names nothing. | `src/frontend/features/mobile/ui.tsx:241-243` |
| [`SectionHeading`](#interface-SectionHeading) | function | ×8 | ×34 |  | `src/frontend/features/mobile/ui.tsx:227-234` |
| [`BottomSheet`](#interface-BottomSheet) | function | ×7 | ×18 |  | `src/frontend/features/mobile/ui.tsx:53-62` |
| [`Segments`](#interface-Segments) | function | ×7 | ×7 | Views or filters side by side; scrolls sideways when they do not fit. | `src/frontend/features/mobile/ui.tsx:264-285` |
| [`QUIET_BUTTON`](#interface-QUIET_BUTTON) | constant | ×5 | ×9 |  | `src/frontend/features/mobile/ui.tsx:18` |
| [`SheetRow`](#interface-SheetRow) | function | ×5 | ×17 | The issues lie beside the button, as a button must not hold their controls; its `after:` press area spans them | `src/frontend/features/mobile/ui.tsx:131-160` |
| [`LinkRow`](#interface-LinkRow) | function | ×4 | ×9 |  | `src/frontend/features/mobile/ui.tsx:207-225` |
| [`PRIMARY_BUTTON`](#interface-PRIMARY_BUTTON) | constant | ×4 | ×9 |  | `src/frontend/features/mobile/ui.tsx:17` |
| [`useFilePainted`](#interface-useFilePainted) | function | ×4 | ×4 |  | `src/frontend/features/mobile/ui.tsx:31-40` |
| [`Choice`](#interface-Choice) | interface | ×3 | ×6 |  | `src/frontend/features/mobile/ui.tsx:162-169` |
| [`SearchField`](#interface-SearchField) | function | ×3 | ×3 |  | `src/frontend/features/mobile/ui.tsx:245-261` |
| [`startSessionOpening`](#interface-startSessionOpening) | function | ×3 | ×3 | Records the opening of a session; call at the tap on its row. | `src/frontend/features/mobile/ui.tsx:43-46` |
| [`FIELD`](#interface-FIELD) | constant | ×2 | ×3 | 16 px text: iOS zooms into smaller inputs on focus | `src/frontend/features/mobile/ui.tsx:21` |
| [`HeaderPicker`](#interface-HeaderPicker) | function | ×2 | ×2 | The choice a whole screen is about, for its header. | `src/frontend/features/mobile/ui.tsx:197-205` |
| [`BrowserOnly`](#interface-BrowserOnly) | function | ×1 | ×2 | Renders `children` in the browser only: phone screens read device storage and abilities in their first render. | `src/frontend/features/mobile/ui.tsx:49-51` |
| [`ChoiceSheet`](#interface-ChoiceSheet) | function | ×1 | ×1 | The choices of one setting in a sheet; a pick closes it. | `src/frontend/features/mobile/ui.tsx:174-194` |
| [`IssueLine`](#interface-IssueLine) | function | ×1 | ×1 |  | `src/frontend/features/mobile/ui.tsx:123-128` |
| [`RowIssue`](#interface-RowIssue) | interface | ×1 | ×1 |  | `src/frontend/features/mobile/ui.tsx:117-121` |

<a id="interface-useShownSurface"></a>

**`useShownSurface`** · `src/frontend/features/mobile/ui.tsx:26-29` · function · ×15 files · ×17 uses

```tsx
export function useShownSurface(surface: Surface, { count, isReady }: { count?: number; isReady: boolean })
```

Records what a screen shows, `count` being what it lists; `isReady` once that content is painted.

<a id="interface-EmptyNote"></a>

**`EmptyNote`** · `src/frontend/features/mobile/ui.tsx:236-238` · function · ×14 files · ×42 uses

```tsx
export function EmptyNote({ children }: { children: ReactNode })
```

<a id="interface-ICON_BUTTON"></a>

**`ICON_BUTTON`** · `src/frontend/features/mobile/ui.tsx:19` · constant · ×12 files · ×18 uses

```tsx
export const ICON_BUTTON
```

<a id="interface-AlertNote"></a>

**`AlertNote`** · `src/frontend/features/mobile/ui.tsx:241-243` · function · ×10 files · ×28 uses

```tsx
export function AlertNote({ children }: { children: ReactNode })
```

Why a screen has nothing to show: a failed load, or a link that names nothing.

<a id="interface-SectionHeading"></a>

**`SectionHeading`** · `src/frontend/features/mobile/ui.tsx:227-234` · function · ×8 files · ×34 uses

```tsx
export function SectionHeading({ children, count }: { children: string; count?: number })
```

<a id="interface-BottomSheet"></a>

**`BottomSheet`** · `src/frontend/features/mobile/ui.tsx:53-62` · function · ×7 files · ×18 uses

```tsx
export function BottomSheet({ title, isOpen, onClose, children, footer }: {
  title: string
  isOpen: boolean
  onClose: () => void
  children: ReactNode
  /** Stays below the scrolling content. */
  footer?: ReactNode
})
```

<a id="interface-Segments"></a>

**`Segments`** · `src/frontend/features/mobile/ui.tsx:264-285` · function · ×7 files · ×7 uses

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

<a id="interface-QUIET_BUTTON"></a>

**`QUIET_BUTTON`** · `src/frontend/features/mobile/ui.tsx:18` · constant · ×5 files · ×9 uses

```tsx
export const QUIET_BUTTON
```

<a id="interface-SheetRow"></a>

**`SheetRow`** · `src/frontend/features/mobile/ui.tsx:131-160` · function · ×5 files · ×17 uses

```tsx
export function SheetRow({ icon: Icon, label, detail, isProse = false, issues = [], selected, danger = false, disabled, onClick, trailing }: {
  icon?: LucideIcon
  label: string
  detail?: string
  /** The detail is text to read, not a path: it wraps. */
  isProse?: boolean
  issues?: readonly RowIssue[]
  /** For a choice: whether it is the current one. */
  selected?: boolean
  danger?: boolean
  disabled?: boolean
  onClick: () => void
  trailing?: ReactNode
})
```

The issues lie beside the button, as a button must not hold their controls; its `after:` press area spans them

<a id="interface-LinkRow"></a>

**`LinkRow`** · `src/frontend/features/mobile/ui.tsx:207-225` · function · ×4 files · ×9 uses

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

<a id="interface-PRIMARY_BUTTON"></a>

**`PRIMARY_BUTTON`** · `src/frontend/features/mobile/ui.tsx:17` · constant · ×4 files · ×9 uses

```tsx
export const PRIMARY_BUTTON
```

<a id="interface-useFilePainted"></a>

**`useFilePainted`** · `src/frontend/features/mobile/ui.tsx:31-40` · function · ×4 files · ×4 uses

```tsx
export function useFilePainted(isPainted: boolean, hasFailed = false)
```

<a id="interface-Choice"></a>

**`Choice`** · `src/frontend/features/mobile/ui.tsx:162-169` · interface · ×3 files · ×6 uses

```tsx
export interface Choice
```

<a id="interface-SearchField"></a>

**`SearchField`** · `src/frontend/features/mobile/ui.tsx:245-261` · function · ×3 files · ×3 uses

```tsx
export function SearchField({ label, placeholder = label, query, onChange, onFocus, className }: {
  label: string
  placeholder?: string
  query: string
  onChange: (query: string) => void
  onFocus?: () => void
  className?: string
})
```

<a id="interface-startSessionOpening"></a>

**`startSessionOpening`** · `src/frontend/features/mobile/ui.tsx:43-46` · function · ×3 files · ×3 uses

```tsx
export function startSessionOpening(threadId: string)
```

Records the opening of a session; call at the tap on its row.

<a id="interface-FIELD"></a>

**`FIELD`** · `src/frontend/features/mobile/ui.tsx:21` · constant · ×2 files · ×3 uses

```tsx
export const FIELD
```

16 px text: iOS zooms into smaller inputs on focus

<a id="interface-HeaderPicker"></a>

**`HeaderPicker`** · `src/frontend/features/mobile/ui.tsx:197-205` · function · ×2 files · ×2 uses

```tsx
export function HeaderPicker({ label, choices, current, onChange }: { label: string; choices: readonly Choice[]; current: Choice; onChange: (value: string) => void })
```

The choice a whole screen is about, for its header.

<a id="interface-BrowserOnly"></a>

**`BrowserOnly`** · `src/frontend/features/mobile/ui.tsx:49-51` · function · ×1 files · ×2 uses

```tsx
export function BrowserOnly({ children }: { children: ReactNode })
```

Renders `children` in the browser only: phone screens read device storage and abilities in their first render.

<a id="interface-ChoiceSheet"></a>

**`ChoiceSheet`** · `src/frontend/features/mobile/ui.tsx:174-194` · function · ×1 files · ×1 uses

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

**`IssueLine`** · `src/frontend/features/mobile/ui.tsx:123-128` · function · ×1 files · ×1 uses

```tsx
export function IssueLine({ text, action }: RowIssue)
```

<a id="interface-RowIssue"></a>

**`RowIssue`** · `src/frontend/features/mobile/ui.tsx:117-121` · interface · ×1 files · ×1 uses

```tsx
export interface RowIssue
```
