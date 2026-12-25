# `src/frontend/features/mobile/ui.tsx`

The phone UI's shared parts (contract mobile-ui): bottom sheet, sheet rows, section headings, segmented views and…

## Directory

- [`src/frontend/features/mobile/`](../mobile.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/m/layout.tsx`](../../app/m/layout.tsx.md)
- [`src/frontend/app/m/task/page.tsx`](../../app/m/task/page.tsx.md)
- [`src/frontend/app/m/thread/page.tsx`](../../app/m/thread/page.tsx.md)
- [`src/frontend/app/m/wave/page.tsx`](../../app/m/wave/page.tsx.md)
- [`src/frontend/features/mobile/ModelSheet.tsx`](ModelSheet.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/files/DiskFileScreen.tsx`](files/DiskFileScreen.tsx.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/files/SourceEditor.tsx`](files/SourceEditor.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](new/NewSession.tsx.md)
- [`src/frontend/features/mobile/review/DiffView.tsx`](review/DiffView.tsx.md)
- [`src/frontend/features/mobile/sessions/OpenAsks.tsx`](sessions/OpenAsks.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionActions.tsx`](sessions/SessionActions.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionList.tsx`](sessions/SessionList.tsx.md)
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
| [`EmptyNote`](#interface-EmptyNote) | function | ×17 | ×48 |  | `src/frontend/features/mobile/ui.tsx:152-154` |
| [`BottomSheet`](#interface-BottomSheet) | function | ×11 | ×24 |  | `src/frontend/features/mobile/ui.tsx:34-43` |
| [`SectionHeading`](#interface-SectionHeading) | function | ×9 | ×36 |  | `src/frontend/features/mobile/ui.tsx:143-150` |
| [`SheetRow`](#interface-SheetRow) | function | ×9 | ×21 | One action or choice of a sheet. | `src/frontend/features/mobile/ui.tsx:99-121` |
| [`ICON_BUTTON`](#interface-ICON_BUTTON) | constant | ×8 | ×12 |  | `src/frontend/features/mobile/ui.tsx:19` |
| [`Segments`](#interface-Segments) | function | ×7 | ×7 | Views or filters side by side; scrolls sideways when they do not fit. | `src/frontend/features/mobile/ui.tsx:157-178` |
| [`LinkRow`](#interface-LinkRow) | function | ×4 | ×12 | A list row leading to another screen. | `src/frontend/features/mobile/ui.tsx:124-141` |
| [`PRIMARY_BUTTON`](#interface-PRIMARY_BUTTON) | constant | ×4 | ×6 |  | `src/frontend/features/mobile/ui.tsx:17` |
| [`QUIET_BUTTON`](#interface-QUIET_BUTTON) | constant | ×4 | ×4 |  | `src/frontend/features/mobile/ui.tsx:18` |
| [`FIELD`](#interface-FIELD) | constant | ×3 | ×3 | 16 px text: iOS zooms into smaller inputs on focus | `src/frontend/features/mobile/ui.tsx:21` |
| [`BrowserOnly`](#interface-BrowserOnly) | function | ×1 | ×2 | Renders `children` in the browser only. The phone's screens read this device's storage (drafts, last picks) and… | `src/frontend/features/mobile/ui.tsx:29-32` |

<a id="interface-EmptyNote"></a>

**`EmptyNote`** · `src/frontend/features/mobile/ui.tsx:152-154` · function · ×17 files · ×48 uses

```tsx
export function EmptyNote({ children }: { children: ReactNode })
```

<a id="interface-BottomSheet"></a>

**`BottomSheet`** · `src/frontend/features/mobile/ui.tsx:34-43` · function · ×11 files · ×24 uses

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

**`SectionHeading`** · `src/frontend/features/mobile/ui.tsx:143-150` · function · ×9 files · ×36 uses

```tsx
export function SectionHeading({ children, count }: { children: string; count?: number })
```

<a id="interface-SheetRow"></a>

**`SheetRow`** · `src/frontend/features/mobile/ui.tsx:99-121` · function · ×9 files · ×21 uses

```tsx
export function SheetRow({ icon: Icon, label, detail, selected, danger = false, disabled, onClick, trailing }: {
  icon?: LucideIcon
  label: string
  detail?: string
  /** For a choice: whether it is the current one. */
  selected?: boolean
  danger?: boolean
  disabled?: boolean
  onClick: () => void
  trailing?: ReactNode
})
```

One action or choice of a sheet.

<a id="interface-ICON_BUTTON"></a>

**`ICON_BUTTON`** · `src/frontend/features/mobile/ui.tsx:19` · constant · ×8 files · ×12 uses

```tsx
export const ICON_BUTTON
```

<a id="interface-Segments"></a>

**`Segments`** · `src/frontend/features/mobile/ui.tsx:157-178` · function · ×7 files · ×7 uses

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

<a id="interface-LinkRow"></a>

**`LinkRow`** · `src/frontend/features/mobile/ui.tsx:124-141` · function · ×4 files · ×12 uses

```tsx
export function LinkRow({ href, icon: Icon, label, detail, trailing }: {
  href: string
  icon?: LucideIcon
  label: string
  detail?: ReactNode
  trailing?: ReactNode
})
```

A list row leading to another screen.

<a id="interface-PRIMARY_BUTTON"></a>

**`PRIMARY_BUTTON`** · `src/frontend/features/mobile/ui.tsx:17` · constant · ×4 files · ×6 uses

```tsx
export const PRIMARY_BUTTON
```

<a id="interface-QUIET_BUTTON"></a>

**`QUIET_BUTTON`** · `src/frontend/features/mobile/ui.tsx:18` · constant · ×4 files · ×4 uses

```tsx
export const QUIET_BUTTON
```

<a id="interface-FIELD"></a>

**`FIELD`** · `src/frontend/features/mobile/ui.tsx:21` · constant · ×3 files · ×3 uses

```tsx
export const FIELD
```

16 px text: iOS zooms into smaller inputs on focus

<a id="interface-BrowserOnly"></a>

**`BrowserOnly`** · `src/frontend/features/mobile/ui.tsx:29-32` · function · ×1 files · ×2 uses

```tsx
export function BrowserOnly({ children }: { children: ReactNode })
```

Renders `children` in the browser only. The phone's screens read this device's storage (drafts, last picks) and abilities
(microphone) in their first render, which the prerendered page cannot know.
