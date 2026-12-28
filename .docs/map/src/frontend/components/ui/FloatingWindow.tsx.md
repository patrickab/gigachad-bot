# `src/frontend/components/ui/FloatingWindow.tsx`

The app's modal window with its shared header, and the animated panel that gives floating windows their look.

Consumes:
- The shared backdrop, which centers the window in the app
- The app's stack of Escape handlers
- Whether the window's tab is the one shown

Provides:
- Closing by Escape or backdrop click, reported to the owner; on a page of a window Escape and the title lead back instead
- Focus moves into the window on open unless a child already took it
- A header with title, the window's controls, maximize and close, which content can also render itself
- The panel alone, for overlays that place it themselves

Facts:
- It is portaled into the document body, so no column or sidebar clips it
- A window the owner closes through `open` fades out, one it unmounts goes at once
- A window hides with its tab instead of unmounting, so it keeps what it holds
- A top-layer window is a browser popover, above every z-index, for one opened from a popover; it gives the focus back when it goes
- The panel fades and grows in over 0.2 s unless reduced motion or the instant flag is set

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](IconButton.tsx.md)
- [`src/frontend/components/ui/ModalBackdrop.tsx`](ModalBackdrop.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)
- [`src/frontend/components/ui/Dialog.tsx`](Dialog.tsx.md)
- [`src/frontend/components/ui/SaveAsModal.tsx`](SaveAsModal.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](snap-view/SnapWindows.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../../features/conversation/composer/DrawingCanvas.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx`](../../features/editor/architecture/RemoveReferenceDialog.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/factory/panel/setup/FactorySetupDialog.tsx`](../../features/factory/panel/setup/FactorySetupDialog.tsx.md)
- [`src/frontend/features/navigation/ClaudeApiKeyDialog.tsx`](../../features/navigation/ClaudeApiKeyDialog.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/features/pi/findings/FindingActions.tsx`](../../features/pi/findings/FindingActions.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/settings/MachinesWindow.tsx`](../../features/settings/MachinesWindow.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../../features/sign-in/SignInDialog.tsx.md)
- [`src/frontend/features/store/StoreWindow.tsx`](../../features/store/StoreWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FloatingWindow`](#interface-FloatingWindow) | function | ×19 | ×40 | Modal overlay with a panel centered in the app window. Backdrop click and Escape call `onClose`. | `src/frontend/components/ui/FloatingWindow.tsx:175-177` |
| [`FloatingPanel`](#interface-FloatingPanel) | function | ×2 | ×4 | A floating window's panel: fades and grows in, instantly under reduced motion or when `isInstant`. | `src/frontend/components/ui/FloatingWindow.tsx:113-142` |
| [`FLOATING_PANEL_CLASS`](#interface-FLOATING_PANEL_CLASS) | constant | ×1 | ×1 | Look of a floating window's panel, shared by `FloatingWindow` and the picker preview. | `src/frontend/components/ui/FloatingWindow.tsx:52` |
| [`WindowHeader`](#interface-WindowHeader) | function | ×1 | ×1 | The header every floating window shares: icon, title, the window's controls, then maximize and close. | `src/frontend/components/ui/FloatingWindow.tsx:79-81` |
| [`WindowHeaderProps`](#interface-WindowHeaderProps) | interface | ×0 | ×0 | What the shared header shows. The window adds maximize and close itself. | `src/frontend/components/ui/FloatingWindow.tsx:14-23` |

<a id="interface-FloatingWindow"></a>

**`FloatingWindow`** · `src/frontend/components/ui/FloatingWindow.tsx:175-177` · function · ×19 files · ×40 uses

```tsx
export function FloatingWindow(props: FloatingWindowProps)
```

Modal overlay with a panel centered in the app window. Backdrop click and Escape call `onClose`.

- A caller says what the window is, never how it looks: there is no class to pass
- Lies in the body, so no column or sidebar clips it, and of two windows the one opened last is on top. Leaves with its tab
- A `dialog` or `form` lies above the other windows, and the window pads its content
- Takes focus on open unless a child already focused itself, so Escape and keys reach it
- The panel fades and grows in, instantly under reduced motion
- Text fields inside are filled by the window: give one a background only to make it seamless (search bar, inline editor)

<a id="interface-FloatingPanel"></a>

**`FloatingPanel`** · `src/frontend/components/ui/FloatingWindow.tsx:113-142` · function · ×2 files · ×4 uses

```tsx
export function FloatingPanel({ children, className, style, ref, onClick, isInstant = false, ...aria }: {
  children?: ReactNode
  className?: string
  style?: MotionStyle
  ref?: Ref<HTMLDivElement>
  onClick?: (event: MouseEvent<HTMLDivElement>) => void
  isInstant?: boolean
  role?: string
  tabIndex?: number
  "aria-modal"?: boolean
  "aria-label"?: string
  "aria-hidden"?: boolean
})
```

A floating window's panel: fades and grows in, instantly under reduced motion or when `isInstant`.

<a id="interface-FLOATING_PANEL_CLASS"></a>

**`FLOATING_PANEL_CLASS`** · `src/frontend/components/ui/FloatingWindow.tsx:52` · constant · ×1 files · ×1 uses

```tsx
export const FLOATING_PANEL_CLASS
```

Look of a floating window's panel, shared by `FloatingWindow` and the picker preview.

<a id="interface-WindowHeader"></a>

**`WindowHeader`** · `src/frontend/components/ui/FloatingWindow.tsx:79-81` · function · ×1 files · ×1 uses

```tsx
export function WindowHeader(props: WindowHeaderProps)
```

The header every floating window shares: icon, title, the window's controls, then maximize and close.

- `FloatingWindow` renders it for a window with a `title`
- Content that owns what the header shows renders it itself. Outside a window it has no close button

<a id="interface-WindowHeaderProps"></a>

**`WindowHeaderProps`** · `src/frontend/components/ui/FloatingWindow.tsx:14-23` · interface · ×0 files · ×0 uses

```tsx
export interface WindowHeaderProps
```

What the shared header shows. The window adds maximize and close itself.
