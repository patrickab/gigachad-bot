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
- [`src/frontend/features/settings/VaultAccessWindow.tsx`](../../features/settings/VaultAccessWindow.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../../features/sign-in/SignInDialog.tsx.md)
- [`src/frontend/features/store/StoreWindow.tsx`](../../features/store/StoreWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FloatingWindow`](#interface-FloatingWindow) | function | ×20 | ×44 | A modal window centered over the app; a click beside it and Escape call `onClose`. | `src/frontend/components/ui/FloatingWindow.tsx:161-163` |
| [`FloatingPanel`](#interface-FloatingPanel) | function | ×2 | ×4 | A floating window's panel: fades and grows in, instantly under reduced motion or when `isInstant`. | `src/frontend/components/ui/FloatingWindow.tsx:101-130` |
| [`FLOATING_PANEL_CLASS`](#interface-FLOATING_PANEL_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/FloatingWindow.tsx:49` |
| [`WindowHeader`](#interface-WindowHeader) | function | ×1 | ×1 | The header of a floating window, for content that decides itself what it shows. Outside a window it has no close button. | `src/frontend/components/ui/FloatingWindow.tsx:68-70` |
| [`WindowHeaderProps`](#interface-WindowHeaderProps) | interface | ×0 | ×0 |  | `src/frontend/components/ui/FloatingWindow.tsx:14-22` |

<a id="interface-FloatingWindow"></a>

**`FloatingWindow`** · `src/frontend/components/ui/FloatingWindow.tsx:161-163` · function · ×20 files · ×44 uses

```tsx
export function FloatingWindow(props: FloatingWindowProps)
```

A modal window centered over the app; a click beside it and Escape call `onClose`.

- Hides with its tab and keeps its state
- Takes the focus on open unless a child already has it
- A `dialog` or `form` lies above the other windows and pads its content
- Gives the text fields inside a background, unless they have one

<a id="interface-FloatingPanel"></a>

**`FloatingPanel`** · `src/frontend/components/ui/FloatingWindow.tsx:101-130` · function · ×2 files · ×4 uses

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

**`FLOATING_PANEL_CLASS`** · `src/frontend/components/ui/FloatingWindow.tsx:49` · constant · ×1 files · ×1 uses

```tsx
export const FLOATING_PANEL_CLASS
```

<a id="interface-WindowHeader"></a>

**`WindowHeader`** · `src/frontend/components/ui/FloatingWindow.tsx:68-70` · function · ×1 files · ×1 uses

```tsx
export function WindowHeader(props: WindowHeaderProps)
```

The header of a floating window, for content that decides itself what it shows. Outside a window it has no close button.

<a id="interface-WindowHeaderProps"></a>

**`WindowHeaderProps`** · `src/frontend/components/ui/FloatingWindow.tsx:14-22` · interface · ×0 files · ×0 uses

```tsx
export interface WindowHeaderProps
```
