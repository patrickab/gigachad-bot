# `src/frontend/components/ui/FloatingWindow.tsx`

A large modal window floating over the app, and the animated panel that gives floating windows their look.

Consumes:
- The shared backdrop, which centers it in the app window
- The app's stack of Escape handlers

Provides:
- Closing by Escape or backdrop click, reported to the owner
- Focus moves into the window on open unless a child already took it
- The panel alone, for overlays such as the picker preview that place it themselves

Facts:
- The panel fades and grows in over 0.2 s unless reduced motion or the instant flag is set
- Mounted means open: there is no open prop, and the exit animation needs a presence wrapper
- Rendered in place, not in a portal: inside a containing block the caller must portal it

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/ModalBackdrop.tsx`](ModalBackdrop.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](snap-view/SnapWindows.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/factory/AgentWindow.tsx`](../../features/factory/AgentWindow.tsx.md)
- [`src/frontend/features/memory/MemoryWindow.tsx`](../../features/memory/MemoryWindow.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/schedules/ScheduleWindow.tsx`](../../features/schedules/ScheduleWindow.tsx.md)
- [`src/frontend/features/settings/MachinesWindow.tsx`](../../features/settings/MachinesWindow.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](../../features/settings/PromptEditor.tsx.md)
- [`src/frontend/features/store/StoreWindow.tsx`](../../features/store/StoreWindow.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FloatingWindow`](#interface-FloatingWindow) | function | ×11 | ×22 | Modal overlay with a panel centered in the app window. Backdrop click and Escape call `onClose`. | `src/frontend/components/ui/FloatingWindow.tsx:59-82` |
| [`FloatingPanel`](#interface-FloatingPanel) | function | ×2 | ×4 | A floating window's panel: fades and grows in, instantly under reduced motion or when `isInstant`. | `src/frontend/components/ui/FloatingWindow.tsx:22-51` |
| [`FLOATING_PANEL_CLASS`](#interface-FLOATING_PANEL_CLASS) | constant | ×1 | ×1 | Look of a floating window's panel, shared by `FloatingWindow` and the picker preview. | `src/frontend/components/ui/FloatingWindow.tsx:19` |

<a id="interface-FloatingWindow"></a>

**`FloatingWindow`** · `src/frontend/components/ui/FloatingWindow.tsx:59-82` · function · ×11 files · ×22 uses

```tsx
export function FloatingWindow({ children, onClose, label, overlayClassName, panelClassName }: FloatingWindowProps)
```

Modal overlay with a panel centered in the app window. Backdrop click and Escape call `onClose`.

- Takes focus on open unless a child already focused itself, so Escape and keys reach it
- The panel fades and grows in, instantly under reduced motion

<a id="interface-FloatingPanel"></a>

**`FloatingPanel`** · `src/frontend/components/ui/FloatingWindow.tsx:22-51` · function · ×2 files · ×4 uses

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

**`FLOATING_PANEL_CLASS`** · `src/frontend/components/ui/FloatingWindow.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const FLOATING_PANEL_CLASS
```

Look of a floating window's panel, shared by `FloatingWindow` and the picker preview.
