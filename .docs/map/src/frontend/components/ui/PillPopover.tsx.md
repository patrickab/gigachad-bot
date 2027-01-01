# `src/frontend/components/ui/PillPopover.tsx`

A pill-shaped button that opens an animated panel above or below it; the base of the app's pickers.

The command picker, the popover selector and the agent feature's own popovers build on it. The panel can live in place or be moved to the page body, for pickers whose dimmed page must lie under it.

Consumes:
- The trigger's position in the window, measured on open and on resize, for a panel in the page body
- The app's stack of Escape layers, so that an open popover closes before a dialog around it
- The browser's top layer, for a panel that stays in place

Provides:
- Open state owned by the caller, so content can close its own panel
- Focus inside a closing panel returns to the trigger
- The raised card look for anything shown beside a panel
- Escape closes only the open popover wherever the focus is; pressed on the trigger or in the panel, also one in the page body, the key handlers there have it first

Invariants:
- A docked panel gets no position here: the caller places it, by classes or, as the command picker's preview does, by styles set on the panel

Facts:
- Centered alignment is allowed only for a panel placed at the trigger in the page body, which the prop types enforce
- A centered panel is placed twice: its width is known only after it has mounted
- Scrolling does not move a panel in the page body: only opening and resizing measure again
- A field in the panel keeps Escape for itself by stopping the key in its own handler

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/MenuPopover.tsx`](MenuPopover.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useIsHydrated.ts`](../../hooks/useIsHydrated.ts.md)
- [`src/frontend/hooks/useTopLayer.ts`](../../hooks/useTopLayer.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)
- [`src/frontend/components/ui/PopoverSelector.tsx`](PopoverSelector.tsx.md)
- [`src/frontend/features/factory/panel/FactoryRelease.tsx`](../../features/factory/panel/FactoryRelease.tsx.md)
- [`src/frontend/features/navigation/ClaudeAccounts.tsx`](../../features/navigation/ClaudeAccounts.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/pi/AgentPicker.tsx`](../../features/pi/AgentPicker.tsx.md)
- [`src/frontend/features/pi/ContextUsagePopover.tsx`](../../features/pi/ContextUsagePopover.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../../features/pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/ThreadSubagents.tsx`](../../features/pi/ThreadSubagents.tsx.md)
- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../../features/pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/store/AddConnector.tsx`](../../features/store/AddConnector.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`usePillPopover`](#interface-usePillPopover) | function | ×10 | ×10 | Open state of a `PillPopover`: a press outside its trigger and panel or Escape closes it, closing puts focus inside the… | `src/frontend/components/ui/PillPopover.tsx:43-62` |
| [`PillPopover`](#interface-PillPopover) | function | ×9 | ×18 | Pill trigger toggling an animated panel above or below it, `children` fill the panel. | `src/frontend/components/ui/PillPopover.tsx:83-168` |
| [`surfaceClass`](#interface-surfaceClass) | constant | ×2 | ×2 | Raised card look shared by the panel and anything shown beside it. | `src/frontend/components/ui/PillPopover.tsx:16` |
| [`PillPopoverState`](#interface-PillPopoverState) | interface | ×1 | ×1 |  | `src/frontend/components/ui/PillPopover.tsx:33-40` |
| [`centredPanelLeft`](#interface-centredPanelLeft) | function | ×0 | ×0 | Left edge centring a panel on `anchorCenter`, clamped inside the viewport. | `src/frontend/components/ui/PillPopover.tsx:28-31` |

<a id="interface-usePillPopover"></a>

**`usePillPopover`** · `src/frontend/components/ui/PillPopover.tsx:43-62` · function · ×10 files · ×10 uses

```tsx
export function usePillPopover(onClose: () => void = closeNothing): PillPopoverState
```

Open state of a `PillPopover`: a press outside its trigger and panel or Escape closes it, closing puts focus inside the panel back on the trigger, then runs `onClose`.

<a id="interface-PillPopover"></a>

**`PillPopover`** · `src/frontend/components/ui/PillPopover.tsx:83-168` · function · ×9 files · ×18 uses

```tsx
export function PillPopover({
  popover, triggerLabel, triggerContent, triggerClassName, disabled, label, placement = "above", align = "start", panelClassName, onKeyDown, portal, children,
}: PanelPlacement & {
  popover: PillPopoverState
  /** Accessible name of the trigger, `label` that of the panel. */
  triggerLabel: string
  triggerContent: ReactNode
  triggerClassName?: string
  disabled?: boolean
  label: string
  placement?: "above" | "below"
  panelClassName?: string
  /** Keys pressed on the trigger or inside the panel. */
  onKeyDown?: (event: KeyboardEvent<HTMLDivElement>) => void
  children: ReactNode
})
```

Pill trigger toggling an animated panel above or below it, `children` fill the panel.

<a id="interface-surfaceClass"></a>

**`surfaceClass`** · `src/frontend/components/ui/PillPopover.tsx:16` · constant · ×2 files · ×2 uses

```tsx
export const surfaceClass
```

Raised card look shared by the panel and anything shown beside it.

<a id="interface-PillPopoverState"></a>

**`PillPopoverState`** · `src/frontend/components/ui/PillPopover.tsx:33-40` · interface · ×1 files · ×1 uses

```tsx
export interface PillPopoverState
```

<a id="interface-centredPanelLeft"></a>

**`centredPanelLeft`** · `src/frontend/components/ui/PillPopover.tsx:28-31` · function · ×0 files · ×0 uses

```tsx
export function centredPanelLeft(anchorCenter: number, panelWidth: number, viewportWidth: number, margin = VIEWPORT_MARGIN_PX): number
```

Left edge centring a panel on `anchorCenter`, clamped inside the viewport.
