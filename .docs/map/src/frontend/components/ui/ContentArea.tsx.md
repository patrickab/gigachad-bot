# `src/frontend/components/ui/ContentArea.tsx`

Tracks where the visible main content is, so dialogs and floating controls center on it, not on the window.

With sidebars open the window's middle is not the content's middle. Each workspace registers its content region here and overlays ask for the distance to its edges.

Consumes:
- Content regions registered by workspaces and by nested panes, which narrow the area

Provides:
- Left and right insets of the shown content area, kept current through resizes, sidebar drags and tab switches
- No insets when no area is registered, so overlays fall back to the viewport

Invariants:
- Areas without a layout box or inside an inert tab are ignored

State:
- The registered elements live in the provider's React state

Facts:
- With several shown areas the first one that contains no other wins
- Insets are measured against the anchor's offset parent; a fixed anchor has none and is measured against the viewport

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/components/ui/ModalBackdrop.tsx`](ModalBackdrop.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContentAreaProvider`](#interface-ContentAreaProvider) | function | ×1 | ×2 | Collect content areas, the regions overlays and floating controls center on. | `src/frontend/components/ui/ContentArea.tsx:24-32` |
| [`useContentAreaRef`](#interface-useContentAreaRef) | function | ×1 | ×1 | Ref callback that registers its element as a content area. | `src/frontend/components/ui/ContentArea.tsx:35-38` |
| [`useContentInsets`](#interface-useContentInsets) | function | ×1 | ×1 | Insets of the shown innermost content area within `anchor`'s containing block, the viewport for fixed elements. | `src/frontend/components/ui/ContentArea.tsx:53-77` |
| [`ContentInsets`](#interface-ContentInsets) | interface | ×0 | ×0 | Horizontal distance in px from a containing block's edges to the content area's edges. | `src/frontend/components/ui/ContentArea.tsx:6-9` |

<a id="interface-ContentAreaProvider"></a>

**`ContentAreaProvider`** · `src/frontend/components/ui/ContentArea.tsx:24-32` · function · ×1 files · ×2 uses

```tsx
export function ContentAreaProvider({ children }: { children: ReactNode })
```

Collect content areas, the regions overlays and floating controls center on.

- Each workspace's `main` registers, a nested pane (e.g. a PDF beside its chat) narrows it
- Hidden and inert (outgoing tab) areas are skipped, without any area overlays center on the viewport

<a id="interface-useContentAreaRef"></a>

**`useContentAreaRef`** · `src/frontend/components/ui/ContentArea.tsx:35-38` · function · ×1 files · ×1 uses

```tsx
export function useContentAreaRef(): ((area: HTMLElement | null) => (() => void) | undefined) | undefined
```

Ref callback that registers its element as a content area.

<a id="interface-useContentInsets"></a>

**`useContentInsets`** · `src/frontend/components/ui/ContentArea.tsx:53-77` · function · ×1 files · ×1 uses

```tsx
export function useContentInsets(anchor: HTMLElement | null): ContentInsets | undefined
```

Insets of the shown innermost content area within `anchor`'s containing block, the viewport for fixed elements.

<a id="interface-ContentInsets"></a>

**`ContentInsets`** · `src/frontend/components/ui/ContentArea.tsx:6-9` · interface · ×0 files · ×0 uses

```tsx
export interface ContentInsets
```

Horizontal distance in px from a containing block's edges to the content area's edges.
