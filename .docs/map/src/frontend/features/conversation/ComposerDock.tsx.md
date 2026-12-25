# `src/frontend/features/conversation/ComposerDock.tsx`

Floats the message box of a chat or agent thread over its conversation: at the bottom, or lifted under a greeting while…

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/hooks/useElementSize.ts`](../../hooks/useElementSize.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ComposerDock`](#interface-ComposerDock) | function | ×3 | ×6 | The composer `children` floating at the bottom of `dock`'s column, with the greeting above it while lifted. The dock… | `src/frontend/features/conversation/ComposerDock.tsx:68-87` |
| [`useComposerDock`](#interface-useComposerDock) | function | ×3 | ×3 | The layout of a conversation column's floating composer, shared by chats and Pi sessions. | `src/frontend/features/conversation/ComposerDock.tsx:39-65` |
| [`ComposerDockLayout`](#interface-ComposerDockLayout) | interface | ×0 | ×0 | Where a conversation column's floating composer sits, from `useComposerDock`. | `src/frontend/features/conversation/ComposerDock.tsx:21-30` |

<a id="interface-ComposerDock"></a>

**`ComposerDock`** · `src/frontend/features/conversation/ComposerDock.tsx:68-87` · function · ×3 files · ×6 uses

```tsx
export function ComposerDock({ dock, animate = false, children }: { dock: ComposerDockLayout; animate?: boolean; children: ReactNode })
```

The composer `children` floating at the bottom of `dock`'s column, with the greeting above it while lifted. The dock takes no pointer events itself: every box in it sets `pointer-events-auto`. `animate` eases its move to the bottom (a first send).

<a id="interface-useComposerDock"></a>

**`useComposerDock`** · `src/frontend/features/conversation/ComposerDock.tsx:39-65` · function · ×3 files · ×3 uses

```tsx
export function useComposerDock(empty: boolean): ComposerDockLayout
```

The layout of a conversation column's floating composer, shared by chats and Pi sessions.

- The turns scroll on under the composer, `paddingBottom` keeps the last one clear of it, also while the composer is hidden
- A conversation known to be `empty` lifts the composer to just below the column's middle, under the greeting. A loading one keeps it at the bottom
- A lifted composer anchors the ambient backdrop's scene: the horizon just below its box, the light behind the box's middle

<a id="interface-ComposerDockLayout"></a>

**`ComposerDockLayout`** · `src/frontend/features/conversation/ComposerDock.tsx:21-30` · interface · ×0 files · ×0 uses

```tsx
export interface ComposerDockLayout
```

Where a conversation column's floating composer sits, from `useComposerDock`.
