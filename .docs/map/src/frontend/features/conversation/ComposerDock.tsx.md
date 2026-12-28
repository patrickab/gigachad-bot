# `src/frontend/features/conversation/ComposerDock.tsx`

Floats the message box over its conversation: at the bottom, or lifted under a greeting while it is empty.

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
| [`ComposerDock`](#interface-ComposerDock) | function | ×3 | ×6 | The composer `children` floating in `dock`'s column; every box in it must set `pointer-events-auto`. `animate` eases… | `src/frontend/features/conversation/ComposerDock.tsx:60-79` |
| [`useComposerDock`](#interface-useComposerDock) | function | ×3 | ×3 | The layout of a conversation's floating composer; `empty` lifts it under the greeting and anchors the ambient backdrop… | `src/frontend/features/conversation/ComposerDock.tsx:31-57` |
| [`ComposerDockLayout`](#interface-ComposerDockLayout) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/ComposerDock.tsx:17-25` |

<a id="interface-ComposerDock"></a>

**`ComposerDock`** · `src/frontend/features/conversation/ComposerDock.tsx:60-79` · function · ×3 files · ×6 uses

```tsx
export function ComposerDock({ dock, animate = false, children }: { dock: ComposerDockLayout; animate?: boolean; children: ReactNode })
```

The composer `children` floating in `dock`'s column; every box in it must set `pointer-events-auto`. `animate` eases its move.

<a id="interface-useComposerDock"></a>

**`useComposerDock`** · `src/frontend/features/conversation/ComposerDock.tsx:31-57` · function · ×3 files · ×3 uses

```tsx
export function useComposerDock(empty: boolean): ComposerDockLayout
```

The layout of a conversation's floating composer; `empty` lifts it under the greeting and anchors the ambient backdrop to it.
A conversation still loading must not count as `empty`.

<a id="interface-ComposerDockLayout"></a>

**`ComposerDockLayout`** · `src/frontend/features/conversation/ComposerDock.tsx:17-25` · interface · ×0 files · ×0 uses

```tsx
export interface ComposerDockLayout
```
