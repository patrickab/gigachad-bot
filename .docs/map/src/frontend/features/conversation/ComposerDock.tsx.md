# `src/frontend/features/conversation/ComposerDock.tsx`

Floats the message box over its conversation, raised under a greeting while the conversation is empty.

Consumes:
- The measured sizes of the conversation column and the message box
- The ambient background (`deepfocus-ambient`), whose horizon and light are anchored to the raised box

Provides:
- The padding the scrolling turns need so the last one clears the message box
- The greeting shows only once the raised position is measured, so it never flashes at the bottom

Invariants:
- The column given to `mountColumn` is `relative` and as tall as the conversation's area
- The dock ignores pointer events, so every box inside it sets `pointer-events-auto`
- A conversation that is still loading must not be passed as empty

Facts:
- The message box's height keeps its last value while hidden, so a returning tab does not jump
- The column's height is measured only while the conversation is empty: each change of it renders the conversation's view
- The elements are held in state through callback refs, not ref objects, because the layout is read during render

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
| [`ComposerDock`](#interface-ComposerDock) | function | ×3 | ×6 | The composer `children` floating in `dock`'s column; every box in it must set `pointer-events-auto`. `animate` eases… | `src/frontend/features/conversation/ComposerDock.tsx:59-78` |
| [`useComposerDock`](#interface-useComposerDock) | function | ×3 | ×3 | The layout of a conversation's floating composer; `empty` lifts it under the greeting and anchors the ambient backdrop… | `src/frontend/features/conversation/ComposerDock.tsx:31-56` |
| [`ComposerDockLayout`](#interface-ComposerDockLayout) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/ComposerDock.tsx:17-25` |

<a id="interface-ComposerDock"></a>

**`ComposerDock`** · `src/frontend/features/conversation/ComposerDock.tsx:59-78` · function · ×3 files · ×6 uses

```tsx
export function ComposerDock({ dock, animate = false, children }: { dock: ComposerDockLayout; animate?: boolean; children: ReactNode })
```

The composer `children` floating in `dock`'s column; every box in it must set `pointer-events-auto`. `animate` eases its move.

<a id="interface-useComposerDock"></a>

**`useComposerDock`** · `src/frontend/features/conversation/ComposerDock.tsx:31-56` · function · ×3 files · ×3 uses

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
