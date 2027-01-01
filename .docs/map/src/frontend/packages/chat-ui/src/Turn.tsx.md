# `src/frontend/packages/chat-ui/src/Turn.tsx`

Building blocks of the chat's question-and-answer cards: collapsed preview, expanded view and action buttons.

A turn is one question with its answer. The conversation view assembles these pieces into a card and supplies the content, the open or closed state and the actions.

Consumes:
- `turn.css` for all layout, hover and focus behavior
- The package's clipboard copy and short-lived outcome of a button, for the copy action

Provides:
- A collapsed card (header, tools used, scrollable answer preview) and an expanded one (question and answer regions)
- Copy and fork buttons plus a generic action button for the host's own actions
- A copy button that answers with a check or a failure mark; a failed one stays visible for that moment and is announced to screen readers

Invariants:
- `turn.css` sizes the space kept free on the answer's last line by the region's `data-action-count`, with widths for up to three actions
- Expanded or collapsed is the host's state; the components only report clicks

Facts:
- The strip above the content that collapses the card is pointer-only and hidden from assistive tech; keyboard users have the chevron
- Action clicks do not bubble to the card
- The preview's class name is a contract: the preview-interaction hook finds the scroll region by it

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/CopyFailedAlert.tsx`](CopyFailedAlert.tsx.md)
- [`src/frontend/packages/chat-ui/src/copyText.ts`](copyText.ts.md)
- [`src/frontend/packages/chat-ui/src/useActionFeedback.ts`](useActionFeedback.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnPreview`](#interface-TurnPreview) | function | ×3 | ×4 | Collapsed answer: one row per tool, then the answer in a scrollable surface. A click in it does not expand the card. | `src/frontend/packages/chat-ui/src/Turn.tsx:44-65` |
| [`TurnSurface`](#interface-TurnSurface) | function | ×3 | ×6 | Inset surface inside an expanded card: the answer, or a tool call. | `src/frontend/packages/chat-ui/src/Turn.tsx:68-70` |
| [`CopyAction`](#interface-CopyAction) | function | ×2 | ×1 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:135-145` |
| [`ForkAction`](#interface-ForkAction) | function | ×2 | ×1 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:147-149` |
| [`TurnAction`](#interface-TurnAction) | function | ×2 | ×2 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:112-133` |
| [`TurnCard`](#interface-TurnCard) | function | ×2 | ×2 | Card around one question and its answer. Needs `turn.css`. | `src/frontend/packages/chat-ui/src/Turn.tsx:18-30` |
| [`TurnHeader`](#interface-TurnHeader) | function | ×2 | ×1 | Header of a collapsed turn, a click expands it. | `src/frontend/packages/chat-ui/src/Turn.tsx:33-41` |
| [`TurnRegion`](#interface-TurnRegion) | function | ×2 | ×4 | Content and hover actions for one side of a turn. | `src/frontend/packages/chat-ui/src/Turn.tsx:73-110` |
| [`TurnPreviewTool`](#interface-TurnPreviewTool) | interface | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:10-15` |
| [`TurnRole`](#interface-TurnRole) | type | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:8` |

<a id="interface-TurnPreview"></a>

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/Turn.tsx:44-65` · function · ×3 files · ×4 uses

```tsx
export function TurnPreview({ tools, children }: { tools: TurnPreviewTool[]; children?: ReactNode })
```

Collapsed answer: one row per tool, then the answer in a scrollable surface. A click in it does not expand the card.

<a id="interface-TurnSurface"></a>

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/Turn.tsx:68-70` · function · ×3 files · ×6 uses

```tsx
export function TurnSurface({ children }: { children: ReactNode })
```

Inset surface inside an expanded card: the answer, or a tool call.

<a id="interface-CopyAction"></a>

**`CopyAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:135-145` · function · ×2 files · ×1 uses

```tsx
export function CopyAction({ text, label }: { text: string; label: string })
```

<a id="interface-ForkAction"></a>

**`ForkAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:147-149` · function · ×2 files · ×1 uses

```tsx
export function ForkAction({ label, onFork }: { label: string; onFork: () => void })
```

<a id="interface-TurnAction"></a>

**`TurnAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:112-133` · function · ×2 files · ×2 uses

```tsx
export function TurnAction({ label, icon, onClick, tone }: {
  label: string
  icon: ReactNode
  onClick: () => void
  /** "failed" keeps the action in sight and red. */
  tone?: "danger" | "failed"
})
```

<a id="interface-TurnCard"></a>

**`TurnCard`** · `src/frontend/packages/chat-ui/src/Turn.tsx:18-30` · function · ×2 files · ×2 uses

```tsx
export function TurnCard({ expanded, focused, ref, children }: {
  expanded: boolean
  /** Keyboard focus is on this turn. */
  focused?: boolean
  ref?: Ref<HTMLDivElement>
  children: ReactNode
})
```

Card around one question and its answer. Needs `turn.css`.

<a id="interface-TurnHeader"></a>

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/Turn.tsx:33-41` · function · ×2 files · ×1 uses

```tsx
export function TurnHeader({ label, icon, onExpand, ref }: { label: string; /** Marks a question that is no typed prompt. */ icon?: ReactNode; onExpand: () => void; ref?: Ref<HTMLButtonElement> })
```

Header of a collapsed turn, a click expands it.

<a id="interface-TurnRegion"></a>

**`TurnRegion`** · `src/frontend/packages/chat-ui/src/Turn.tsx:73-110` · function · ×2 files · ×4 uses

```tsx
export function TurnRegion({ role, tail = "text", actions, onCollapse, icon, children }: {
  role: TurnRole
  /** What the content ends in. With "text" the last line of a paragraph also holds the actions. */
  tail?: "text" | "activity"
  actions?: ReactNode
  onCollapse?: () => void
  /** Marks a question that is no typed prompt. */
  icon?: ReactNode
  children: ReactNode
})
```

Content and hover actions for one side of a turn.

<a id="interface-TurnPreviewTool"></a>

**`TurnPreviewTool`** · `src/frontend/packages/chat-ui/src/Turn.tsx:10-15` · interface · ×0 files · ×0 uses

```tsx
export interface TurnPreviewTool
```

<a id="interface-TurnRole"></a>

**`TurnRole`** · `src/frontend/packages/chat-ui/src/Turn.tsx:8` · type · ×0 files · ×0 uses

```tsx
export type TurnRole
```
