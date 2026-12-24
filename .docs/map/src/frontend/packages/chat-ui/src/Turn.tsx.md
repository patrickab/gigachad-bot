# `src/frontend/packages/chat-ui/src/Turn.tsx`

Building blocks of the chat's question-and-answer cards: collapsed preview, expanded view and action buttons.

A turn is one question with its answer. The conversation view assembles these pieces into a card and supplies the content, the open or closed state and the actions.

Consumes:
- `turn.css` for all layout, hover and focus behavior

Provides:
- A collapsed card (header, tools used, scrollable answer preview) and an expanded one (question and answer regions)
- Copy and fork buttons plus a generic action button for the host's own actions

Invariants:
- The action button and gap sizes here equal those in `turn.css`: they compute the space kept free on the answer's last line
- Expanded or collapsed is the host's state; the components only report clicks

Facts:
- The strip above the content that collapses the card is pointer-only and hidden from assistive tech; keyboard users have the chevron
- Action clicks do not bubble to the card
- The preview's class name is a contract: the preview-interaction hook finds the scroll region by it

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/useCopyFeedback.ts`](useCopyFeedback.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TurnPreview`](#interface-TurnPreview) | function | ×3 | ×4 | Collapsed answer: one row per tool, then the answer in a scrollable surface that never toggles the card. | `src/frontend/packages/chat-ui/src/Turn.tsx:45-66` |
| [`TurnSurface`](#interface-TurnSurface) | function | ×3 | ×6 | Inset surface inside an expanded card: the answer, or a tool call. | `src/frontend/packages/chat-ui/src/Turn.tsx:69-71` |
| [`CopyAction`](#interface-CopyAction) | function | ×2 | ×1 | Copy `text` as markdown, confirmed by a check mark. | `src/frontend/packages/chat-ui/src/Turn.tsx:143-146` |
| [`ForkAction`](#interface-ForkAction) | function | ×2 | ×1 | Start a new session or branch from this point. | `src/frontend/packages/chat-ui/src/Turn.tsx:149-151` |
| [`TurnAction`](#interface-TurnAction) | function | ×2 | ×1 | Icon button in a region's action row. | `src/frontend/packages/chat-ui/src/Turn.tsx:120-140` |
| [`TurnCard`](#interface-TurnCard) | function | ×2 | ×2 | Card around one question and its answer. Pair with `turn.css`. | `src/frontend/packages/chat-ui/src/Turn.tsx:19-31` |
| [`TurnHeader`](#interface-TurnHeader) | function | ×2 | ×1 | Collapsed header: `icon` (a question that is no typed prompt), one-line label and the expand chevron. | `src/frontend/packages/chat-ui/src/Turn.tsx:34-42` |
| [`TurnRegion`](#interface-TurnRegion) | function | ×2 | ×4 | Content and hover actions for one side of a turn. | `src/frontend/packages/chat-ui/src/Turn.tsx:81-117` |
| [`TurnPreviewTool`](#interface-TurnPreviewTool) | interface | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:11-16` |
| [`TurnRole`](#interface-TurnRole) | type | ×0 | ×0 |  | `src/frontend/packages/chat-ui/src/Turn.tsx:9` |

<a id="interface-TurnPreview"></a>

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/Turn.tsx:45-66` · function · ×3 files · ×4 uses

```tsx
export function TurnPreview({ tools, children }: { tools: TurnPreviewTool[]; children?: ReactNode })
```

Collapsed answer: one row per tool, then the answer in a scrollable surface that never toggles the card.

<a id="interface-TurnSurface"></a>

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/Turn.tsx:69-71` · function · ×3 files · ×6 uses

```tsx
export function TurnSurface({ children }: { children: ReactNode })
```

Inset surface inside an expanded card: the answer, or a tool call.

<a id="interface-CopyAction"></a>

**`CopyAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:143-146` · function · ×2 files · ×1 uses

```tsx
export function CopyAction({ text, label }: { text: string; label: string })
```

Copy `text` as markdown, confirmed by a check mark.

<a id="interface-ForkAction"></a>

**`ForkAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:149-151` · function · ×2 files · ×1 uses

```tsx
export function ForkAction({ label, onFork }: { label: string; onFork: () => void })
```

Start a new session or branch from this point.

<a id="interface-TurnAction"></a>

**`TurnAction`** · `src/frontend/packages/chat-ui/src/Turn.tsx:120-140` · function · ×2 files · ×1 uses

```tsx
export function TurnAction({ label, icon, onClick, tone }: {
  label: string
  icon: ReactNode
  onClick: () => void
  tone?: "danger"
})
```

Icon button in a region's action row.

<a id="interface-TurnCard"></a>

**`TurnCard`** · `src/frontend/packages/chat-ui/src/Turn.tsx:19-31` · function · ×2 files · ×2 uses

```tsx
export function TurnCard({ expanded, focused, ref, children }: {
  expanded: boolean
  /** Keyboard focus is on this turn. */
  focused?: boolean
  ref?: Ref<HTMLDivElement>
  children: ReactNode
})
```

Card around one question and its answer. Pair with `turn.css`.

<a id="interface-TurnHeader"></a>

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/Turn.tsx:34-42` · function · ×2 files · ×1 uses

```tsx
export function TurnHeader({ label, icon, onExpand, ref }: { label: string; icon?: ReactNode; onExpand: () => void; ref?: Ref<HTMLButtonElement> })
```

Collapsed header: `icon` (a question that is no typed prompt), one-line label and the expand chevron.

<a id="interface-TurnRegion"></a>

**`TurnRegion`** · `src/frontend/packages/chat-ui/src/Turn.tsx:81-117` · function · ×2 files · ×4 uses

```tsx
export function TurnRegion({ role, tail = "text", actions, onCollapse, icon, children }: {
  role: TurnRole
  tail?: "text" | "activity"
  actions?: ReactNode
  onCollapse?: () => void
  icon?: ReactNode
  children: ReactNode
})
```

Content and hover actions for one side of a turn.

- `tail="text"`: the content may end in a paragraph, whose last line then also holds the actions
- `onCollapse`: makes the strip above the content and the chevron collapse the turn, the content stays selectable
- `icon` marks a question that is no typed prompt
- A question's actions stand under the chevron, an answer's below its content

<a id="interface-TurnPreviewTool"></a>

**`TurnPreviewTool`** · `src/frontend/packages/chat-ui/src/Turn.tsx:11-16` · interface · ×0 files · ×0 uses

```tsx
export interface TurnPreviewTool
```

<a id="interface-TurnRole"></a>

**`TurnRole`** · `src/frontend/packages/chat-ui/src/Turn.tsx:9` · type · ×0 files · ×0 uses

```tsx
export type TurnRole
```
