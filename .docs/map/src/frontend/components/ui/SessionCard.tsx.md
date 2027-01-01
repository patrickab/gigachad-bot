# `src/frontend/components/ui/SessionCard.tsx`

Entry of one agent session or chat in a picker: state, title, age and place or search snippet.

Provides:
- The two-line session entry and its text width

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPicker.tsx`](../../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../features/pi/PiSessionPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionCard`](#interface-SessionCard) | function | ×3 | ×3 |  | `src/frontend/components/ui/SessionCard.tsx:22-38` |
| [`SESSION_TEXT_WIDTH`](#interface-SESSION_TEXT_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/components/ui/SessionCard.tsx:5` |
| [`SessionCardProps`](#interface-SessionCardProps) | interface | ×0 | ×0 |  | `src/frontend/components/ui/SessionCard.tsx:7-20` |

<a id="interface-SessionCard"></a>

**`SessionCard`** · `src/frontend/components/ui/SessionCard.tsx:22-38` · function · ×3 files · ×3 uses

```tsx
export function SessionCard({ title, mark, isUnread = false, place, at, now, snippet }: SessionCardProps)
```

<a id="interface-SESSION_TEXT_WIDTH"></a>

**`SESSION_TEXT_WIDTH`** · `src/frontend/components/ui/SessionCard.tsx:5` · constant · ×2 files · ×2 uses

```tsx
export const SESSION_TEXT_WIDTH
```

<a id="interface-SessionCardProps"></a>

**`SessionCardProps`** · `src/frontend/components/ui/SessionCard.tsx:7-20` · interface · ×0 files · ×0 uses

```tsx
export interface SessionCardProps
```
