# `src/frontend/components/ui/SessionCard.tsx`

What a list shows of one session, an agent's or a chat's: its title, state, place and age.

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPicker.tsx`](../../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../../features/pi/SessionInbox.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionCard`](#interface-SessionCard) | function | ×4 | ×4 |  | `src/frontend/components/ui/SessionCard.tsx:24-48` |
| [`SESSION_TEXT_WIDTH`](#interface-SESSION_TEXT_WIDTH) | constant | ×2 | ×2 | Widest a spacious card's lines get, one value so their edges line up. | `src/frontend/components/ui/SessionCard.tsx:7` |
| [`SessionCardProps`](#interface-SessionCardProps) | interface | ×0 | ×0 |  | `src/frontend/components/ui/SessionCard.tsx:9-22` |

<a id="interface-SessionCard"></a>

**`SessionCard`** · `src/frontend/components/ui/SessionCard.tsx:24-48` · function · ×4 files · ×4 uses

```tsx
export function SessionCard({ density, title, mark, place, at, now, snippet }: SessionCardProps)
```

<a id="interface-SESSION_TEXT_WIDTH"></a>

**`SESSION_TEXT_WIDTH`** · `src/frontend/components/ui/SessionCard.tsx:7` · constant · ×2 files · ×2 uses

```tsx
export const SESSION_TEXT_WIDTH
```

Widest a spacious card's lines get, one value so their edges line up.

<a id="interface-SessionCardProps"></a>

**`SessionCardProps`** · `src/frontend/components/ui/SessionCard.tsx:9-22` · interface · ×0 files · ×0 uses

```tsx
export interface SessionCardProps
```
