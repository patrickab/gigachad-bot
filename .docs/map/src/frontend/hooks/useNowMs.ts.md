# `src/frontend/hooks/useNowMs.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imported by

- [`src/frontend/features/chat/ChatPicker.tsx`](../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/chat/toolRun.tsx`](../features/chat/toolRun.tsx.md)
- [`src/frontend/features/pi/DecideInbox.tsx`](../features/pi/DecideInbox.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PlanTree.tsx`](../features/pi/PlanTree.tsx.md)
- [`src/frontend/features/pi/SubagentRoster.tsx`](../features/pi/SubagentRoster.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useNowMs`](#interface-useNowMs) | function | ×6 | ×6 | Current time in ms, renewed every `intervalMs` while `active` (by default every minute, so rows age without a refetch). | `src/frontend/hooks/useNowMs.ts:6-14` |

<a id="interface-useNowMs"></a>

**`useNowMs`** · `src/frontend/hooks/useNowMs.ts:6-14` · function · ×6 files · ×6 uses

```ts
export function useNowMs(intervalMs = 60_000, active = true): number
```

Current time in ms, renewed every `intervalMs` while `active` (by default every minute, so rows age without a refetch).
