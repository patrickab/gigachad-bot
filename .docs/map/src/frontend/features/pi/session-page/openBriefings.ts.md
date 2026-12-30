# `src/frontend/features/pi/session-page/openBriefings.ts`

Holds which sessions have their briefing unfolded above the composer.

Provides:
- A shared store of thread ids and the call that opens or closes one

State:
- In memory for the life of the page

## Directory

- [`src/frontend/features/pi/session-page/`](../session-page.md)

## Imports

- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadView.tsx`](../ThreadView.tsx.md)
- [`src/frontend/features/pi/session-page/SessionBriefing.tsx`](SessionBriefing.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`setBriefingOpen`](#interface-setBriefingOpen) | function | ×2 | ×6 |  | `src/frontend/features/pi/session-page/openBriefings.ts:6-10` |
| [`openBriefings`](#interface-openBriefings) | constant | ×1 | ×2 |  | `src/frontend/features/pi/session-page/openBriefings.ts:4` |

<a id="interface-setBriefingOpen"></a>

**`setBriefingOpen`** · `src/frontend/features/pi/session-page/openBriefings.ts:6-10` · function · ×2 files · ×6 uses

```ts
export function setBriefingOpen(threadId: string, isOpen: boolean): void
```

<a id="interface-openBriefings"></a>

**`openBriefings`** · `src/frontend/features/pi/session-page/openBriefings.ts:4` · constant · ×1 files · ×2 uses

```ts
export const openBriefings
```
