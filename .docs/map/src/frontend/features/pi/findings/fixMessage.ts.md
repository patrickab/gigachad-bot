# `src/frontend/features/pi/findings/fixMessage.ts`

The message that asks the agent to fix findings of the findings overview, for the user to add how and to send.

## Directory

- [`src/frontend/features/pi/findings/`](../findings.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/findings/FindingActions.tsx`](FindingActions.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fixMessage`](#interface-fixMessage) | function | ×1 | ×1 | One message for all `findings`, one line per exploration, as a number is only unique within its own. | `src/frontend/features/pi/findings/fixMessage.ts:6-15` |

<a id="interface-fixMessage"></a>

**`fixMessage`** · `src/frontend/features/pi/findings/fixMessage.ts:6-15` · function · ×1 files · ×1 uses

```ts
export function fixMessage(findings: readonly FindingRef[]): string
```

One message for all `findings`, one line per exploration, as a number is only unique within its own.
