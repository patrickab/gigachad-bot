# `src/frontend/features/pi/findings/fixMessage.ts`

Writes the message that asks an agent to fix chosen findings, naming only their numbers.

The user adds how to fix and sends it; the agent reads and closes the findings itself.

Consumes:
- The `memory-store exploration list` and `settle` commands, which the message tells the agent to run

Provides:
- One request line per exploration with its finding numbers, then how to read and settle them

Facts:
- Numbers are grouped per exploration because they are unique only within one

## Directory

- [`src/frontend/features/pi/findings/`](../findings.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/findings/FindingActions.tsx`](FindingActions.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fixMessage`](#interface-fixMessage) | function | ×1 | ×1 | One line per exploration, as a number is only unique within its own. | `src/frontend/features/pi/findings/fixMessage.ts:6-15` |

<a id="interface-fixMessage"></a>

**`fixMessage`** · `src/frontend/features/pi/findings/fixMessage.ts:6-15` · function · ×1 files · ×1 uses

```ts
export function fixMessage(findings: readonly FindingRef[]): string
```

One line per exploration, as a number is only unique within its own.
