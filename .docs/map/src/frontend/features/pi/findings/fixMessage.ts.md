# `src/frontend/features/pi/findings/fixMessage.ts`

The message that asks the agent to fix findings of the Findings panel, as Markdown for the user to read and send.

## Directory

- [`src/frontend/features/pi/findings/`](../findings.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/pi/findings/FindingActions.tsx`](FindingActions.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fixMessage`](#interface-fixMessage) | function | ×1 | ×1 | One message for all `findings`, in their order. | `src/frontend/features/pi/findings/fixMessage.ts:9-12` |

<a id="interface-fixMessage"></a>

**`fixMessage`** · `src/frontend/features/pi/findings/fixMessage.ts:9-12` · function · ×1 files · ×1 uses

```ts
export function fixMessage(findings: readonly FindingDetails[]): string
```

One message for all `findings`, in their order.
