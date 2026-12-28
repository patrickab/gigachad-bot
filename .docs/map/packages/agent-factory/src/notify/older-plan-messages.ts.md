# `packages/agent-factory/src/notify/older-plan-messages.ts`

Takeover of the messages that processes of an older release stored by plan name (`messages.send`): each one no…

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/notify/notified.ts`](notified.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`takeOverOlderPlanMessages`](#interface-takeOverOlderPlanMessages) | function | ×1 | ×1 | Posts what waits in the older files. A repository that fails goes to `onError`; its messages come with the next call. | `packages/agent-factory/src/notify/older-plan-messages.ts:123-132` |

<a id="interface-takeOverOlderPlanMessages"></a>

**`takeOverOlderPlanMessages`** · `packages/agent-factory/src/notify/older-plan-messages.ts:123-132` · function · ×1 files · ×1 uses

```ts
export async function takeOverOlderPlanMessages(onError: (error: unknown) => void): Promise<void>
```

Posts what waits in the older files. A repository that fails goes to `onError`; its messages come with the next call.
