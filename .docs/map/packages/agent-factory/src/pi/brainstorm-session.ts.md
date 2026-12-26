# `packages/agent-factory/src/pi/brainstorm-session.ts`

Gives a marked supervisor's Pi session the tool to read and write its brainstorm records.

A brainstorm is the set of records a user and a supervisor agent write together before the factory builds. Once a session opened one, the supervisor side of the Pi extension calls this to register the tool, which is defined with the actions.

Consumes:
- The mark `brainstorm.open` leaves for a session

Provides:
- The supervisor's brainstorm tool registered once per extension instance, only for a marked session

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/supervisor-session.ts`](supervisor-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerBrainstormTools`](#interface-registerBrainstormTools) | function | ×1 | ×2 | Once `origin` is marked, open its brainstorm and register the supervisor's brainstorm tool, once per extension. | `packages/agent-factory/src/pi/brainstorm-session.ts:9-16` |

<a id="interface-registerBrainstormTools"></a>

**`registerBrainstormTools`** · `packages/agent-factory/src/pi/brainstorm-session.ts:9-16` · function · ×1 files · ×2 uses

```ts
export async function registerBrainstormTools(pi: ExtensionAPI, origin: string): Promise<void>
```

Once `origin` is marked, open its brainstorm and register the supervisor's brainstorm tool, once per extension.
