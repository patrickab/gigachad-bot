# `packages/agent-factory/src/task/coder-tools.ts`

The declarations of a coder's `factory_ask_supervisor` and `factory_note`: what Pi's registration…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/decision-ask.ts`](../base/decision-ask.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AskTurnEnd`](#interface-AskTurnEnd) | interface | ×2 | ×2 | How a host's ask ends the turn, in the words of the tool's description, prompt snippet and answer. | `packages/agent-factory/src/task/coder-tools.ts:11-15` |
| [`NOTE_TOOL`](#interface-NOTE_TOOL) | constant | ×2 | ×4 |  | `packages/agent-factory/src/task/coder-tools.ts:36-54` |
| [`askRecordedAnswer`](#interface-askRecordedAnswer) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/coder-tools.ts:34` |
| [`askSupervisorTool`](#interface-askSupervisorTool) | constant | ×2 | ×2 |  | `packages/agent-factory/src/task/coder-tools.ts:17-32` |
| [`handedOverAnswer`](#interface-handedOverAnswer) | constant | ×2 | ×2 | The answer to a made handover; `receipt`: what `handOver` answered. | `packages/agent-factory/src/task/coder-tools.ts:61` |
| [`notedAnswer`](#interface-notedAnswer) | constant | ×2 | ×2 | The answer to a recorded note; `point`: the listed point a `left` note keeps open. | `packages/agent-factory/src/task/coder-tools.ts:57-58` |

<a id="interface-AskTurnEnd"></a>

**`AskTurnEnd`** · `packages/agent-factory/src/task/coder-tools.ts:11-15` · interface · ×2 files · ×2 uses

```ts
export interface AskTurnEnd
```

How a host's ask ends the turn, in the words of the tool's description, prompt snippet and answer.

<a id="interface-NOTE_TOOL"></a>

**`NOTE_TOOL`** · `packages/agent-factory/src/task/coder-tools.ts:36-54` · constant · ×2 files · ×4 uses

```ts
export const NOTE_TOOL
```

<a id="interface-askRecordedAnswer"></a>

**`askRecordedAnswer`** · `packages/agent-factory/src/task/coder-tools.ts:34` · constant · ×2 files · ×2 uses

```ts
export const askRecordedAnswer
```

<a id="interface-askSupervisorTool"></a>

**`askSupervisorTool`** · `packages/agent-factory/src/task/coder-tools.ts:17-32` · constant · ×2 files · ×2 uses

```ts
export const askSupervisorTool
```

<a id="interface-handedOverAnswer"></a>

**`handedOverAnswer`** · `packages/agent-factory/src/task/coder-tools.ts:61` · constant · ×2 files · ×2 uses

```ts
export const handedOverAnswer
```

The answer to a made handover; `receipt`: what `handOver` answered.

<a id="interface-notedAnswer"></a>

**`notedAnswer`** · `packages/agent-factory/src/task/coder-tools.ts:57-58` · constant · ×2 files · ×2 uses

```ts
export const notedAnswer
```

The answer to a recorded note; `point`: the listed point a `left` note keeps open.
