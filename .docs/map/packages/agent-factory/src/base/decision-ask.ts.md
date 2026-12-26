# `packages/agent-factory/src/base/decision-ask.ts`

Defines how an agent asks its supervisor for a decision: the fields, their validation and the plain-text form.

A coder or a wave's orchestrator that needs a ruling can ask in free text or as a structured ask with problem, implications, options and a default. Both ask tools share these rules so that every ask reads the same to whoever answers it.

Consumes:
- The parameters an ask tool receives from the model

Provides:
- Shared parameter schema for the coder's and the orchestrator's ask tools
- An error naming the first broken rule, meant for the asking agent
- The one text rendering shown in notices, the orchestrator's answer turn and task detail

Invariants:
- Any single structured field makes the whole ask structured, and then every rule applies
- A structured ask has a one-line question, at least two uniquely labelled options and exactly one recommended
- `default` is optional in a structured ask too; when given, it must equal one option's label

Facts:
- The rules between fields are enforced only by the validator, not by the schema: all structured fields are optional there

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/task/coder-tools.ts`](../task/coder-tools.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DECISION_ASK_PARAMS`](#interface-DECISION_ASK_PARAMS) | constant | ×2 | ×2 | The structured fields an ask tool's params spread beside its own `question`. | `packages/agent-factory/src/base/decision-ask.ts:12-26` |
| [`decisionAsk`](#interface-decisionAsk) | function | ×2 | ×2 | The structured ask in `params`, or null for a free-text ask; throws naming the first broken rule. | `packages/agent-factory/src/base/decision-ask.ts:32-49` |
| [`renderDecisionAsk`](#interface-renderDecisionAsk) | function | ×2 | ×2 | The ask as plain text: question, problem, implications, then each option with the recommended and default marked. | `packages/agent-factory/src/base/decision-ask.ts:52-59` |
| [`AskParams`](#interface-AskParams) | type | ×1 | ×1 | What an ask tool receives: `question` and, for a structured ask, the fields of `DECISION_ASK_PARAMS`. | `packages/agent-factory/src/base/decision-ask.ts:29` |

<a id="interface-DECISION_ASK_PARAMS"></a>

**`DECISION_ASK_PARAMS`** · `packages/agent-factory/src/base/decision-ask.ts:12-26` · constant · ×2 files · ×2 uses

```ts
export const DECISION_ASK_PARAMS
```

The structured fields an ask tool's params spread beside its own `question`.

<a id="interface-decisionAsk"></a>

**`decisionAsk`** · `packages/agent-factory/src/base/decision-ask.ts:32-49` · function · ×2 files · ×2 uses

```ts
export function decisionAsk(params: AskParams): DecisionAsk | null
```

The structured ask in `params`, or null for a free-text ask; throws naming the first broken rule.

<a id="interface-renderDecisionAsk"></a>

**`renderDecisionAsk`** · `packages/agent-factory/src/base/decision-ask.ts:52-59` · function · ×2 files · ×2 uses

```ts
export function renderDecisionAsk(ask: DecisionAsk): string
```

The ask as plain text: question, problem, implications, then each option with the recommended and default marked.

<a id="interface-AskParams"></a>

**`AskParams`** · `packages/agent-factory/src/base/decision-ask.ts:29` · type · ×1 files · ×1 uses

```ts
export type AskParams
```

What an ask tool receives: `question` and, for a structured ask, the fields of `DECISION_ASK_PARAMS`.
