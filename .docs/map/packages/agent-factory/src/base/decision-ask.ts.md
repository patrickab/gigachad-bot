# `packages/agent-factory/src/base/decision-ask.ts`

Defines the fields of a structured question an agent asks for a decision, and checks them.

A coder or a wave's orchestrator that needs a ruling can ask in free text or as a structured ask with problem, implications, options and a default. The fields travel in the data of a pool message (a message between agents), and shared rules make every structured ask read the same to whoever answers it.

Consumes:
- The fields of an ask as the model wrote them

Provides:
- The schema of the structured fields, from which the reader of pool messages builds the shape of an ask
- An error naming the first broken rule

Invariants:
- Any single structured field makes the whole ask structured, and then every rule applies
- A structured ask has a one-line question, at least two uniquely labelled options and exactly one recommended
- `default` is optional in a structured ask too; when given, it must equal one option's label

Facts:
- The rules between fields are enforced only by the validator, not by the schema: all structured fields are optional there
- An invalid ask in a pool message's data is left out by its reader, never refused (`agents/messages.ts`)

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AskParams`](#interface-AskParams) | type | ×1 | ×1 | What an agent asks: `question` and, for a structured ask, the fields of `DECISION_ASK_PARAMS`. | `packages/agent-factory/src/base/decision-ask.ts:28` |
| [`DECISION_ASK_PARAMS`](#interface-DECISION_ASK_PARAMS) | constant | ×1 | ×1 | The fields that make an ask structured, beside its `question`. | `packages/agent-factory/src/base/decision-ask.ts:11-25` |
| [`decisionAsk`](#interface-decisionAsk) | function | ×1 | ×1 | The structured ask in `params`, or null for a free-text ask; throws naming the first broken rule. | `packages/agent-factory/src/base/decision-ask.ts:31-48` |

<a id="interface-AskParams"></a>

**`AskParams`** · `packages/agent-factory/src/base/decision-ask.ts:28` · type · ×1 files · ×1 uses

```ts
export type AskParams
```

What an agent asks: `question` and, for a structured ask, the fields of `DECISION_ASK_PARAMS`.

<a id="interface-DECISION_ASK_PARAMS"></a>

**`DECISION_ASK_PARAMS`** · `packages/agent-factory/src/base/decision-ask.ts:11-25` · constant · ×1 files · ×1 uses

```ts
export const DECISION_ASK_PARAMS
```

The fields that make an ask structured, beside its `question`.

<a id="interface-decisionAsk"></a>

**`decisionAsk`** · `packages/agent-factory/src/base/decision-ask.ts:31-48` · function · ×1 files · ×1 uses

```ts
export function decisionAsk(params: AskParams): DecisionAsk | null
```

The structured ask in `params`, or null for a free-text ask; throws naming the first broken rule.
