# `agents/contracts/rule-on-findings.ts`

Defines how a wave's orchestrator rules on review findings whose rejection the reviewer did not accept.

Consumes:
- The shared finding ruling shape

Provides:
- The `rule_on_findings` hand-over: per disputed finding whether it must be fixed, with the reason

Facts:
- Code, not the orchestrator, then closes the finding or sends it back to be fixed, as the field describes

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)
- [`agents/contracts/shapes.ts`](shapes.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RULE_ON_FINDINGS`](#interface-RULE_ON_FINDINGS) | constant | ×1 | ×2 |  | `agents/contracts/rule-on-findings.ts:12-16` |
| [`RuleOnFindings`](#interface-RuleOnFindings) | type | ×1 | ×0 |  | `agents/contracts/rule-on-findings.ts:10` |

<a id="interface-RULE_ON_FINDINGS"></a>

**`RULE_ON_FINDINGS`** · `agents/contracts/rule-on-findings.ts:12-16` · constant · ×1 files · ×2 uses

```ts
export const RULE_ON_FINDINGS: AgentContract<RuleOnFindings>
```

<a id="interface-RuleOnFindings"></a>

**`RuleOnFindings`** · `agents/contracts/rule-on-findings.ts:10` · type · ×1 files · ×0 uses

```ts
export type RuleOnFindings
```
