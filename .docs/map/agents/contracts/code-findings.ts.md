# `agents/contracts/code-findings.ts`

Defines how an exploring scout hands over the problems in the code that it wants recorded.

Consumes:
- The shared code finding shape

Provides:
- The `code_findings` hand-over: a list of findings, empty when there is nothing to record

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
| [`CODE_FINDINGS`](#interface-CODE_FINDINGS) | constant | ×1 | ×2 |  | `agents/contracts/code-findings.ts:12-16` |
| [`CodeFindings`](#interface-CodeFindings) | type | ×1 | ×0 |  | `agents/contracts/code-findings.ts:10` |

<a id="interface-CODE_FINDINGS"></a>

**`CODE_FINDINGS`** · `agents/contracts/code-findings.ts:12-16` · constant · ×1 files · ×2 uses

```ts
export const CODE_FINDINGS: AgentContract<CodeFindings>
```

<a id="interface-CodeFindings"></a>

**`CodeFindings`** · `agents/contracts/code-findings.ts:10` · type · ×1 files · ×0 uses

```ts
export type CodeFindings
```
