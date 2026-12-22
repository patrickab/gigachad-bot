# `packages/agent-factory/src/base/draft.ts`

The draft `factory.yaml`: the shipped template, its gates filled from `factory/gates.sh` when the checkout has it.

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`initDraft`](#interface-initDraft) | function | ×2 | ×2 | `source` is the script the gates come from, empty when the template is left as it is. | `packages/agent-factory/src/base/draft.ts:12-19` |
| [`GATES_SCRIPT`](#interface-GATES_SCRIPT) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/draft.ts:5` |
| [`TEMPLATE_PATH`](#interface-TEMPLATE_PATH) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/draft.ts:6` |
| [`fill`](#interface-fill) | constant | ×0 | ×0 | Fills the empty list of `key` (a whole line, so `gates` never matches inside `merge_gates`). | `packages/agent-factory/src/base/draft.ts:9` |

<a id="interface-initDraft"></a>

**`initDraft`** · `packages/agent-factory/src/base/draft.ts:12-19` · function · ×2 files · ×2 uses

```ts
export function initDraft(root: string): { text: string; source: string }
```

`source` is the script the gates come from, empty when the template is left as it is.

<a id="interface-GATES_SCRIPT"></a>

**`GATES_SCRIPT`** · `packages/agent-factory/src/base/draft.ts:5` · constant · ×0 files · ×0 uses

```ts
export const GATES_SCRIPT
```

<a id="interface-TEMPLATE_PATH"></a>

**`TEMPLATE_PATH`** · `packages/agent-factory/src/base/draft.ts:6` · constant · ×0 files · ×0 uses

```ts
export const TEMPLATE_PATH
```

<a id="interface-fill"></a>

**`fill`** · `packages/agent-factory/src/base/draft.ts:9` · constant · ×0 files · ×0 uses

```ts
export const fill
```

Fills the empty list of `key` (a whole line, so `gates` never matches inside `merge_gates`).
