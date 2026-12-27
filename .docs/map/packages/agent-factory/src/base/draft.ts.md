# `packages/agent-factory/src/base/draft.ts`

Drafts a first factory.yaml for a repository from the shipped template.

A repository that already has a `factory/gates.sh` script gets its `gates` and `merge_gates` lists filled with calls to it, while `task_gates` stays empty; any other gets the template unchanged. The result is text for a person to review and commit.

Consumes:
- The template beside this file
- Whether the checkout has `factory/gates.sh`

Provides:
- The draft text and the script its gates came from, empty when the checkout has no such script; it is named also when the fill matched no template line

Facts:
- Filling matches a whole line such as `gates: []`: a trailing comment or other spacing on that template line makes the fill silently do nothing
- Nothing is written to disk here

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/workspace/config-form.ts`](../workspace/config-form.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`initDraft`](#interface-initDraft) | function | ×3 | ×3 | `source` is the script the gates come from, empty when the template is left as it is. | `packages/agent-factory/src/base/draft.ts:12-19` |
| [`GATES_SCRIPT`](#interface-GATES_SCRIPT) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/draft.ts:5` |
| [`TEMPLATE_PATH`](#interface-TEMPLATE_PATH) | constant | ×0 | ×0 |  | `packages/agent-factory/src/base/draft.ts:6` |
| [`fill`](#interface-fill) | constant | ×0 | ×0 | Fills the empty list of `key` (a whole line, so `gates` never matches inside `merge_gates`). | `packages/agent-factory/src/base/draft.ts:9` |

<a id="interface-initDraft"></a>

**`initDraft`** · `packages/agent-factory/src/base/draft.ts:12-19` · function · ×3 files · ×3 uses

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
