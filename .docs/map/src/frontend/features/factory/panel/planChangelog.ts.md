# `src/frontend/features/factory/panel/planChangelog.ts`

What the repository's changelog says of one plan. Its entries name their plan, while their titles are free text.

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](BrainstormDocument.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`changelogOfPlan`](#interface-changelogOfPlan) | function | ×1 | ×1 | The entries of the plan named `planName`, in the changelog's order. | `src/frontend/features/factory/panel/planChangelog.ts:13-20` |
| [`ChangelogEntry`](#interface-ChangelogEntry) | interface | ×0 | ×0 | `text` is Markdown, "" for an entry of a title only. | `src/frontend/features/factory/panel/planChangelog.ts:5` |

<a id="interface-changelogOfPlan"></a>

**`changelogOfPlan`** · `src/frontend/features/factory/panel/planChangelog.ts:13-20` · function · ×1 files · ×1 uses

```ts
export function changelogOfPlan(markdown: string, planName: string): ChangelogEntry[]
```

The entries of the plan named `planName`, in the changelog's order.

<a id="interface-ChangelogEntry"></a>

**`ChangelogEntry`** · `src/frontend/features/factory/panel/planChangelog.ts:5` · interface · ×0 files · ×0 uses

```ts
export interface ChangelogEntry
```

`text` is Markdown, "" for an entry of a title only.
