# `src/frontend/features/factory/panel/taskLook.ts`

Which state a factory task shows, whether that one is final, and how it looks in the factory's tree.

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/planGraph/planGraphModel.ts`](planGraph/planGraphModel.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/brainstormOverview.ts`](brainstormOverview.ts.md)
- [`src/frontend/features/factory/panel/fastLaneCards.ts`](fastLaneCards.ts.md)
- [`src/frontend/features/factory/states.ts`](../states.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`shownState`](#interface-shownState) | function | ×8 | ×17 | The state the screens show for `task`: `interrupted` before any other, `starting` until it has one. | `src/frontend/features/factory/panel/taskLook.ts:6-9` |
| [`FINISHED_STATES`](#interface-FINISHED_STATES) | constant | ×6 | ×6 |  | `src/frontend/features/factory/panel/taskLook.ts:16` |
| [`knownState`](#interface-knownState) | function | ×3 | ×3 | `unknown` for a state this frontend does not know. | `src/frontend/features/factory/panel/taskLook.ts:12-14` |
| [`taskLook`](#interface-taskLook) | constant | ×2 | ×2 | A task outside a wave in the factory's tree and on an idea's page; `waiting_answer` waits for the supervisor, not the… | `src/frontend/features/factory/panel/taskLook.ts:32` |

<a id="interface-shownState"></a>

**`shownState`** · `src/frontend/features/factory/panel/taskLook.ts:6-9` · function · ×8 files · ×17 uses

```ts
export function shownState(task: { state: string | null; interrupted: boolean }): FactoryShownState
```

The state the screens show for `task`: `interrupted` before any other, `starting` until it has one.

<a id="interface-FINISHED_STATES"></a>

**`FINISHED_STATES`** · `src/frontend/features/factory/panel/taskLook.ts:16` · constant · ×6 files · ×6 uses

```ts
export const FINISHED_STATES: readonly FactoryShownState[]
```

<a id="interface-knownState"></a>

**`knownState`** · `src/frontend/features/factory/panel/taskLook.ts:12-14` · function · ×3 files · ×3 uses

```ts
export function knownState(state: string): FactoryShownState
```

`unknown` for a state this frontend does not know.

<a id="interface-taskLook"></a>

**`taskLook`** · `src/frontend/features/factory/panel/taskLook.ts:32` · constant · ×2 files · ×2 uses

```ts
export const taskLook
```

A task outside a wave in the factory's tree and on an idea's page; `waiting_answer` waits for the supervisor, not the owner.
