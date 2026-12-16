# `src/frontend/features/learn/model.ts`

?

## Directory

- [`src/frontend/features/learn/`](../learn.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/packages/chat-ui/src/learn-protocol.ts`](../../packages/chat-ui/src/learn-protocol.ts.md)

## Imported by

- [`src/frontend/features/learn/LearnModel.tsx`](LearnModel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnModelState`](#interface-LearnModelState) | type | ×1 | ×1 |  | `src/frontend/features/learn/model.ts:5` |
| [`isFrameStateOf`](#interface-isFrameStateOf) | function | ×1 | ×2 | Whether frame state for `sessionId` belongs to `view`. Home and `/chat/new` both report null (the draft's strong tier). | `src/frontend/features/learn/model.ts:8-10` |
| [`learnSelectorModels`](#interface-learnSelectorModels) | function | ×1 | ×1 | Selector models for learn tabs: only what LearnHarness serves (`models.served`). A served model's id is the Pi gateway… | `src/frontend/features/learn/model.ts:17-19` |
| [`servedModelOf`](#interface-servedModelOf) | function | ×1 | ×1 | The served model a selector id names, null for one LearnHarness does not serve. | `src/frontend/features/learn/model.ts:22-25` |

<a id="interface-LearnModelState"></a>

**`LearnModelState`** · `src/frontend/features/learn/model.ts:5` · type · ×1 files · ×1 uses

```ts
export type LearnModelState
```

<a id="interface-isFrameStateOf"></a>

**`isFrameStateOf`** · `src/frontend/features/learn/model.ts:8-10` · function · ×1 files · ×2 uses

```ts
export function isFrameStateOf(view: LearnView, sessionId: string | null): boolean
```

Whether frame state for `sessionId` belongs to `view`. Home and `/chat/new` both report null (the draft's strong tier).

<a id="interface-learnSelectorModels"></a>

**`learnSelectorModels`** · `src/frontend/features/learn/model.ts:17-19` · function · ×1 files · ×1 uses

```ts
export function learnSelectorModels(models: ModelsResponse, served: readonly LearnModelRef[]): ModelsResponse
```

Selector models for learn tabs: only what LearnHarness serves (`models.served`). A served model's id is the Pi gateway
id of a gigachad selector (`gatewayModelId`), so a catalog entry the gateway does not serve is left out (it arrives
after a LearnHarness restart).

<a id="interface-servedModelOf"></a>

**`servedModelOf`** · `src/frontend/features/learn/model.ts:22-25` · function · ×1 files · ×1 uses

```ts
export function servedModelOf(served: readonly LearnModelRef[], selectorId: string): LearnModelRef | null
```

The served model a selector id names, null for one LearnHarness does not serve.
