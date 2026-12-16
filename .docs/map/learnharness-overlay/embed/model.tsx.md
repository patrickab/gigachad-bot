# `learnharness-overlay/embed/model.tsx`

?

## Directory

- [`learnharness-overlay/embed/`](../embed.md)

## Imports

- [`learnharness-overlay/embed/bridge.tsx`](bridge.tsx.md)
- [`learnharness-overlay/embed/freeze.ts`](freeze.ts.md)
- [`learnharness-overlay/embed/mode.tsx`](mode.tsx.md)

## Imported by

- [`learnharness-overlay/overrides/components/model-picker.tsx`](../overrides/components/model-picker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useModelState`](#interface-useModelState) | function | ×1 | ×1 | Post what the model control with *chatId* shows as `model`, on every change. Called by the `ModelControl` override, so… | `learnharness-overlay/embed/model.tsx:153-190` |
| [`ModelBridge`](#interface-ModelBridge) | function | ×0 | ×0 | Mounted once by `root.tsx`: the shell's picks, upstream's model menu requests in drive mode, the served catalog while… | `learnharness-overlay/embed/model.tsx:202-216` |
| [`PickResult`](#interface-PickResult) | type | ×0 | ×0 | What a pick did: written to LearnHarness, dropped by the rules above, or refused/unreachable. | `learnharness-overlay/embed/model.tsx:34` |
| [`applyModelPick`](#interface-applyModelPick) | function | ×0 | ×0 | `set-model` as upstream's `pickModel`: a served model only, its level populated from the stored one (`populateLevel`).… | `learnharness-overlay/embed/model.tsx:102-126` |
| [`applyThinkingPick`](#interface-applyThinkingPick) | function | ×0 | ×0 | `set-thinking` as upstream's thinking menu: a draft sets the strong tier's level, one its model supports. A session's… | `learnharness-overlay/embed/model.tsx:132-143` |
| [`modelState`](#interface-modelState) | function | ×0 | ×0 | The control's effective identity, exactly as upstream's `ModelControl` derives it: a session shows its own record, a… | `learnharness-overlay/embed/model.tsx:41-67` |
| [`servedModels`](#interface-servedModels) | function | ×0 | ×0 | The served catalog as the shell's model refs. | `learnharness-overlay/embed/model.tsx:70-72` |

<a id="interface-useModelState"></a>

**`useModelState`** · `learnharness-overlay/embed/model.tsx:153-190` · function · ×1 files · ×1 uses

```tsx
export function useModelState(chatId: string | undefined): void
```

Post what the model control with *chatId* shows as `model`, on every change. Called by the `ModelControl` override,
so every surface that mounts the control reports it. Reads like upstream's `readRecord`, on mount and on the models signal.

<a id="interface-ModelBridge"></a>

**`ModelBridge`** · `learnharness-overlay/embed/model.tsx:202-216` · function · ×0 files · ×0 uses

```tsx
export function ModelBridge()
```

Mounted once by `root.tsx`: the shell's picks, upstream's model menu requests in drive mode, the served catalog while embedded.

<a id="interface-PickResult"></a>

**`PickResult`** · `learnharness-overlay/embed/model.tsx:34` · type · ×0 files · ×0 uses

```tsx
export type PickResult
```

What a pick did: written to LearnHarness, dropped by the rules above, or refused/unreachable.

<a id="interface-applyModelPick"></a>

**`applyModelPick`** · `learnharness-overlay/embed/model.tsx:102-126` · function · ×0 files · ×0 uses

```tsx
export async function applyModelPick(
  message: LearnShellMessageOf<"set-model">,
  unavailable: ModelUnavailable = sessionModelUnavailable,
): Promise<PickResult>
```

`set-model` as upstream's `pickModel`: a served model only, its level populated from the stored one
(`populateLevel`). A draft writes the strong tier; a session only while *unavailable* confirms its model is gone.

<a id="interface-applyThinkingPick"></a>

**`applyThinkingPick`** · `learnharness-overlay/embed/model.tsx:132-143` · function · ×0 files · ×0 uses

```tsx
export async function applyThinkingPick(message: LearnShellMessageOf<"set-thinking">): Promise<PickResult>
```

`set-thinking` as upstream's thinking menu: a draft sets the strong tier's level, one its model supports.
A session's level is read-only: a served model is locked, an unserved one has no levels to pick from.

<a id="interface-modelState"></a>

**`modelState`** · `learnharness-overlay/embed/model.tsx:41-67` · function · ×0 files · ×0 uses

```tsx
export function modelState(
  sessionId: string | null,
  models: ModelsSettings | undefined,
  session: SessionRecord | undefined,
  catalog: ModelCatalogResponse | undefined,
): ModelMessage | null
```

The control's effective identity, exactly as upstream's `ModelControl` derives it: a session shows its own record,
a legacy unstamped one the strong tier; a draft (`sessionId` null) is the strong tier. Null until the session record
is read. `unavailable` is upstream's send guard test (`selectedModelUnavailable`), `locked` every session that is not.

<a id="interface-servedModels"></a>

**`servedModels`** · `learnharness-overlay/embed/model.tsx:70-72` · function · ×0 files · ×0 uses

```tsx
export function servedModels(catalog: Pick<ModelCatalogResponse, "models">): LearnModelRef[]
```

The served catalog as the shell's model refs.
