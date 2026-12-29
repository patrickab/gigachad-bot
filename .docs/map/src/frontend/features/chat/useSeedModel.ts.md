# `src/frontend/features/chat/useSeedModel.ts`

Gives a new chat tab the model the user used last, or none when the catalog does not serve it.

Consumes:
- The user's `last_model` setting
- The model catalogue, null while it loads
- The tab's selected model, which it updates

Provides:
- A tab whose model is blank, gone or equal to the last used one is seeded with the served form of the last used model, else left empty

Invariants:
- No hardcoded model serves as a fallback

Facts:
- A tab's `ollama/` model is kept when the catalog lists no Ollama model, since Ollama may only be down and the chat must not move to a cloud model
- A tab model equal to the last used one is seeded again, because a new tab can start with it before the catalog is known

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSeedModel`](#interface-useSeedModel) | function | ×1 | ×1 | Seed the enclosing tab's blank or gone model; `catalog` is null while it loads. | `src/frontend/features/chat/useSeedModel.ts:15-25` |

<a id="interface-useSeedModel"></a>

**`useSeedModel`** · `src/frontend/features/chat/useSeedModel.ts:15-25` · function · ×1 files · ×1 uses

```ts
export function useSeedModel(catalog: ModelsResponse | null): void
```

Seed the enclosing tab's blank or gone model; `catalog` is null while it loads.
