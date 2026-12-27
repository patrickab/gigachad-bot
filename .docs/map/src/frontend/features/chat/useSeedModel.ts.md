# `src/frontend/features/chat/useSeedModel.ts`

The model a tab's chat starts with: the user's most recently used one (`last_model`). Never hardcode a fallback name…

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
| [`useSeedModel`](#interface-useSeedModel) | function | ×1 | ×1 | Seed the enclosing tab's blank or gone model; `catalog` is null while it loads. A served model picked in the tab stays. | `src/frontend/features/chat/useSeedModel.ts:17-27` |

<a id="interface-useSeedModel"></a>

**`useSeedModel`** · `src/frontend/features/chat/useSeedModel.ts:17-27` · function · ×1 files · ×1 uses

```ts
export function useSeedModel(catalog: ModelsResponse | null): void
```

Seed the enclosing tab's blank or gone model; `catalog` is null while it loads. A served model picked in the tab stays.
