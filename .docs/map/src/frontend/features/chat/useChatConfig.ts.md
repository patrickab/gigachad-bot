# `src/frontend/features/chat/useChatConfig.ts`

Gives every tab the available models and system prompts, and saves changes to the model setup.

Consumes:
- The shared model and prompt resources of the backend

Provides:
- Models, their load error and the prompts
- Saves of providers, model tab order and default models that update every tab at once

Invariants:
- A save publishes the backend's response as the shared models, so no tab keeps an older list

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useChatConfig`](#interface-useChatConfig) | function | ×1 | ×1 | The model and prompt config every tab shares. | `src/frontend/features/chat/useChatConfig.ts:22-26` |

<a id="interface-useChatConfig"></a>

**`useChatConfig`** · `src/frontend/features/chat/useChatConfig.ts:22-26` · function · ×1 files · ×1 uses

```ts
export function useChatConfig()
```

The model and prompt config every tab shares.
