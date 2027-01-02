# `src/frontend/features/chat/useChatRequestSettings.ts`

The user's image and search settings as the fields every chat request carries, current whenever a setting changes.

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)

## Imported by

- [`src/frontend/features/chat/useChatTurns.ts`](useChatTurns.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../mobile/chat/useChatSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useChatRequestSettings`](#interface-useChatRequestSettings) | function | ×2 | ×3 |  | `src/frontend/features/chat/useChatRequestSettings.ts:8-16` |

<a id="interface-useChatRequestSettings"></a>

**`useChatRequestSettings`** · `src/frontend/features/chat/useChatRequestSettings.ts:8-16` · function · ×2 files · ×3 uses

```ts
export function useChatRequestSettings(): Pick<ChatRequest, "downscale_images" | "tool_options">
```
