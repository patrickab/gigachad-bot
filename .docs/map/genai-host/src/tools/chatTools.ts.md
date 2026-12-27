# `genai-host/src/tools/chatTools.ts`

The chat completions' way to gigachad's MCP tools: genai-host's `POST /tools/chat` passes one MCP message on to its own…

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imported by

- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/plot.ts`](plot.ts.md)
- [`genai-host/src/tools/web.ts`](web.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHAT_ROLE`](#interface-CHAT_ROLE) | constant | ×2 | ×5 | The role of every call a chat makes: tools that differ for chats ask for it. | `genai-host/src/tools/chatTools.ts:13` |
| [`chatToken`](#interface-chatToken) | function | ×1 | ×1 |  | `genai-host/src/tools/chatTools.ts:18-20` |
| [`handleChatTools`](#interface-handleChatTools) | function | ×1 | ×1 | Answer `POST /tools/chat`, undefined for any other request. | `genai-host/src/tools/chatTools.ts:23-33` |
| [`CHAT_TOOLS`](#interface-CHAT_TOOLS) | constant | ×0 | ×0 |  | `genai-host/src/tools/chatTools.ts:14` |

<a id="interface-CHAT_ROLE"></a>

**`CHAT_ROLE`** · `genai-host/src/tools/chatTools.ts:13` · constant · ×2 files · ×5 uses

```ts
export const CHAT_ROLE
```

The role of every call a chat makes: tools that differ for chats ask for it.

<a id="interface-chatToken"></a>

**`chatToken`** · `genai-host/src/tools/chatTools.ts:18-20` · function · ×1 files · ×1 uses

```ts
export function chatToken(): FixedToken
```

<a id="interface-handleChatTools"></a>

**`handleChatTools`** · `genai-host/src/tools/chatTools.ts:23-33` · function · ×1 files · ×1 uses

```ts
export async function handleChatTools(request: Request, url: URL, mcpUrl: string, token: FixedToken): Promise<Response | undefined>
```

Answer `POST /tools/chat`, undefined for any other request.

<a id="interface-CHAT_TOOLS"></a>

**`CHAT_TOOLS`** · `genai-host/src/tools/chatTools.ts:14` · constant · ×0 files · ×0 uses

```ts
export const CHAT_TOOLS
```
