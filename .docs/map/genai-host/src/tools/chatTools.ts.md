# `genai-host/src/tools/chatTools.ts`

Lets chat completions call a small set of the app's agent tools without an agent thread.

genai-host's chat tools route passes one MCP message on to its own tool server with a token only this process knows.

Consumes:
- The URL of the tool server and the chat's name in the Harness-Bridge-Session header

Provides:
- The handler of POST /tools/chat
- A fixed token that grants the chat tools alone, under the role chat

Invariants:
- A listed tool must reach neither the host, a thread, the user's memory nor the host's own services, because a chat's login may lack host access

Facts:
- The granted tools are show_plot, web_search and web_fetch; a new server tool stays unknown to chats until listed here
- tests/test_prompt_store.py holds its own copy of the tool list

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imported by

- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/plot.ts`](plot.ts.md)
- [`genai-host/src/tools/web.ts`](web.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHAT_ROLE`](#interface-CHAT_ROLE) | constant | ×2 | ×5 | The role of every call a chat makes: tools that differ for chats ask for it. | `genai-host/src/tools/chatTools.ts:15` |
| [`chatToken`](#interface-chatToken) | function | ×1 | ×1 |  | `genai-host/src/tools/chatTools.ts:21-23` |
| [`handleChatTools`](#interface-handleChatTools) | function | ×1 | ×1 | Answer `POST /tools/chat`, undefined for any other request. | `genai-host/src/tools/chatTools.ts:26-36` |
| [`CHAT_TOOLS`](#interface-CHAT_TOOLS) | constant | ×0 | ×0 | The one list of the tools chat completions may use. | `genai-host/src/tools/chatTools.ts:17` |

<a id="interface-CHAT_ROLE"></a>

**`CHAT_ROLE`** · `genai-host/src/tools/chatTools.ts:15` · constant · ×2 files · ×5 uses

```ts
export const CHAT_ROLE
```

The role of every call a chat makes: tools that differ for chats ask for it.

<a id="interface-chatToken"></a>

**`chatToken`** · `genai-host/src/tools/chatTools.ts:21-23` · function · ×1 files · ×1 uses

```ts
export function chatToken(): FixedToken
```

<a id="interface-handleChatTools"></a>

**`handleChatTools`** · `genai-host/src/tools/chatTools.ts:26-36` · function · ×1 files · ×1 uses

```ts
export async function handleChatTools(request: Request, url: URL, mcpUrl: string, token: FixedToken): Promise<Response | undefined>
```

Answer `POST /tools/chat`, undefined for any other request.

<a id="interface-CHAT_TOOLS"></a>

**`CHAT_TOOLS`** · `genai-host/src/tools/chatTools.ts:17` · constant · ×0 files · ×0 uses

```ts
export const CHAT_TOOLS
```

The one list of the tools chat completions may use.
