# `genai-host/src/tools/chatTools.ts`

Lets chat completions call a small set of the app's agent tools without an agent thread.

genai-host's chat tools route passes one MCP message on to its own tool server with a token only this process knows.

Consumes:
- The URL of the tool server and the `Gigachad-Host-Access` header

Provides:
- The handler of POST /tools/chat
- Two fixed tokens under the role chat: the tools for every chat, and on top the user-memory tools for a login with host access

Invariants:
- A tool every chat may use must not reach the host's own services or data; `web_fetch` stays off them through publicFetch.ts
- The caller names its chat in the `Harness-Bridge-Session` header, and ending the request cancels the call
- server.ts checks the full token before a request reaches this route

Facts:
- Adding a tool to these lists is all a chat needs: the backend runs it, the composer's menu offers it and its call gets a card; src/frontend/features/chat/tools.ts only adds a nicer label and icon
- A tool that needs an agent session, its folder or its thread does not work in chats
- Every chat gets show_plot, web_search and web_fetch; with host access also memory_tree, memory_read, memory_remember and memory_edit
- tests/test_prompt_store.py holds its own copy of part of the tool list

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imported by

- [`genai-host/src/tools/host.ts`](host.ts.md)
- [`genai-host/src/tools/memory.ts`](memory.ts.md)
- [`genai-host/src/tools/plot.ts`](plot.ts.md)
- [`genai-host/src/tools/web.ts`](web.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHAT_ROLE`](#interface-CHAT_ROLE) | constant | ×3 | ×6 |  | `genai-host/src/tools/chatTools.ts:6` |
| [`chatTokens`](#interface-chatTokens) | function | ×1 | ×1 |  | `genai-host/src/tools/chatTools.ts:17-24` |
| [`handleChatTools`](#interface-handleChatTools) | function | ×1 | ×1 |  | `genai-host/src/tools/chatTools.ts:26-37` |
| [`CHAT_TOOLS`](#interface-CHAT_TOOLS) | constant | ×0 | ×0 | Every chat may use these, so none may reach the host's own services or data | `genai-host/src/tools/chatTools.ts:8` |
| [`ChatTokens`](#interface-ChatTokens) | type | ×0 | ×0 |  | `genai-host/src/tools/chatTools.ts:15` |
| [`HOST_CHAT_TOOLS`](#interface-HOST_CHAT_TOOLS) | constant | ×0 | ×0 | They read and change the host's one user memory | `genai-host/src/tools/chatTools.ts:10` |

<a id="interface-CHAT_ROLE"></a>

**`CHAT_ROLE`** · `genai-host/src/tools/chatTools.ts:6` · constant · ×3 files · ×6 uses

```ts
export const CHAT_ROLE
```

<a id="interface-chatTokens"></a>

**`chatTokens`** · `genai-host/src/tools/chatTools.ts:17-24` · function · ×1 files · ×1 uses

```ts
export function chatTokens(offered: ReadonlySet<string>): ChatTokens
```

<a id="interface-handleChatTools"></a>

**`handleChatTools`** · `genai-host/src/tools/chatTools.ts:26-37` · function · ×1 files · ×1 uses

```ts
export async function handleChatTools(request: Request, url: URL, mcpUrl: string, tokens: ChatTokens): Promise<Response | undefined>
```

<a id="interface-CHAT_TOOLS"></a>

**`CHAT_TOOLS`** · `genai-host/src/tools/chatTools.ts:8` · constant · ×0 files · ×0 uses

```ts
export const CHAT_TOOLS
```

Every chat may use these, so none may reach the host's own services or data

<a id="interface-ChatTokens"></a>

**`ChatTokens`** · `genai-host/src/tools/chatTools.ts:15` · type · ×0 files · ×0 uses

```ts
export type ChatTokens
```

<a id="interface-HOST_CHAT_TOOLS"></a>

**`HOST_CHAT_TOOLS`** · `genai-host/src/tools/chatTools.ts:10` · constant · ×0 files · ×0 uses

```ts
export const HOST_CHAT_TOOLS
```

They read and change the host's one user memory
