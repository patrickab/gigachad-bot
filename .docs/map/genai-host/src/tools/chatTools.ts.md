# `genai-host/src/tools/chatTools.ts`

Lets chat completions call a small set of the app's agent tools without an agent thread.

genai-host's chat tools route passes one MCP message on to its own tool server with a token only this process knows.

Consumes:
- The URL of the tool server, the chat's name in the `Harness-Bridge-Session` header and the `Gigachad-Host-Access` header

Provides:
- The handler of POST /tools/chat
- Two fixed tokens under the role chat: the tools for every chat, and on top the user-memory tools for a login with host access

Invariants:
- A tool every chat may use must not reach the host's own services or data

Facts:
- Every chat gets show_plot, web_search and web_fetch; with host access also memory_tree, memory_read, memory_remember and memory_edit
- A new server tool stays unknown to chats until listed here
- The tool list and each tool's schema reach the backend as the tool server's own MCP listing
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
| [`CHAT_ROLE`](#interface-CHAT_ROLE) | constant | ×3 | ×6 | The role of every call a chat makes: tools that differ for chats ask for it. | `genai-host/src/tools/chatTools.ts:16` |
| [`chatTokens`](#interface-chatTokens) | function | ×1 | ×1 | The chats' two tokens, for those of their tools the server has (`offered`). | `genai-host/src/tools/chatTools.ts:28-35` |
| [`handleChatTools`](#interface-handleChatTools) | function | ×1 | ×1 | Answer `POST /tools/chat`, undefined for any other request. | `genai-host/src/tools/chatTools.ts:38-49` |
| [`CHAT_TOOLS`](#interface-CHAT_TOOLS) | constant | ×0 | ×0 | The tools every chat may use; with `HOST_CHAT_TOOLS` the one list of what chat completions get. | `genai-host/src/tools/chatTools.ts:18` |
| [`ChatTokens`](#interface-ChatTokens) | type | ×0 | ×0 |  | `genai-host/src/tools/chatTools.ts:25` |
| [`HOST_CHAT_TOOLS`](#interface-HOST_CHAT_TOOLS) | constant | ×0 | ×0 | Only for a login with host access: they read and change the host's one user memory. | `genai-host/src/tools/chatTools.ts:20` |

<a id="interface-CHAT_ROLE"></a>

**`CHAT_ROLE`** · `genai-host/src/tools/chatTools.ts:16` · constant · ×3 files · ×6 uses

```ts
export const CHAT_ROLE
```

The role of every call a chat makes: tools that differ for chats ask for it.

<a id="interface-chatTokens"></a>

**`chatTokens`** · `genai-host/src/tools/chatTools.ts:28-35` · function · ×1 files · ×1 uses

```ts
export function chatTokens(offered: ReadonlySet<string>): ChatTokens
```

The chats' two tokens, for those of their tools the server has (`offered`).

<a id="interface-handleChatTools"></a>

**`handleChatTools`** · `genai-host/src/tools/chatTools.ts:38-49` · function · ×1 files · ×1 uses

```ts
export async function handleChatTools(request: Request, url: URL, mcpUrl: string, tokens: ChatTokens): Promise<Response | undefined>
```

Answer `POST /tools/chat`, undefined for any other request.

<a id="interface-CHAT_TOOLS"></a>

**`CHAT_TOOLS`** · `genai-host/src/tools/chatTools.ts:18` · constant · ×0 files · ×0 uses

```ts
export const CHAT_TOOLS
```

The tools every chat may use; with `HOST_CHAT_TOOLS` the one list of what chat completions get.

<a id="interface-ChatTokens"></a>

**`ChatTokens`** · `genai-host/src/tools/chatTools.ts:25` · type · ×0 files · ×0 uses

```ts
export type ChatTokens
```

<a id="interface-HOST_CHAT_TOOLS"></a>

**`HOST_CHAT_TOOLS`** · `genai-host/src/tools/chatTools.ts:20` · constant · ×0 files · ×0 uses

```ts
export const HOST_CHAT_TOOLS
```

Only for a login with host access: they read and change the host's one user memory.
