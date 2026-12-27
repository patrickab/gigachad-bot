// The chat completions' way to gigachad's MCP tools: genai-host's `POST /tools/chat` passes one MCP message on to its own
// tool server with a token only this process knows.
// - The backend reaches it with genai-host's full token (`server.ts` checks it), so chats need no port or secret of their own
// - The token grants `CHAT_TOOLS` alone: nothing that acts on the host, a thread or the user's memory. A tool new to the
//   server stays unknown to chats until it is listed here, and that is all it takes: the backend runs it, the composer's menu
//   offers it and its call gets a card (`features/chat/tools.ts` of the frontend only adds a nicer label and icon).
//   A tool that needs an agent session, its folder or its thread does not work here. A listed tool must not reach the host's own services either:
//   a chat's login may lack host access (`web_fetch` goes through `publicFetch.ts`)
// - The caller names its chat in the `Harness-Bridge-Session` header; no agent session exists for it
// - Ending the request cancels the call
import { randomBytes } from "node:crypto";
import type { FixedToken } from "harness-bridge/tools";

/** The role of every call a chat makes: tools that differ for chats ask for it. */
export const CHAT_ROLE = "chat";
/** The one list of the tools chat completions may use. */
export const CHAT_TOOLS = ["show_plot", "web_search", "web_fetch"];
const CHAT_TOOLS_PATH = "/tools/chat";
const SESSION_HEADER = "Harness-Bridge-Session";

export function chatToken(): FixedToken {
  return { token: randomBytes(32).toString("hex"), role: CHAT_ROLE, tools: CHAT_TOOLS };
}

/** Answer `POST /tools/chat`, undefined for any other request. */
export async function handleChatTools(request: Request, url: URL, mcpUrl: string, token: FixedToken): Promise<Response | undefined> {
  if (url.pathname !== CHAT_TOOLS_PATH || request.method !== "POST") return undefined;
  const headers = new Headers({
    Authorization: `Bearer ${token.token}`,
    "Content-Type": "application/json",
    Accept: "application/json, text/event-stream",
  });
  const chat = request.headers.get(SESSION_HEADER);
  if (chat) headers.set(SESSION_HEADER, chat);
  return fetch(mcpUrl, { method: "POST", headers, body: await request.text(), signal: request.signal });
}
