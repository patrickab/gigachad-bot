// The chat completions' way to gigachad's MCP tools: genai-host's `POST /tools/chat` passes one MCP message on to its own
// tool server with a token only this process knows.
// - The backend reaches it with genai-host's full token (`server.ts` checks it), so chats need no port or secret of their own
// - Two tokens, by the chat's login: `CHAT_TOOLS` for everyone, `HOST_CHAT_TOOLS` on top for a login with host access. The
//   backend names such a login in the `Gigachad-Host-Access: 1` header; without it a call gets the smaller token. A tool new to the
//   server stays unknown to chats until it is listed here, and that is all it takes: the backend runs it, the composer's menu
//   offers it and its call gets a card (`features/chat/tools.ts` of the frontend only adds a nicer label and icon).
//   A tool that needs an agent session, its folder or its thread does not work here. One in `CHAT_TOOLS`
//   must not reach the host's own services or data either (`web_fetch` goes through `publicFetch.ts`)
// - The caller names its chat in the `Harness-Bridge-Session` header; no agent session exists for it
// - Ending the request cancels the call
import { randomBytes } from "node:crypto";
import type { FixedToken } from "harness-bridge/tools";

/** The role of every call a chat makes: tools that differ for chats ask for it. */
export const CHAT_ROLE = "chat";
/** The tools every chat may use; with `HOST_CHAT_TOOLS` the one list of what chat completions get. */
export const CHAT_TOOLS = ["show_plot", "web_search", "web_fetch"];
/** Only for a login with host access: they read and change the host's one user memory. */
export const HOST_CHAT_TOOLS = ["memory_tree", "memory_read", "memory_remember", "memory_edit"];
const CHAT_TOOLS_PATH = "/tools/chat";
const SESSION_HEADER = "Harness-Bridge-Session";
const HOST_ACCESS_HEADER = "Gigachad-Host-Access";

export type ChatTokens = { everyone: FixedToken; hostAccess: FixedToken };

/** The chats' two tokens, for those of their tools the server has (`offered`). */
export function chatTokens(offered: ReadonlySet<string>): ChatTokens {
  const tokenFor = (tools: string[]): FixedToken => ({
    token: randomBytes(32).toString("hex"),
    role: CHAT_ROLE,
    tools: tools.filter((name) => offered.has(name)),
  });
  return { everyone: tokenFor(CHAT_TOOLS), hostAccess: tokenFor([...CHAT_TOOLS, ...HOST_CHAT_TOOLS]) };
}

/** Answer `POST /tools/chat`, undefined for any other request. */
export async function handleChatTools(request: Request, url: URL, mcpUrl: string, tokens: ChatTokens): Promise<Response | undefined> {
  if (url.pathname !== CHAT_TOOLS_PATH || request.method !== "POST") return undefined;
  const { token } = request.headers.get(HOST_ACCESS_HEADER) === "1" ? tokens.hostAccess : tokens.everyone;
  const headers = new Headers({
    Authorization: `Bearer ${token}`,
    "Content-Type": "application/json",
    Accept: "application/json, text/event-stream",
  });
  const chat = request.headers.get(SESSION_HEADER);
  if (chat) headers.set(SESSION_HEADER, chat);
  return fetch(mcpUrl, { method: "POST", headers, body: await request.text(), signal: request.signal });
}
