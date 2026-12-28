// Gives chat completions gigachad's MCP tools: `POST /tools/chat` passes one MCP message on to the tool server.
// A chat gets only the tools listed here, more of them for a login with host access (`Gigachad-Host-Access: 1`).
import { randomBytes } from "node:crypto";
import type { FixedToken } from "harness-bridge/tools";

export const CHAT_ROLE = "chat";
// Every chat may use these, so none may reach the host's own services or data
export const CHAT_TOOLS = ["show_plot", "web_search", "web_fetch"];
// They read and change the host's one user memory
export const HOST_CHAT_TOOLS = ["memory_tree", "memory_read", "memory_remember", "memory_edit"];
const CHAT_TOOLS_PATH = "/tools/chat";
const SESSION_HEADER = "Harness-Bridge-Session";
const HOST_ACCESS_HEADER = "Gigachad-Host-Access";

export type ChatTokens = { everyone: FixedToken; hostAccess: FixedToken };

export function chatTokens(offered: ReadonlySet<string>): ChatTokens {
  const tokenFor = (tools: string[]): FixedToken => ({
    token: randomBytes(32).toString("hex"),
    role: CHAT_ROLE,
    tools: tools.filter((name) => offered.has(name)),
  });
  return { everyone: tokenFor(CHAT_TOOLS), hostAccess: tokenFor([...CHAT_TOOLS, ...HOST_CHAT_TOOLS]) };
}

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
