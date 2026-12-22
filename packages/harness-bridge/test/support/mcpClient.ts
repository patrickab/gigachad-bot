// A minimal hand-written MCP client over Streamable HTTP, as contract `tool-server` serves `POST /mcp` (the SDK's
// stateless transport); deliberately independent of the SDK. The fake harnesses (Pi, Claude, Codex) use it.
// - Every call is its own POST with the entry's headers; a server that answers `initialize` with an `Mcp-Session-Id`
//   (the fork's browser MCP endpoint) gets it back on every later request: `initializeMcp` adds it to the entry's
//   headers (a new headers object, the caller's original stays untouched). A stateless server sends none
// - An answer is read as `application/json` or as `text/event-stream` holding it as the data of a `message` event
// - A JSON-RPC error of `tools/call` is a failed tool result holding the error's message; any other failure
//   (HTTP status other than 200, a JSON-RPC error of `initialize` or `tools/list`) throws
// Must stay free of dependencies: the fakes run it inside their own process.
import type { Json } from "../../src/contract";

/** Where an HTTP MCP server is reached: its URL and the headers every request carries. */
export type McpHttpEntry = { url: string; headers: Record<string, string> };
export type McpListedTool = { name: string; description?: string; inputSchema?: Json };
export type McpToolResult = { text: string; isError: boolean };

const PROTOCOL_VERSION = "2025-06-18";
const CLIENT_INFO = { name: "harness-bridge-fake-harness", version: "0.0.0" };

type JsonRpcResponse = { result?: Json; error?: { code: number; message: string } };
type ToolCallContent = { type: string; text?: string };

const SESSION_ID_HEADER = "Mcp-Session-Id";

/** `initialize`, then the `notifications/initialized` a client sends after it; keeps the server's session id in `entry`. */
export async function initializeMcp(entry: McpHttpEntry): Promise<void> {
  const response = await request(entry, "initialize", {
    protocolVersion: PROTOCOL_VERSION,
    capabilities: {},
    clientInfo: CLIENT_INFO,
  });
  throwOnError(response, "initialize");
  if (response.sessionId !== null) entry.headers = { ...entry.headers, [SESSION_ID_HEADER]: response.sessionId };
  await notify(entry, "notifications/initialized");
}

/** The tools the server lists to this entry's token, in its order. */
export async function listMcpTools(entry: McpHttpEntry): Promise<McpListedTool[]> {
  const response = await request(entry, "tools/list", {});
  throwOnError(response, "tools/list");
  return (response.result as { tools: McpListedTool[] }).tools;
}

/** Calls `tool` with `input`; the text parts of the result joined, or a JSON-RPC error's message as a failed result. */
export async function callMcpTool(
  entry: McpHttpEntry,
  tool: string,
  input: { [key: string]: Json },
): Promise<McpToolResult> {
  const response = await request(entry, "tools/call", { name: tool, arguments: input });
  if (response.error !== undefined) return { text: response.error.message, isError: true };
  const { content, isError } = response.result as { content: ToolCallContent[]; isError?: boolean };
  const text = content.flatMap((part) => (part.type === "text" && part.text !== undefined ? [part.text] : [])).join("\n");
  return { text, isError: isError ?? false };
}

/** The JSON-RPC answer to `method`, with the session id the server's response header names, if any. */
async function request(
  entry: McpHttpEntry,
  method: string,
  params: Json,
): Promise<JsonRpcResponse & { sessionId: string | null }> {
  const response = await post(entry, { jsonrpc: "2.0", id: crypto.randomUUID(), method, params });
  if (response.status !== 200) throw new Error(`MCP ${method} answered HTTP ${response.status}: ${await response.text()}`);
  const sessionId = response.headers.get(SESSION_ID_HEADER);
  const isEventStream = response.headers.get("content-type")?.startsWith("text/event-stream") ?? false;
  if (!isEventStream) return { ...((await response.json()) as JsonRpcResponse), sessionId };
  const answer = firstMessageEventData(await response.text());
  if (answer === undefined) throw new Error(`MCP ${method} answered an event stream without a message event`);
  return { ...(JSON.parse(answer) as JsonRpcResponse), sessionId };
}

/** The data of the first `message` event (the default event type) in a server-sent event stream. */
function firstMessageEventData(stream: string): string | undefined {
  for (const block of stream.replace(/\r\n?/g, "\n").split("\n\n")) {
    const fields = block.split("\n").map((line) => /^([^:]*):? ?(.*)$/.exec(line)!);
    const eventType = fields.findLast(([, name]) => name === "event")?.[2] ?? "message";
    const dataLines = fields.filter(([, name]) => name === "data").map(([, , value]) => value);
    if (eventType === "message" && dataLines.length > 0) return dataLines.join("\n");
  }
  return undefined;
}

async function notify(entry: McpHttpEntry, method: string): Promise<void> {
  const response = await post(entry, { jsonrpc: "2.0", method });
  await response.body?.cancel();
  if (!response.ok) throw new Error(`MCP ${method} answered HTTP ${response.status}`);
}

function post(entry: McpHttpEntry, message: Json): Promise<Response> {
  return fetch(entry.url, {
    method: "POST",
    headers: {
      ...entry.headers,
      "Content-Type": "application/json",
      Accept: "application/json, text/event-stream",
    },
    body: JSON.stringify(message),
  });
}

function throwOnError(response: JsonRpcResponse, method: string): void {
  if (response.error !== undefined) {
    throw new Error(`MCP ${method} failed with ${response.error.code}: ${response.error.message}`);
  }
}
