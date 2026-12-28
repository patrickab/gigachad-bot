// A minimal MCP client over stateless Streamable HTTP, independent of the SDK. A failed tool call is a result; any
// other failure throws.
// Must stay free of dependencies: the fake Pi runs it inside its own process.
import type { Json } from "../../src/contract";

export type McpHttpEntry = { url: string; headers: Record<string, string> };
export type McpListedTool = { name: string; description?: string; inputSchema?: Json };
/** `images`: the base64 data of each image, left out without one. */
export type McpToolResult = { text: string; images?: string[]; isError: boolean };

const PROTOCOL_VERSION = "2025-06-18";
const CLIENT_INFO = { name: "harness-bridge-fake-harness", version: "0.0.0" };

type JsonRpcResponse = { result?: Json; error?: { code: number; message: string } };
type ToolCallContent = { type: string; text?: string; data?: string };

export async function initializeMcp(entry: McpHttpEntry): Promise<void> {
  const response = await request(entry, "initialize", {
    protocolVersion: PROTOCOL_VERSION,
    capabilities: {},
    clientInfo: CLIENT_INFO,
  });
  throwOnError(response, "initialize");
  await notify(entry, "notifications/initialized");
}

export async function listMcpTools(entry: McpHttpEntry): Promise<McpListedTool[]> {
  const response = await request(entry, "tools/list", {});
  throwOnError(response, "tools/list");
  return (response.result as { tools: McpListedTool[] }).tools;
}

export async function callMcpTool(
  entry: McpHttpEntry,
  tool: string,
  input: { [key: string]: Json },
): Promise<McpToolResult> {
  const response = await request(entry, "tools/call", { name: tool, arguments: input });
  if (response.error !== undefined) return { text: response.error.message, isError: true };
  const { content, isError } = response.result as { content: ToolCallContent[]; isError?: boolean };
  const text = content.flatMap((part) => (part.type === "text" && part.text !== undefined ? [part.text] : [])).join("\n");
  const images = content.flatMap((part) => (part.type === "image" && part.data !== undefined ? [part.data] : []));
  return { text, ...(images.length > 0 && { images }), isError: isError ?? false };
}

async function request(entry: McpHttpEntry, method: string, params: Json): Promise<JsonRpcResponse> {
  const response = await post(entry, { jsonrpc: "2.0", id: crypto.randomUUID(), method, params });
  if (response.status !== 200) throw new Error(`MCP ${method} answered HTTP ${response.status}: ${await response.text()}`);
  const isEventStream = response.headers.get("content-type")?.startsWith("text/event-stream") ?? false;
  if (!isEventStream) return (await response.json()) as JsonRpcResponse;
  const answer = firstMessageEventData(await response.text());
  if (answer === undefined) throw new Error(`MCP ${method} answered an event stream without a message event`);
  return JSON.parse(answer) as JsonRpcResponse;
}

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
