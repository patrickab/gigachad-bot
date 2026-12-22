// Lists the tools an HTTP MCP server offers, with the size of each tool's definition in characters.
// - Provides: `listMcpToolSizes`, used by `src/t3/contextBreakdown.ts` (through a dynamic import, so the adapter loads
//   the SDK only when a breakdown asks) to size the MCP part of a session's context.
// - Consumes: the server's `url` and `headers` from the session's `AgentDefinition.mcpServers`; the MCP SDK client.
// A server that cannot be reached within the timeout answers `null`: the caller keeps its own estimate.
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StreamableHTTPClientTransport } from "@modelcontextprotocol/sdk/client/streamableHttp.js";

/** A tool's name as the server lists it and the characters of its definition (name, description, input schema). */
export type McpToolSize = { name: string; characters: number };

const LIST_TIMEOUT_MS = 3000;

/** A server's tools rarely change during a session; one listing per server address and headers. */
const sizesByServer = new Map<string, Promise<McpToolSize[] | null>>();

export function listMcpToolSizes(server: { url: string; headers?: Record<string, string> }): Promise<McpToolSize[] | null> {
  const key = JSON.stringify([server.url, server.headers ?? {}]);
  let sizes = sizesByServer.get(key);
  if (sizes === undefined) {
    sizes = listed(server).then((result) => {
      if (result === null) sizesByServer.delete(key);
      return result;
    });
    sizesByServer.set(key, sizes);
  }
  return sizes;
}

async function listed(server: { url: string; headers?: Record<string, string> }): Promise<McpToolSize[] | null> {
  let url: URL;
  try {
    url = new URL(server.url);
  } catch {
    return null;
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return null;
  const client = new Client({ name: "harness-bridge-context-breakdown", version: "1" });
  const transport = new StreamableHTTPClientTransport(url, { requestInit: { headers: server.headers ?? {} } });
  const timeout = new Promise<null>((resolve) => setTimeout(() => resolve(null), LIST_TIMEOUT_MS));
  try {
    const result = await Promise.race([
      (async () => {
        await client.connect(transport);
        const tools: McpToolSize[] = [];
        let cursor: string | undefined;
        do {
          const page = await client.listTools(cursor === undefined ? {} : { cursor });
          for (const tool of page.tools) {
            const definition = { name: tool.name, description: tool.description ?? "", inputSchema: tool.inputSchema };
            tools.push({ name: tool.name, characters: JSON.stringify(definition).length });
          }
          cursor = page.nextCursor;
        } while (cursor !== undefined);
        return tools;
      })(),
      timeout,
    ]);
    return result;
  } catch {
    return null;
  } finally {
    void client.close().catch(() => {});
  }
}
