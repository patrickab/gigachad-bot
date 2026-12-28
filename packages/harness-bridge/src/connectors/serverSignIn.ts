// Asks an MCP server who it is and whether it needs a login.
import type { Implementation } from "@modelcontextprotocol/sdk/types.js";
import { EngineError } from "../contract";

export const QUESTION_LIMIT_MS = 10_000;
const UNAUTHORIZED = 401;
const CLIENT_INFO = { name: "harness-bridge", version: "1" };

type HttpServer = { url: string; headers?: Record<string, string> };

/** `refusal`: the 401 answer, its body already read; null when the server needs no login. */
type ServerAnswer = { introduction: Implementation | undefined; refusal: Response | null };

export async function needsSignIn(server: HttpServer, signal?: AbortSignal): Promise<boolean> {
  const { refusal } = await askServer(server, signal);
  return refusal !== null;
}

/**
 * Connects to the streamable http server without a login; any address answering 401 counts as a server that refuses.
 * Rejects with `EngineError` `unavailable` when no MCP server answers in time, or with `signal`'s abort.
 */
export async function askServer(server: HttpServer, signal?: AbortSignal): Promise<ServerAnswer> {
  const limit = AbortSignal.timeout(QUESTION_LIMIT_MS);
  const ending = signal === undefined ? limit : AbortSignal.any([limit, signal]);
  const { Client } = await import("@modelcontextprotocol/sdk/client/index.js");
  const { StreamableHTTPClientTransport, StreamableHTTPError } = await import(
    "@modelcontextprotocol/sdk/client/streamableHttp.js"
  );
  const { ResultSchema } = await import("@modelcontextprotocol/sdk/types.js");
  signal?.throwIfAborted();
  // The MCP SDK is imported above, at the first question, so that the package entry stays light.

  let refusal: Response | null = null;
  const fetchNotingRefusal = async (url: string | URL, init?: RequestInit) => {
    const response = await fetch(url, init);
    if (response.status === UNAUTHORIZED) refusal = response;
    return response;
  };
  const client = new Client(CLIENT_INFO);
  // Closing ends every request of the client, also the ones that take no signal.
  const close = () => void client.close();
  ending.addEventListener("abort", close);
  try {
    await client.connect(
      new StreamableHTTPClientTransport(new URL(server.url), {
        requestInit: { headers: server.headers },
        fetch: fetchNotingRefusal,
      }),
    );
    // Some servers let everyone connect and ask for the login only when tools are listed.
    const hasTools = client.getServerCapabilities()?.tools !== undefined;
    if (hasTools) await client.request({ method: "tools/list" }, ResultSchema);
    return { introduction: client.getServerVersion(), refusal: null };
  } catch (cause) {
    signal?.throwIfAborted();
    const isRefused = cause instanceof StreamableHTTPError && cause.code === UNAUTHORIZED;
    if (isRefused) return { introduction: client.getServerVersion(), refusal };
    throw noServerAt(server.url);
  } finally {
    ending.removeEventListener("abort", close);
    await client.close();
  }
}

/** Names the host alone: an address can hold a secret. */
export function noServerAt(url: string): EngineError {
  return new EngineError("unavailable", `No MCP server answers at ${new URL(url).host}`);
}
