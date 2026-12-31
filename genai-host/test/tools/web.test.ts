// web_search and web_fetch through the MCP endpoint, with every request off loopback answered by a stub (no network)
// and the configuration in a temporary PI_CODING_AGENT_DIR.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { ToolContext } from "harness-bridge/tools";
import { webTools } from "../../src/tools/web";
import { setEnvironment, temporaryFolder } from "../support/fixtures";
import { fakeToolDeps, startToolServer, type TestToolServer } from "../support/toolServer";

type Stub = (request: Request) => Response | Promise<Response>;

const KEY_VARIABLES = ["OPENAI_API_KEY", "EXA_API_KEY", "BRAVE_API_KEY", "PI_CODING_AGENT_DIR"] as const;
const realFetch = globalThis.fetch;

let configDir: string;
let toolServer: TestToolServer | undefined;
let externalRequests: Request[];

beforeEach(async () => {
  configDir = temporaryFolder();
  for (const name of KEY_VARIABLES) setEnvironment(name, undefined);
  setEnvironment("PI_CODING_AGENT_DIR", configDir);
  externalRequests = [];
});

afterEach(async () => {
  await toolServer?.close();
  toolServer = undefined;
  globalThis.fetch = realFetch;
});

async function writeConfig(config: object): Promise<void> {
  await writeFile(join(configDir, "web-search.json"), JSON.stringify(config));
}

/** Answers every request that does not go to loopback (the test's own MCP client) with `stub`. */
function stubNetwork(stub: Stub): void {
  globalThis.fetch = Object.assign(async (input: RequestInfo | URL, init?: RequestInit) => {
    const request = new Request(input, init);
    if (new URL(request.url).hostname === "127.0.0.1") return realFetch(request);
    externalRequests.push(request);
    return stub(request);
  }, { preconnect: realFetch.preconnect });
}

async function startWebTools(): Promise<TestToolServer> {
  toolServer = await startToolServer({ tools: webTools(fakeToolDeps()) });
  return toolServer;
}

test("a search returns the provider's results as text", async () => {
  await writeConfig({ exaApiKey: "exa-secret-key", searchRouting: { providers: ["exa"], fallbackOn: ["transient"] } });
  stubNetwork(() => Response.json({
    results: [{ title: "Bun docs", url: "https://bun.sh/docs", highlights: ["Bun is a fast JavaScript runtime."] }],
  }));
  const server = await startWebTools();

  const result = await server.callTool("web_search", { query: "what is bun" });

  expect(result.isError).toBe(false);
  expect(result.text).toContain("**Provider:** exa");
  expect(result.text).toContain("Bun is a fast JavaScript runtime.");
  expect(result.text).toContain("1. Bun docs\n   https://bun.sh/docs");
  expect(externalRequests[0].headers.get("x-api-key")).toBe("exa-secret-key");
});

test("a failure kind the routing lists moves on to the next provider", async () => {
  process.env.OPENAI_API_KEY = "openai-secret-key";
  process.env.BRAVE_API_KEY = "brave-secret-key";
  await writeConfig({ searchRouting: { providers: ["openai", "brave"], fallbackOn: ["transient"] } });
  stubNetwork((request) => request.url.startsWith("https://api.openai.com")
    ? new Response("upstream down", { status: 503 })
    : Response.json({ web: { results: [{ title: "<strong>Bun</strong> &amp; Node", url: "https://bun.sh", description: "Runtime" }] } }));
  const server = await startWebTools();

  const result = await server.callTool("web_search", { query: "bun" });

  expect(result.isError).toBe(false);
  expect(result.text).toContain("**Provider:** brave");
  expect(result.text).toContain("Runtime\nSource: Bun & Node (https://bun.sh)");
});

test("a provider error is a tool error that never shows the key", async () => {
  await writeConfig({ braveApiKey: "brave-secret-key", searchRouting: { providers: ["brave"], fallbackOn: ["quota"] } });
  stubNetwork(() => new Response("invalid token brave-secret-key", { status: 401 }));
  const server = await startWebTools();

  const result = await server.callTool("web_search", { query: "bun" });

  expect(result.isError).toBe(true);
  expect(result.text).toContain("brave search failed (auth): Brave Search API error 401");
  expect(result.text).not.toContain("brave-secret-key");
});

type Reply = () => Response;

/** An OpenAI answer in the streamed form the search asks for. */
const streamed = (...events: object[]) =>
  new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""));
const completed = (...output: object[]) => streamed({ type: "response.completed", response: { output } });

const failureKinds = ["auth", "invalid-request", "quota", "transient", "network", "invalid-response", "unknown"];
const httpError = (status: number, body = ""): Reply => () => new Response(body, { status });
const streamError = (code: string, message: string): Reply => () => streamed({ type: "error", error: { code, message } });
const throwing = (error: Error): Reply => () => {
  throw error;
};

test.each<[string, Reply, string, string?]>([
  ["status 400", httpError(400), "invalid-request"],
  ["status 401", httpError(401), "auth"],
  ["status 402", httpError(402), "quota"],
  ["status 403", httpError(403), "auth"],
  ["status 408", httpError(408), "transient"],
  ["status 422", httpError(422), "invalid-request"],
  ["status 425", httpError(425), "transient"],
  ["status 429", httpError(429), "quota"],
  ["status 500", httpError(500), "transient"],
  ["status 503", httpError(503), "transient"],
  ["status 404", httpError(404), "unknown"],
  ["a quota problem under another status", httpError(409, '{"code":"insufficient_quota"}'), "quota"],
  ["a login problem under another status", httpError(404, "Unauthorized"), "auth"],
  ["an invalid request under another status", httpError(404, '{"type":"invalid_request_error"}'), "invalid-request"],
  ["a rate limit inside a stream", streamError("rate_limit_exceeded", "Slow down"), "quota"],
  ["a bad key inside a stream", streamError("invalid_api_key", "Wrong key"), "auth"],
  ["a server error inside a stream", streamError("server_error", "Try again"), "transient"],
  ["a status named inside a stream", streamError("failed", "Upstream status 429"), "quota"],
  ["a timeout", throwing(new DOMException("The operation timed out.", "TimeoutError")), "network"],
  ["a lost connection", throwing(new TypeError("Unable to connect")), "network"],
  ["an answer that is not JSON", () => new Response("{oops"), "invalid-response"],
  ["an answer without output", () => new Response("data: [DONE]\n"), "invalid-response"],
  ["an answer without a search", () => completed({ type: "message", content: [{ text: "Bun" }] }), "invalid-response"],
  ["a failed stream that says nothing", () => new Response('data: {"type":"response.failed"}\n'), "invalid-response"],
  ["an Exa answer that is not JSON", () => new Response("<html>"), "unknown", "exa"],
])("%s decides whether the next provider is asked", async (_name, reply, kind, first = "openai") => {
  Object.assign(process.env, { OPENAI_API_KEY: "openai-key", EXA_API_KEY: "exa-key", BRAVE_API_KEY: "brave-key" });
  stubNetwork((request) => request.url.startsWith("https://api.search.brave.com") ? Response.json({}) : reply());
  const server = await startWebTools();
  const searchFallingBackOn = async (fallbackOn: string[]) => {
    await writeConfig({ searchRouting: { providers: [first, "brave"], fallbackOn } });
    return server.callTool("web_search", { query: "bun" });
  };

  const listed = await searchFallingBackOn([kind]);
  const unlisted = await searchFallingBackOn(failureKinds.filter((other) => other !== kind));

  expect(listed.text).toContain("**Provider:** brave");
  expect(unlisted.text).toContain(`${first} search failed (${kind})`);
  expect(externalRequests).toHaveLength(3);
});

test("a streamed search answer is read with its cited sources", async () => {
  process.env.OPENAI_API_KEY = "openai-secret-key";
  await writeConfig({ searchRouting: { providers: ["openai"], fallbackOn: [] } });
  const citation = { type: "url_citation", url: "https://bun.sh?utm_source=openai", title: "Bun" };
  stubNetwork(() => completed(
    { type: "web_search_call" },
    { type: "message", content: [{ text: "Bun is a runtime.", annotations: [citation] }] },
  ));
  const server = await startWebTools();

  const result = await server.callTool("web_search", { query: "bun" });

  expect(result.isError).toBe(false);
  expect(result.text).toContain("Bun is a runtime.");
  expect(result.text).toContain("1. Bun\n   https://bun.sh");
});

const htmlPage = (html: string) => new Response(html, { headers: { "content-type": "text/html; charset=utf-8" } });

test("a fetch returns the page as readable Markdown", async () => {
  const article = "<p>Bun ships a bundler, a test runner and a package manager in one binary.</p>".repeat(5);
  const html = `<html><head><title>Bun</title><script>trackVisitor()</script></head>
    <body><nav><a href="/">Home</a></nav><article><h2>About Bun</h2>${article}</article></body></html>`;
  stubNetwork(() => htmlPage(html));
  const server = await startWebTools();

  const result = await server.callTool("web_fetch", { url: "https://bun.sh/about" });

  expect(result.isError).toBe(false);
  expect(result.text).toContain("Bun ships a bundler, a test runner and a package manager in one binary.");
  expect(result.text).not.toContain("trackVisitor");
  expect(result.text).not.toContain("<p>");
  expect(result.text).toContain("## About Bun");
});

test("a page without readable content is a tool error", async () => {
  stubNetwork(() => htmlPage("<html><body></body></html>"));
  const server = await startWebTools();

  const result = await server.callTool("web_fetch", { url: "https://example.com/empty" });

  expect(result).toEqual({ text: "Error: Could not extract readable content from HTML structure", isError: true });
});

test("a call cancelled while its page is converted ends", async () => {
  const call = new AbortController();
  // Large enough to take seconds to convert, so the cancel arrives in the middle of it
  const html = `<html><body><article>${"<p>A <em>long</em> article, sentence by sentence.</p>".repeat(40_000)}</article></body></html>`;
  stubNetwork(() => {
    setTimeout(() => call.abort(), 200);
    return htmlPage(html);
  });
  const fetchPage = webTools(fakeToolDeps()).find((tool) => tool.name === "web_fetch")!;
  const context = { role: "coding", signal: call.signal } as unknown as ToolContext;

  await expect(fetchPage.call({ url: "https://example.com/long" }, context)).rejects.toThrow("aborted");
});

test("a long page comes in slices that offset continues", async () => {
  await writeConfig({ maxInlineContentChars: 10 });
  stubNetwork(() => new Response("0123456789abcdefghij", { headers: { "content-type": "text/plain" } }));
  const server = await startWebTools();

  const first = await server.callTool("web_fetch", { url: "https://example.com/notes.txt" });
  const second = await server.callTool("web_fetch", { url: "https://example.com/notes.txt", offset: 10 });

  expect(first.text).toStartWith("0123456789\n\n---\nShowing chars 0-10 of 20. Call web_fetch with offset: 10");
  expect(second.text).toBe("abcdefghij");
});

const MEGABYTE = 1024 * 1024;
const OVERSIZED_MEGABYTES = 50;

/** A text page ten times the size limit that records how much of it was taken and whether it was given up. */
function oversizedPage(headers: Record<string, string> = {}) {
  const taken = { bytes: 0, isCancelled: false };
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      taken.bytes += MEGABYTE;
      controller.enqueue(new Uint8Array(MEGABYTE));
      if (taken.bytes === OVERSIZED_MEGABYTES * MEGABYTE) controller.close();
    },
    cancel() {
      taken.isCancelled = true;
    },
  }, { highWaterMark: 0 });
  return { taken, response: new Response(body, { headers: { "content-type": "text/plain", ...headers } }) };
}

test("a page whose content-length is over the limit is refused without reading it", async () => {
  const { taken, response } = oversizedPage({ "content-length": String(OVERSIZED_MEGABYTES * MEGABYTE) });
  stubNetwork(() => response);
  const server = await startWebTools();

  const result = await server.callTool("web_fetch", { url: "https://example.com/huge.txt" });

  expect(result).toEqual({ text: "Error: Response too large (50MB)", isError: true });
  expect(taken).toEqual({ bytes: 0, isCancelled: true });
});

test("a page without content-length is cancelled once it passes the limit", async () => {
  const { taken, response } = oversizedPage();
  stubNetwork(() => response);
  const server = await startWebTools();

  const result = await server.callTool("web_fetch", { url: "https://example.com/huge.txt" });

  expect(result).toEqual({ text: "Error: Response too large (6MB)", isError: true });
  expect(taken).toEqual({ bytes: 6 * MEGABYTE, isCancelled: true });
});

test("a failed page fetch is a tool error", async () => {
  stubNetwork(() => new Response("gone", { status: 404, statusText: "Not Found" }));
  const server = await startWebTools();

  const result = await server.callTool("web_fetch", { url: "https://example.com/missing" });

  expect(result).toEqual({ text: "Error: HTTP 404: Not Found", isError: true });
});

test("a cancelled page fetch throws", async () => {
  const call = new AbortController();
  stubNetwork((request) => {
    call.abort();
    throw request.signal.reason;
  });
  const fetchPage = webTools(fakeToolDeps()).find((tool) => tool.name === "web_fetch")!;
  const context = { role: "coding", signal: call.signal } as unknown as ToolContext;

  await expect(fetchPage.call({ url: "https://example.com/slow" }, context)).rejects.toThrow("aborted");
});

test("only a chat gets the sources as structured content, each address once", async () => {
  await writeConfig({ exaApiKey: "exa-secret-key", searchRouting: { providers: ["exa"], fallbackOn: ["transient"] } });
  stubNetwork(() => Response.json({ results: [{ title: "Bun docs", url: "https://bun.sh/docs", highlights: ["Fast."] }] }));
  const search = webTools(fakeToolDeps()).find((tool) => tool.name === "web_search")!;
  const callAs = (role: string) =>
    search.call({ queries: ["bun", "bun docs"] }, { role, signal: new AbortController().signal } as unknown as ToolContext);

  const chat = await callAs("chat");
  const thread = await callAs("coding");

  expect(chat.structured).toEqual({ sources: [{ title: "Bun docs", url: "https://bun.sh/docs" }] });
  expect(thread.structured).toBeUndefined();
  expect(thread.text).toBe(chat.text);
});

test("a chat cannot read this host's own services, an agent can", async () => {
  const service = Bun.serve({ port: 0, hostname: "127.0.0.1", fetch: () => new Response("internal-only") });
  const fetchPage = webTools(fakeToolDeps()).find((tool) => tool.name === "web_fetch")!;
  const callAs = (role: string) =>
    fetchPage.call({ url: service.url.href }, { role, signal: new AbortController().signal } as unknown as ToolContext);
  try {
    expect(await callAs("chat")).toMatchObject({ isError: true, text: expect.stringContaining("not a public address") });
    expect(await callAs("coding")).toMatchObject({ text: "internal-only" });
  } finally {
    service.stop(true);
  }
});
