/** Gateway routes over the Pi bridge on pi-ai's faux provider, and over fake bridges: no real model, no Pi runtime, no network. */
import { beforeEach, describe, expect, test } from "bun:test";
import { createModels, type FauxProviderHandle, fauxAssistantMessage, fauxProvider, fauxToolCall } from "@earendil-works/pi-ai";
import { type Completer, type CompletionBridge, type CompletionChunk, CompletionError, type UsageBody } from "completion-bridge";
import { createPiBridge } from "completion-bridge/pi";
import { handleCheapAnswer } from "../src/gateway/cheapModel.ts";
import { createGateway, type GatewayHandler } from "../src/gateway/index.ts";

let faux: FauxProviderHandle;
let gateway: GatewayHandler;

beforeEach(() => {
  faux = fauxProvider({ provider: "anthropic", models: [{ id: "claude-test", reasoning: true }, { id: "plain" }] });
  const codex = fauxProvider({ provider: "openai-codex", models: [{ id: "gpt-test" }] });
  const models = createModels();
  models.setProvider(faux.provider);
  models.setProvider(codex.provider);
  gateway = createGateway(createPiBridge({ models: async () => models }));
});

async function call(method: string, path: string, body?: unknown): Promise<Response> {
  const url = new URL(`http://genai-host${path}`);
  const init = body === undefined ? { method } : { method, body: JSON.stringify(body), headers: { "content-type": "application/json" } };
  const response = await gateway(new Request(url, init), url);
  if (!response) throw new Error(`no route for ${method} ${path}`);
  return response;
}

type Delta = { role?: string; content?: string };
type Chunk = { choices: { index: number; delta: Delta; finish_reason: string | null }[]; usage?: { total_tokens: number } };

/** The JSON chunks of an SSE body, after checking it ends with `[DONE]`. */
async function sseChunks(response: Response): Promise<Chunk[]> {
  const frames = (await response.text()).split("\n\n").filter(Boolean).map((frame) => frame.replace(/^data: /, ""));
  expect(frames.at(-1)).toBe("[DONE]");
  return frames.slice(0, -1).map((data) => JSON.parse(data) as Chunk);
}

const user = (content: string) => ({ role: "user", content });

describe("GET /v1/models", () => {
  test("lists D13 providers with their thinking ladder, no Codex", async () => {
    const body = await (await call("GET", "/v1/models")).json();
    const byId = Object.fromEntries(body.data.map((model: { id: string }) => [model.id, model]));
    expect(Object.keys(byId).sort()).toEqual(["anthropic/claude-test", "anthropic/plain"]);
    expect(byId["anthropic/claude-test"].thinking_levels).toContain("high");
    expect(byId["anthropic/plain"].thinking_levels).toEqual([]);
    expect(byId["anthropic/plain"]).toMatchObject({ object: "model", owned_by: "anthropic", reasoning: false });
  });
});

describe("POST /v1/chat/completions", () => {
  test("non-stream returns an OpenAI completion", async () => {
    faux.setResponses([fauxAssistantMessage("hello there")]);
    const response = await call("POST", "/v1/chat/completions", { model: "anthropic/claude-test", messages: [user("hi")] });
    expect(response.status).toBe(200);
    const body = await response.json();
    expect(body.object).toBe("chat.completion");
    expect(body.model).toBe("anthropic/claude-test");
    expect(body.choices[0]).toMatchObject({ message: { role: "assistant", content: "hello there" }, finish_reason: "stop" });
    expect(body.usage.total_tokens).toBe(body.usage.prompt_tokens + body.usage.completion_tokens);
  });

  test("stream sends role, content deltas, finish, usage chunk, then [DONE]", async () => {
    faux.setResponses([fauxAssistantMessage("streamed answer with several tokens")]);
    const response = await call("POST", "/v1/chat/completions", {
      model: "claude-test",
      messages: [user("hi")],
      stream: true,
      stream_options: { include_usage: true },
    });
    expect(response.headers.get("content-type")).toBe("text/event-stream");
    const chunks = await sseChunks(response);
    const usage = chunks.at(-1)!;
    expect(usage.choices).toEqual([]);
    expect(usage.usage!.total_tokens).toBeGreaterThan(0);
    expect(chunks.at(-2)!.choices[0]).toEqual({ index: 0, delta: {}, finish_reason: "stop" });
    expect(chunks[0]!.choices[0]!.delta).toEqual({ role: "assistant", content: "" });
    const text = chunks.slice(1, -2).map((chunk) => chunk.choices[0]!.delta.content).join("");
    expect(text).toBe("streamed answer with several tokens");
  });

  test("malformed JSON body is a 400", async () => {
    const url = new URL("http://genai-host/v1/chat/completions");
    const response = await gateway(new Request(url, { method: "POST", body: "{" }), url);
    expect(response?.status).toBe(400);
  });
});

/** A bridge whose operations the test names; the others fail. */
function fakeBridge(operations: Partial<CompletionBridge>): CompletionBridge {
  const notFaked = async () => {
    throw new Error("this bridge operation is not faked");
  };
  return {
    complete: notFaked,
    models: notFaked,
    serves: notFaked,
    usage: notFaked,
    redeemUsageReset: notFaked,
    relieve: notFaked,
    hasCredit: notFaked,
    spent: notFaked,
    close() {},
    ...operations,
  };
}

/** Serve one request over a gateway on `bridge`. */
async function answer(bridge: CompletionBridge, path: string, init?: RequestInit): Promise<Response> {
  const url = new URL(`http://genai-host${path}`);
  const response = await createGateway(bridge)(new Request(url, init), url);
  if (!response) throw new Error(`no route for ${path}`);
  return response;
}

test("an agent's process gets the way around a limit and reports what a call on a key cost", async () => {
  const spends: unknown[] = [];
  const bridge = fakeBridge({
    relieve: async (provider) => ({ account: provider, key: "k", until: "2027-01-01T00:00:00Z" }),
    spent: async (spend) => void spends.push(spend),
  });
  const post = (path: string, body: object) => answer(bridge, path, { method: "POST", body: JSON.stringify(body) });
  const relief = await post("/v1/relief", { provider: "anthropic" });
  expect(relief.headers.get("cache-control")).toBe("no-store");
  expect(await relief.json()).toEqual({ account: "anthropic", key: "k", until: "2027-01-01T00:00:00Z" });
  expect((await post("/v1/relief", {})).status).toBe(400);
  const spend = { account: "a", keySavedAt: "2026-12-28T10:00:00Z", usd: 0.5, isRefused: false };
  expect((await post("/v1/spend", spend)).status).toBe(204);
  expect((await post("/v1/spend", { account: "a" })).status).toBe(400);
  expect(spends).toEqual([spend]);
});

test("a waiting agent learns whether paid credit takes over", async () => {
  const bridge = fakeBridge({ hasCredit: async (provider) => provider === "anthropic" });
  expect(await (await answer(bridge, "/usage/credit?provider=anthropic")).json()).toEqual({ isAvailable: true });
  expect(await (await answer(bridge, "/usage/credit")).json()).toEqual({ isAvailable: false });
});

test("a usage reset is redeemed with its grant and request id", async () => {
  const bridge = fakeBridge({ redeemUsageReset: async ({ grantId, requestId }) => (grantId === "g" && requestId === "r" ? "reset" : "unavailable") });
  const reset = (body: object) => answer(bridge, "/usage/reset", { method: "POST", body: JSON.stringify(body) });
  expect(await (await reset({ grant_id: "g", request_id: "r" })).json()).toEqual({ result: "reset" });
  expect((await reset({ grant_id: "g" })).status).toBe(400);
});

describe("chat completions over HTTP", () => {
  const request = { model: "anthropic/claude-test", messages: [user("hi")] };
  const post = (bridge: CompletionBridge, body: object, signal?: AbortSignal) =>
    answer(bridge, "/v1/chat/completions", { method: "POST", body: JSON.stringify(body), signal });
  const failing = (error: Error) => fakeBridge({ complete: () => Promise.reject(error) });

  const upstreamBody = { type: "error", error: { type: "rate_limit_error", message: "slow down" }, request_id: "req-1" };
  test.each([
    { label: "a CompletionError with a body", error: new CompletionError(429, "slow down", upstreamBody), status: 429, expected: upstreamBody },
    {
      label: "a CompletionError without a body",
      error: new CompletionError(404, "unknown model"),
      status: 404,
      expected: { error: { message: "unknown model", type: "gateway_error", code: 404 } },
    },
    {
      label: "any other error",
      error: new Error("broken"),
      status: 500,
      expected: { error: { message: "broken", type: "gateway_error", code: 500 } },
    },
  ])("$label answers $status, stream and non-stream", async ({ error, status, expected }) => {
    for (const stream of [false, true]) {
      const response = await post(failing(error), { ...request, stream });
      expect(response.status).toBe(status);
      expect(await response.json()).toEqual(expected);
    }
  });

  test("a failure mid-stream is a frame followed by [DONE]", async () => {
    const chunk: CompletionChunk = { id: "c1", object: "chat.completion.chunk", created: 1, model: request.model, choices: [] };
    const failure = { error: { message: "connection lost", type: "gateway_error" } };
    async function* chunks() {
      yield chunk;
      yield failure;
    }
    const response = await post(fakeBridge({ complete: async () => ({ type: "stream", chunks: chunks() }) }), { ...request, stream: true });
    expect(response.status).toBe(200);
    expect(response.headers.get("cache-control")).toBe("no-cache");
    expect(await response.text()).toBe(`data: ${JSON.stringify(chunk)}\n\ndata: ${JSON.stringify(failure)}\n\ndata: [DONE]\n\n`);
  });

  /** A bridge whose stream stays silent until its signal aborts, and that signal. */
  function silentStream() {
    const given: { signal?: AbortSignal } = {};
    const bridge = fakeBridge({
      complete: async (_request, signal) => {
        given.signal = signal;
        async function* chunks(): AsyncGenerator<CompletionChunk> {
          await new Promise((resolve) => signal.addEventListener("abort", resolve, { once: true }));
        }
        return { type: "stream", chunks: chunks() };
      },
    });
    return { bridge, given };
  }

  test("cancelling the response body aborts the completion", async () => {
    const { bridge, given } = silentStream();
    const response = await post(bridge, { ...request, stream: true });
    expect(given.signal?.aborted).toBe(false);
    await response.body?.cancel();
    expect(given.signal?.aborted).toBe(true);
  });

  test("aborting the request aborts the completion", async () => {
    const { bridge, given } = silentStream();
    const client = new AbortController();
    await post(bridge, { ...request, stream: true }, client.signal);
    expect(given.signal?.aborted).toBe(false);
    client.abort();
    expect(given.signal?.aborted).toBe(true);
  });

  test("every field the client sent reaches the bridge unchanged", async () => {
    const seen: unknown[] = [];
    const bridge = fakeBridge({
      complete: async (completionRequest) => {
        seen.push(completionRequest);
        throw new CompletionError(400, "seen enough");
      },
    });
    const body = { ...request, temperature: 0.3, metadata: { user_id: "u1" }, messages: [{ ...user("hi"), cache_control: { type: "ephemeral" } }] };
    await post(bridge, body);
    expect(seen).toEqual([body]);
  });
});

describe("GET /usage", () => {
  test("answers the bridge's body, passes ?refresh=1 on and keeps a failure's status", async () => {
    const body: UsageBody = { fetchedAt: "2026-11-19T18:50:00.000Z", reports: [{ provider: "anthropic", limits: [] }] };
    const refreshes: (boolean | undefined)[] = [];
    const bridge = fakeBridge({
      usage: async (options) => {
        refreshes.push(options?.refresh);
        return body;
      },
    });
    const response = await answer(bridge, "/usage");
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual(body);
    await answer(bridge, "/usage?refresh=1");
    expect(refreshes).toEqual([false, true]);

    for (const [error, status] of [[new CompletionError(503, "no login"), 503], [new Error("no login"), 502]] as const) {
      const failed = await answer(fakeBridge({ usage: () => Promise.reject(error) }), "/usage");
      expect(failed.status).toBe(status);
      expect(await failed.json()).toEqual({ error: { message: "no login", status } });
    }
  });
});

describe("POST /cheap/answers", () => {
  // The faux provider answers, whichever model the cheap tier names.
  const cheapBridge = (): Pick<Completer, "complete"> => {
    const models = createModels();
    models.setProvider(faux.provider);
    const bridge = createPiBridge({ models: async () => models });
    return { complete: (request, signal) => bridge.complete({ ...request, model: "anthropic/plain" }, signal) };
  };
  const ask = (path: string, init?: RequestInit) => {
    const url = new URL(path, "http://host");
    return handleCheapAnswer(new Request(url, init), url, cheapBridge());
  };
  const post = (body: unknown) => ask("/cheap/answers", { method: "POST", body: JSON.stringify(body) });
  const question = { request: "translate", contract: "finding_translation" };

  test("gives the arguments of the model's call as given, with model and cost", async () => {
    const handedOver = { summary: "fine", unexpected: 1 };
    faux.setResponses([fauxAssistantMessage([fauxToolCall("finding_translation", handedOver)], { stopReason: "toolUse" })]);

    const response = await post(question);

    expect(response?.status).toBe(200);
    expect(await response?.json()).toEqual({ text: JSON.stringify(handedOver), model: "anthropic/plain", usd: 0 });
  });

  test("is an error status when the model answers in prose", async () => {
    faux.setResponses([fauxAssistantMessage("here are your findings")]);
    expect((await post(question))?.status).toBe(502);
  });

  test.each([
    ["a blank request", { ...question, request: " " }],
    ["a missing contract", { request: "translate" }],
    ["an unknown contract", { ...question, contract: "submit_verdict" }],
  ])("refuses %s", async (_case, body) => {
    expect((await post(body))?.status).toBe(400);
  });

  test("takes POST alone and leaves other paths alone", async () => {
    expect(await ask("/v1/models")).toBeUndefined();
    expect((await ask("/cheap/answers"))?.status).toBe(405);
  });
});
