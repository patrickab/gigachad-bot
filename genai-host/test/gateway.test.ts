/** Gateway routes over the Pi bridge on pi-ai's faux provider, and over fake bridges: no real model, no Pi runtime, no network. */
import { beforeEach, describe, expect, test } from "bun:test";
import { createModels, type FauxProviderHandle, fauxAssistantMessage, fauxProvider, fauxText, fauxToolCall } from "@earendil-works/pi-ai";
import { type Completer, type Completion, type CompletionBridge, type CompletionChunk, CompletionError, routeCompletions, type UsageBody } from "completion-bridge";
import { createPiBridge } from "completion-bridge/pi";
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

type ToolDelta = { index: number; id?: string; type?: string; function: { name?: string; arguments: string } };
type Delta = { role?: string; content?: string; reasoning_content?: string; thinking_blocks?: unknown[]; tool_calls?: ToolDelta[] };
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

  test("stream without include_usage has no usage chunk", async () => {
    faux.setResponses([fauxAssistantMessage("x")]);
    const chunks = await sseChunks(
      await call("POST", "/v1/chat/completions", { model: "anthropic/plain", messages: [user("hi")], stream: true }),
    );
    expect(chunks.filter((chunk) => chunk.usage)).toEqual([]);
  });

  test("tool calls stream as indexed deltas and finish with tool_calls", async () => {
    faux.setResponses([
      fauxAssistantMessage([fauxText("checking"), fauxToolCall("get_time", { timezone: "Asia/Tokyo" }, { id: "call_1" })], {
        stopReason: "toolUse",
      }),
    ]);
    const tools = [
      {
        type: "function",
        function: { name: "get_time", parameters: { type: "object", properties: { timezone: { type: "string" } } } },
      },
    ];
    const chunks = await sseChunks(
      await call("POST", "/v1/chat/completions", {
        model: "anthropic/claude-test",
        messages: [user("time in Tokyo?")],
        tools,
        tool_choice: "required",
        stream: true,
      }),
    );
    const toolDeltas = chunks.flatMap((chunk) => chunk.choices[0]?.delta.tool_calls ?? []);
    expect(toolDeltas[0]).toEqual({ index: 0, id: "call_1", type: "function", function: { name: "get_time", arguments: "" } });
    expect(toolDeltas.every((delta) => delta.index === 0)).toBe(true);
    const args = toolDeltas.map((delta) => delta.function.arguments).join("");
    expect(JSON.parse(args)).toEqual({ timezone: "Asia/Tokyo" });
    expect(chunks.at(-1)!.choices[0]!.finish_reason).toBe("tool_calls");
  });

  test("unknown or unlisted model is a 404", async () => {
    const unknown = await call("POST", "/v1/chat/completions", { model: "anthropic/nope", messages: [user("hi")] });
    expect(unknown.status).toBe(404);
    const codex = await call("POST", "/v1/chat/completions", { model: "openai-codex/gpt-test", messages: [user("hi")] });
    expect(codex.status).toBe(404);
  });

  test("upstream 400 keeps its status, stream and non-stream", async () => {
    const reject = () => {
      throw new Error('400 {"type":"error","error":{"type":"invalid_request_error","message":"bad"}}');
    };
    faux.setResponses([reject, reject]);
    for (const stream of [false, true]) {
      const response = await call("POST", "/v1/chat/completions", { model: "anthropic/claude-test", messages: [user("hi")], stream });
      expect(response.status).toBe(400);
      expect((await response.json()).error.message).toContain("invalid_request_error");
    }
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
  return { complete: notFaked, models: notFaked, serves: notFaked, usage: notFaked, close() {}, ...operations };
}

/** Serve one request over a gateway on `bridge`. */
async function answer(bridge: CompletionBridge, path: string, init?: RequestInit): Promise<Response> {
  const url = new URL(`http://genai-host${path}`);
  const response = await createGateway(bridge)(new Request(url, init), url);
  if (!response) throw new Error(`no route for ${path}`);
  return response;
}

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

describe("OMP gateway routing", () => {
  test("Anthropic completions go to OMP with the body intact, other providers stay on Pi", async () => {
    const forwarded: string[] = [];
    const omp: Completer = {
      complete: async (request) => {
        forwarded.push(JSON.stringify(request));
        return { type: "completion", completion: { via: "omp" } as unknown as Completion };
      },
      close() {},
    };
    const models = createModels();
    models.setProvider(fauxProvider({ provider: "anthropic", models: [{ id: "claude-test" }] }).provider);
    const handler = createGateway(routeCompletions({ pi: createPiBridge({ models: async () => models }), omp }));
    const post = async (model: string) => {
      const url = new URL("http://genai-host/v1/chat/completions");
      const body = JSON.stringify({ model, messages: [user("hi")] });
      return (await handler(new Request(url, { method: "POST", body, headers: { "content-type": "application/json" } }), url))!;
    };

    expect(await (await post("anthropic/claude-test")).json()).toEqual({ via: "omp" });
    expect(JSON.parse(forwarded[0]).model).toBe("anthropic/claude-test");
    expect((await post("openai/none")).status).toBe(404);
    expect(forwarded).toHaveLength(1);
  });

  test("a completion beside OMP parses its body once", async () => {
    faux.setResponses([fauxAssistantMessage("ok")]);
    const models = createModels();
    models.setProvider(faux.provider);
    const omp = fakeBridge({}); // would fail the completion if the bare id went there
    const handler = createGateway(routeCompletions({ pi: createPiBridge({ models: async () => models }), omp }));
    const body = JSON.stringify({ model: "claude-test", messages: [user("x".repeat(5_000_000))] });
    let parses = 0;
    const { parse } = JSON;
    const { json } = Request.prototype;
    JSON.parse = (text: string, reviver?: Parameters<typeof parse>[1]) => ((parses += Number(text === body)), parse(text, reviver));
    Request.prototype.json = function (this: Request) {
      parses++;
      return json.call(this);
    };
    try {
      const url = new URL("http://genai-host/v1/chat/completions");
      const response = (await handler(new Request(url, { method: "POST", body }), url))!;
      expect(response.status).toBe(200);
      expect(parses).toBe(1);
    } finally {
      JSON.parse = parse;
      Request.prototype.json = json;
    }
  });
});
