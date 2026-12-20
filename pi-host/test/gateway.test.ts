/** Gateway routes over pi-ai's faux provider: no real model, no Pi runtime, no network. */
import { beforeEach, describe, expect, test } from "bun:test";
import {
  type AssistantMessage,
  createModels,
  type FauxProviderHandle,
  fauxAssistantMessage,
  fauxProvider,
  fauxText,
  fauxToolCall,
  type Models,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import { createGateway, type GatewayHandler } from "../src/gateway/index.ts";
import { vibeQuotaPayload } from "../src/gateway/request.ts";
import { mapAnthropicUsage, mapMistralUsage } from "../src/gateway/usage.ts";

let faux: FauxProviderHandle;
let gateway: GatewayHandler;
let usageCalls: number;

beforeEach(() => {
  faux = fauxProvider({ provider: "anthropic", models: [{ id: "claude-test", reasoning: true }, { id: "plain" }] });
  const codex = fauxProvider({ provider: "openai-codex", models: [{ id: "gpt-test" }] });
  const models = createModels();
  models.setProvider(faux.provider);
  models.setProvider(codex.provider);
  usageCalls = 0;
  gateway = createGateway(
    async () => models,
    async () => {
      usageCalls++;
      return {};
    },
  );
});

async function call(method: string, path: string, body?: unknown): Promise<Response> {
  const url = new URL(`http://pi-host${path}`);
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
const signedThinking = { type: "thinking" as const, thinking: "let me think", thinkingSignature: "sig-1" };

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

  test("signed thinking_blocks go out (stream and non-stream) and come back in", async () => {
    let seen: TranscriptContext | undefined;
    faux.setResponses([
      fauxAssistantMessage([signedThinking, fauxText("answer")]),
      fauxAssistantMessage([signedThinking, fauxText("answer")]),
      (context) => {
        seen = context;
        return fauxAssistantMessage("second turn");
      },
    ]);
    const request = { model: "anthropic/claude-test", messages: [user("think")], reasoning_effort: "high" };
    const body = await (await call("POST", "/v1/chat/completions", request)).json();
    const message = body.choices[0].message;
    expect(message.reasoning_content).toBe("let me think");
    expect(message.thinking_blocks).toEqual([{ type: "thinking", thinking: "let me think", signature: "sig-1" }]);

    const chunks = await sseChunks(await call("POST", "/v1/chat/completions", { ...request, stream: true }));
    const blockChunks = chunks.filter((chunk) => chunk.choices[0]?.delta.thinking_blocks);
    expect(blockChunks).toHaveLength(1);
    expect(blockChunks[0]!.choices[0]!.delta).toEqual({
      reasoning_content: "",
      thinking_blocks: [{ type: "thinking", thinking: "let me think", signature: "sig-1" }],
    });

    await call("POST", "/v1/chat/completions", {
      ...request,
      messages: [user("think"), { role: "assistant", content: "answer", thinking_blocks: message.thinking_blocks }, user("again")],
    });
    const assistant = seen?.messages.find((entry) => entry.role === "assistant") as AssistantMessage | undefined;
    expect(assistant?.content[0]).toMatchObject({ type: "thinking", thinking: "let me think", thinkingSignature: "sig-1" });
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
    const url = new URL("http://pi-host/v1/chat/completions");
    const response = await gateway(new Request(url, { method: "POST", body: "{" }), url);
    expect(response?.status).toBe(400);
  });
});

describe("GET /usage", () => {
  const payload = {
    five_hour: { utilization: 12, resets_at: "2026-11-19T18:50:00.182073+00:00" },
    limits: [
      { kind: "session", group: "session", percent: 12, resets_at: "2026-11-19T18:50:00.182073+00:00", scope: null },
      { kind: "weekly_all", group: "weekly", percent: 77, resets_at: "2026-11-20T04:00:00+00:00", scope: null },
      { kind: "weekly_scoped", group: "weekly", percent: 97, resets_at: "2026-11-20T04:00:00+00:00", scope: { model: { display_name: "Fable" } } },
      { kind: "other", group: "monthly", percent: 1, resets_at: null },
    ],
  };

  test("maps limits[] to 5h and 7d windows, model-scoped keeps its label", () => {
    expect(mapAnthropicUsage(payload)).toEqual([
      { window: "5h", usedPercent: 12, resetsAt: "2026-11-19T18:50:00.182Z" },
      { window: "7d", usedPercent: 77, resetsAt: "2026-11-20T04:00:00.000Z" },
      { window: "7d", label: "Fable", usedPercent: 97, resetsAt: "2026-11-20T04:00:00.000Z" },
    ]);
  });

  test("falls back to five_hour/seven_day without limits[]", () => {
    expect(mapAnthropicUsage({ five_hour: { utilization: 3, resets_at: null }, seven_day: null })).toEqual([
      { window: "5h", usedPercent: 3, resetsAt: null },
    ]);
  });

  // Mistral's /v1/billing/budget, as the Vibe CLI reads it: the Vibe budget's windows plus the API budget.
  const budget = {
    vibe_budget: {
      usage_percentage: 5.04,
      initial_budget: 127.5,
      currency: "EUR",
      reset_at: "2027-01-01T00:00:00Z",
      payg_enabled: false,
      windows: [{ name: "month", counts_for: "customer", amount: 127.5, used: 6.43, usage_percentage: 5.04, resets_at: "2027-01-01T00:00:00Z" }],
    },
    api_budget: {
      usage_percentage: 100,
      initial_budget: 12.74,
      currency: "EUR",
      reset_at: "2027-01-01T00:00:00Z",
      payg_enabled: false,
      windows: [{ name: "month", counts_for: "customer", amount: 12.74, used: 12.74, usage_percentage: 100, resets_at: "2027-01-01T00:00:00Z" }],
    },
    merged: false,
  };

  test("maps Mistral's budget: the Vibe windows keep their names, the API budget is one api window", () => {
    expect(mapMistralUsage(budget)).toEqual([
      { window: "month", usedPercent: 5.04, resetsAt: "2027-01-01T00:00:00.000Z" },
      { window: "api", usedPercent: 100, resetsAt: "2027-01-01T00:00:00.000Z" },
    ]);
  });

  test("maps a Vibe budget without windows from its top-level percentage, a missing budget is no limit", () => {
    expect(mapMistralUsage({ vibe_budget: { usage_percentage: 3.5, reset_at: "2026-12-24T09:00:00Z" } })).toEqual([
      { window: "month", usedPercent: 3.5, resetsAt: "2026-12-24T09:00:00.000Z" },
    ]);
    expect(mapMistralUsage({})).toEqual([]);
  });

  // Test seam: tokenFor and the Mistral key both read getAuth; neither login touches the network.
  const logins = (ids: string[]) =>
    ({
      getAuth: async (id: string) => {
        if (!ids.includes(id)) return undefined;
        return id === "anthropic" ? { source: "OAuth", auth: { apiKey: "token" } } : { auth: { apiKey: "mstrl-key" } };
      },
    }) as unknown as Models;

  test("without a login no provider is reported and upstream is never called", async () => {
    const response = await call("GET", "/usage");
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ fetchedAt: expect.any(String), reports: [] });
    expect(usageCalls).toBe(0);
  });

  test("reports every configured provider, caches for 60 s, refreshes on ?refresh=1", async () => {
    const seen: { url: string; token: string }[] = [];
    const handler = createGateway(
      async () => logins(["anthropic", "mistral"]),
      async (url, token) => {
        seen.push({ url, token });
        return url.includes("mistral") ? budget : payload;
      },
    );
    const usage = async (path: string) => (await handler(new Request(`http://pi-host${path}`), new URL(`http://pi-host${path}`)))!;

    const first = await usage("/usage");
    expect(first.status).toBe(200);
    const body = await first.json();
    expect(body.reports).toHaveLength(2);
    expect(body.reports[0]).toEqual({ provider: "anthropic", limits: expect.any(Array) });
    expect(body.reports[0].limits).toHaveLength(3);
    expect(body.reports[1]).toEqual({
      provider: "mistral",
      limits: [
        { window: "month", usedPercent: 5.04, resetsAt: "2027-01-01T00:00:00.000Z" },
        { window: "api", usedPercent: 100, resetsAt: "2027-01-01T00:00:00.000Z" },
      ],
    });
    expect(Number.isFinite(Date.parse(body.fetchedAt))).toBe(true);
    expect(seen.sort((a, b) => a.url.localeCompare(b.url))).toEqual([
      { url: "https://api.anthropic.com/api/oauth/usage", token: "token" },
      { url: "https://api.mistral.ai/v1/billing/budget", token: "mstrl-key" },
    ]);

    await usage("/usage");
    expect(seen).toHaveLength(2); // the 60 s cache
    await usage("/usage?refresh=1");
    expect(seen).toHaveLength(4); // refresh bypasses it
  });

  test("a provider whose endpoint refuses carries its error, the other still reports", async () => {
    const seen: string[] = [];
    const handler = createGateway(
      async () => logins(["anthropic", "mistral"]),
      async (url) => {
        seen.push(url);
        if (url.includes("mistral")) throw Object.assign(new Error("HTTP 429"), { status: 429 });
        return payload;
      },
    );
    const usage = async (path: string) => (await handler(new Request(`http://pi-host${path}`), new URL(`http://pi-host${path}`)))!;

    const first = await usage("/usage");
    expect(first.status).toBe(200);
    const body = await first.json();
    expect(body.reports).toEqual([
      { provider: "anthropic", limits: expect.any(Array) },
      { provider: "mistral", error: { message: "HTTP 429", status: 429 } },
    ]);

    await usage("/usage");
    expect(seen).toHaveLength(2); // the failure is cached like a success, until the cache expires
  });

  test("a login that cannot be read is that provider's error, not a missing report", async () => {
    const handler = createGateway(
      async () =>
        ({
          getAuth: async (id: string) => {
            if (id === "mistral") throw new Error("auth.json is locked");
            return undefined;
          },
        }) as unknown as Models,
      async () => payload,
    );
    const response = (await handler(new Request("http://pi-host/usage"), new URL("http://pi-host/usage")))!;

    expect((await response.json()).reports).toEqual([
      { provider: "mistral", error: { message: "auth.json is locked", status: 502 } },
    ]);
  });
});

describe("OMP gateway routing", () => {
  test("Anthropic completions go to OMP with the body intact, other providers stay on Pi", async () => {
    const forwarded: string[] = [];
    const omp = {
      handles: (model: unknown) => typeof model === "string" && model.startsWith("anthropic/"),
      forward: async (_request: Request, body: string) => {
        forwarded.push(body);
        return Response.json({ via: "omp" });
      },
    };
    const models = createModels();
    models.setProvider(fauxProvider({ provider: "anthropic", models: [{ id: "claude-test" }] }).provider);
    const handler = createGateway(async () => models, undefined, omp);
    const post = async (model: string) => {
      const url = new URL("http://pi-host/v1/chat/completions");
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
    const handler = createGateway(async () => models, undefined, { handles: () => false, forward: async () => Response.json({}) });
    const body = JSON.stringify({ model: "anthropic/claude-test", messages: [user("x".repeat(5_000_000))] });
    let parses = 0;
    const { parse } = JSON;
    const { json } = Request.prototype;
    JSON.parse = (text: string, reviver?: Parameters<typeof parse>[1]) => ((parses += Number(text === body)), parse(text, reviver));
    Request.prototype.json = function (this: Request) {
      parses++;
      return json.call(this);
    };
    try {
      const url = new URL("http://pi-host/v1/chat/completions");
      const response = (await handler(new Request(url, { method: "POST", body }), url))!;
      expect(response.status).toBe(200);
      expect(parses).toBe(1);
    } finally {
      JSON.parse = parse;
      Request.prototype.json = json;
    }
  });
});

describe("Mistral Vibe quota", () => {
  const model = (provider: string) => ({ provider }) as Parameters<typeof vibeQuotaPayload>[1];

  test("mistral requests carry metadata.call_source=vibe_code and keep other metadata", () => {
    expect(vibeQuotaPayload({ model: "m", metadata: { a: 1 } }, model("mistral"))).toEqual({ model: "m", metadata: { a: 1, call_source: "vibe_code" } });
  });

  test("other providers are left untouched", () => {
    expect(vibeQuotaPayload({ model: "m" }, model("anthropic"))).toBeUndefined();
  });
});
