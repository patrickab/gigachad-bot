// The Pi bridge's completions on pi-ai's faux provider: text, tools, images, reasoning, refusals, breaks and aborts.
import { beforeEach, describe, expect, test } from "bun:test";
import {
  type AssistantMessage,
  createAssistantMessageEventStream,
  createModels,
  type FauxProviderHandle,
  fauxAssistantMessage,
  fauxProvider,
  fauxText,
  fauxToolCall,
  getCurrentTools,
  type Models,
  type Provider,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import {
  type Completion,
  type CompletionBridge,
  type CompletionChunk,
  CompletionError,
  type CompletionMessage,
  type CompletionRequest,
  type StreamFailure,
  type ThinkingLevel,
} from "../../src/index";
import { createPiBridge } from "../../src/pi/index";
import { vibeQuotaPayload } from "../../src/pi/request";

let faux: FauxProviderHandle;
let bridge: CompletionBridge;

function modelsOf(...providers: FauxProviderHandle["provider"][]): Models {
  const models = createModels();
  for (const provider of providers) models.setProvider(provider);
  return models;
}

beforeEach(() => {
  faux = fauxProvider({ provider: "anthropic", models: [{ id: "claude-test", reasoning: true }, { id: "plain" }] });
  const codex = fauxProvider({ provider: "openai-codex", models: [{ id: "gpt-test" }] });
  const models = modelsOf(faux.provider, codex.provider);
  bridge = createPiBridge({ models: async () => models });
});

async function complete(request: CompletionRequest): Promise<Completion> {
  const result = await bridge.complete(request, new AbortController().signal);
  if (result.type !== "completion") throw new Error(`expected a completion, got a ${result.type}`);
  return result.completion;
}

const isChunk = (value: CompletionChunk | StreamFailure): value is CompletionChunk => !("error" in value);

async function openStream(request: CompletionRequest, signal = new AbortController().signal) {
  const result = await bridge.complete({ ...request, stream: true }, signal);
  if (result.type !== "stream") throw new Error(`expected a stream, got a ${result.type}`);
  return result.chunks;
}

async function streamedChunks(request: CompletionRequest): Promise<CompletionChunk[]> {
  const values = await Array.fromAsync(await openStream(request));
  expect(values.every(isChunk)).toBe(true);
  return values.filter(isChunk);
}

const deltasOf = (chunks: CompletionChunk[]) => chunks.flatMap((chunk) => chunk.choices.map((choice) => choice.delta));
const textOf = (chunks: CompletionChunk[]) => deltasOf(chunks).map((delta) => delta.content ?? "").join("");
const finishReasonsOf = (chunks: CompletionChunk[]) =>
  chunks.flatMap((chunk) => chunk.choices.flatMap((choice) => choice.finish_reason ?? []));

const user = (content: string) => ({ role: "user" as const, content });
const signedThinking = { type: "thinking" as const, thinking: "let me think", thinkingSignature: "sig-1" };

test("a completion answers the text with its token counts", async () => {
  faux.setResponses([fauxAssistantMessage("Sunny, 21 °C")]);
  const completion = await complete({ model: "anthropic/claude-test", messages: [user("weather?")] });
  expect(completion.object).toBe("chat.completion");
  expect(completion.choices).toHaveLength(1);
  expect(completion.choices[0]).toMatchObject({ message: { role: "assistant", content: "Sunny, 21 °C" }, finish_reason: "stop" });
  expect(completion.usage.prompt_tokens + completion.usage.completion_tokens).toBe(completion.usage.total_tokens);
});

test.each([false, true])("a stream ends with the usage only when asked (%p)", async (isUsageAsked) => {
  faux.setResponses([fauxAssistantMessage("Sunny, 21 °C and no wind at all")]);
  const chunks = await streamedChunks({
    model: "anthropic/claude-test",
    messages: [user("weather?")],
    stream_options: { include_usage: isUsageAsked },
  });
  expect(textOf(chunks)).toBe("Sunny, 21 °C and no wind at all");
  expect(finishReasonsOf(chunks)).toEqual(["stop"]);
  const usageChunks = chunks.filter((chunk) => chunk.usage || chunk.choices.length === 0);
  expect(usageChunks).toEqual(isUsageAsked ? [chunks.at(-1)!] : []);
  if (!isUsageAsked) return;
  const { choices, usage } = usageChunks[0]!;
  expect(choices).toEqual([]);
  expect(usage!.prompt_tokens + usage!.completion_tokens).toBe(usage!.total_tokens);
});

test("images reach the provider, as an object or a bare data URL", async () => {
  let seen: TranscriptContext | undefined;
  faux.setResponses([
    (context) => {
      seen = context;
      return fauxAssistantMessage("two dots");
    },
  ]);
  const content: CompletionMessage["content"] = [
    { type: "text", text: "What is this?" },
    { type: "image_url", image_url: { url: "data:image/png;base64,cG5n" } },
    { type: "image_url", image_url: "data:image/gif;base64,Z2lm" },
  ];
  await complete({ model: "anthropic/claude-test", messages: [{ role: "user", content }] });
  expect(seen?.messages.find((message) => message.role === "user")?.content).toMatchObject([
    { type: "text" },
    { type: "image", data: "cG5n" },
    { type: "image", data: "Z2lm" },
  ]);
});

test("tool calls go out and their results come back in", async () => {
  const calls = [
    fauxToolCall("weather", { city: "Paris" }, { id: "call_paris" }),
    fauxToolCall("weather", { city: "Rome" }, { id: "call_rome" }),
  ];
  let seen: TranscriptContext | undefined;
  faux.setResponses([
    fauxAssistantMessage(calls, { stopReason: "toolUse" }),
    (context) => {
      seen = context;
      return fauxAssistantMessage("sunny in both");
    },
  ]);
  const request: CompletionRequest = {
    model: "anthropic/claude-test",
    messages: [user("weather?")],
    tools: [{ type: "function", function: { name: "weather", parameters: { type: "object" } } }],
  };
  const { message, finish_reason } = (await complete(request)).choices[0]!;
  expect(finish_reason).toBe("tool_calls");
  expect(message.tool_calls?.map(({ id, function: call }) => [id, call.name, JSON.parse(call.arguments)])).toEqual([
    ["call_paris", "weather", { city: "Paris" }],
    ["call_rome", "weather", { city: "Rome" }],
  ]);

  const results: CompletionMessage[] = [
    { role: "tool", tool_call_id: "call_paris", content: "sunny" },
    { role: "tool", tool_call_id: "call_rome", content: "sunny too" },
  ];
  await complete({ ...request, messages: [...request.messages, message, ...results] });
  expect(getCurrentTools(seen!.messages).map((tool) => tool.name)).toEqual(["weather"]);
  expect(seen!.messages.filter((entry) => entry.role === "toolResult")).toMatchObject([
    { toolCallId: "call_paris", content: [{ text: "sunny" }] },
    { toolCallId: "call_rome", content: [{ text: "sunny too" }] },
  ]);
});

test("signed thinking_blocks go out (stream and non-stream) and come back in", async () => {
  let seen: TranscriptContext | undefined;
  const levels: (ThinkingLevel | undefined)[] = [];
  const reasoned = (_context: TranscriptContext, options?: { reasoning?: ThinkingLevel }) => {
    levels.push(options?.reasoning);
    return fauxAssistantMessage([signedThinking, fauxText("answer")]);
  };
  faux.setResponses([
    reasoned,
    reasoned,
    (context) => {
      seen = context;
      return fauxAssistantMessage("second turn");
    },
  ]);
  const request: CompletionRequest = { model: "anthropic/claude-test", messages: [user("think")], reasoning_effort: "high" };
  const message = (await complete(request)).choices[0]!.message;
  expect(message.reasoning_content).toBe("let me think");
  expect(message.thinking_blocks).toEqual([{ type: "thinking", thinking: "let me think", signature: "sig-1" }]);

  const chunks = await streamedChunks(request);
  expect(levels).toEqual(["high", "high"]);
  expect(deltasOf(chunks).map((delta) => delta.reasoning_content ?? "").join("")).toBe("let me think");
  const blockChunks = chunks.filter((chunk) => chunk.choices[0]?.delta.thinking_blocks);
  expect(blockChunks).toHaveLength(1);
  expect(blockChunks[0]!.choices[0]!.delta).toEqual({
    thinking_blocks: [{ type: "thinking", thinking: "let me think", signature: "sig-1" }],
  });

  await complete({
    ...request,
    messages: [user("think"), { role: "assistant", content: "answer", thinking_blocks: message.thinking_blocks }, user("again")],
  });
  const assistant = seen?.messages.find((entry) => entry.role === "assistant") as AssistantMessage | undefined;
  expect(assistant?.content[0]).toMatchObject({ type: "thinking", thinking: "let me think", thinkingSignature: "sig-1" });
});

test("a completion's usage holds the cost Pi counted for the call", async () => {
  // The faux provider counts every call as free.
  const models = modelsOf(faux.provider);
  const completeForFree = models.completeSimple.bind(models);
  models.completeSimple = async (...call) => {
    const message = await completeForFree(...call);
    return { ...message, usage: { ...message.usage, cost: { ...message.usage.cost, total: 0.25 } } };
  };
  bridge = createPiBridge({ models: async () => models });
  faux.setResponses([fauxAssistantMessage("answer")]);

  const completion = await complete({ model: "anthropic/claude-test", messages: [user("hi")] });

  expect(completion.usage.cost_usd).toBe(0.25);
});

test("tool calls after text stream by index from 0, the first delta of each naming the call", async () => {
  const calls = [
    fauxToolCall("get_time", { timezone: "Asia/Tokyo" }, { id: "call_1" }),
    fauxToolCall("get_time", { timezone: "Europe/Rome, near the old town" }, { id: "call_2" }),
  ];
  faux.setResponses([fauxAssistantMessage([fauxText("checking"), ...calls], { stopReason: "toolUse" })]);
  const chunks = await streamedChunks({ model: "anthropic/claude-test", messages: [user("time?")] });
  const toolDeltas = deltasOf(chunks).flatMap((delta) => delta.tool_calls ?? []);
  expect(new Set(toolDeltas.map((delta) => delta.index))).toEqual(new Set([0, 1]));
  for (const [index, call] of calls.entries()) {
    const [first, ...rest] = toolDeltas.filter((delta) => delta.index === index);
    expect(first).toEqual({ index, id: call.id, type: "function", function: { name: "get_time", arguments: "" } });
    expect(JSON.parse(rest.map((delta) => delta.function!.arguments).join(""))).toEqual(call.arguments);
  }
  expect(finishReasonsOf(chunks)).toEqual(["tool_calls"]);
});

test.each([400, 429, 529].flatMap((status) => [[status, false] as const, [status, true] as const]))(
  "a refusal is a CompletionError with status %p and the provider's own text (stream %p)",
  async (status, stream) => {
    const refusal = `${status} {"type":"error","error":{"message":"refused"}}`;
    const refuse = () => {
      throw new Error(refusal);
    };
    faux.setResponses([refuse]);
    const request = { model: "anthropic/claude-test", messages: [user("hi")], stream };
    const error = await bridge.complete(request, new AbortController().signal).catch((thrown: unknown) => thrown);
    expect(error).toBeInstanceOf(CompletionError);
    expect(error).toMatchObject({ status, message: refusal });
  },
);

test("a stream that breaks ends with the failure as its last value", async () => {
  faux.setResponses([fauxAssistantMessage("Sunny, but", { stopReason: "error", errorMessage: "provider went away" })]);
  const values = await Array.fromAsync(await openStream({ model: "anthropic/claude-test", messages: [user("hi")] }));
  expect(textOf(values.filter(isChunk))).toBe("Sunny, but");
  expect(values.filter((value) => !isChunk(value))).toEqual([values.at(-1) as StreamFailure]);
  expect(values.at(-1)).toEqual({ error: { message: expect.stringContaining("provider went away"), type: expect.any(String) } });
});

describe("abort", () => {
  const request = { model: "anthropic/claude-test", messages: [user("hi")] };

  /** A bridge whose provider sends `text`, if any, and then nothing until its call is cancelled. */
  function hangingBridge(text?: string) {
    const called = Promise.withResolvers<void>();
    const cancelled = Promise.withResolvers<void>();
    // The faux provider cannot send text and then wait
    const streamSimple: Provider["streamSimple"] = (_model, _context, options) => {
      const stream = createAssistantMessageEventStream();
      if (text) {
        const partial = fauxAssistantMessage(text, { stopReason: "pending" });
        stream.push({ type: "start", partial });
        stream.push({ type: "text_start", contentIndex: 0, partial });
        stream.push({ type: "text_delta", contentIndex: 0, delta: text, partial });
      }
      options!.signal!.addEventListener("abort", () => {
        const error = fauxAssistantMessage(text ?? [], { stopReason: "aborted", errorMessage: "Request was aborted" });
        stream.push({ type: "error", reason: "aborted", error });
        cancelled.resolve();
      });
      called.resolve();
      return stream;
    };
    const models = modelsOf({ ...faux.provider, streamSimple });
    bridge = createPiBridge({ models: async () => models });
    return { called: called.promise, cancelled: cancelled.promise };
  }

  test("without a stream cancels the provider's call and rejects", async () => {
    const { called, cancelled } = hangingBridge();
    const abort = new AbortController();
    const completion = bridge.complete(request, abort.signal);
    await called;
    abort.abort();
    await expect(completion).rejects.toThrow();
    await cancelled;
  });

  test("before any output of a stream cancels the provider's call", async () => {
    const { called, cancelled } = hangingBridge();
    const abort = new AbortController();
    // Whether the stream is open before the provider says anything is not fixed
    const drained = openStream(request, abort.signal).then(Array.fromAsync, () => undefined);
    await called;
    abort.abort();
    await drained;
    await cancelled;
  });

  test("during a stream cancels the provider's call", async () => {
    const { cancelled } = hangingBridge("Sunny");
    const abort = new AbortController();
    let text = "";
    for await (const value of await openStream(request, abort.signal)) {
      if (isChunk(value)) text += textOf([value]);
      if (text === "Sunny") abort.abort();
    }
    expect(text).toBe("Sunny");
    await cancelled;
  });
});

test.each([
  ['400 {"type":"error"}', 400],
  ["404 status code (no body)", 404],
  ['429: {"message":"slow down","type":"rate"}', 429],
  ['Mistral API error (404): {"message":"no such model"}', 404],
  ["Azure OpenAI API error (400): bad request", 400],
  ["my-provider.v2 API error (429): slow down", 429],
  ["Connection error.: connect ECONNREFUSED 127.0.0.1:443", 502],
  ["200 tokens were expected", 502],
  ["4000: too many tokens", 502],
  ["The limit is 429 requests", 502],
  ["Invalid response: Mistral API error (404): no such model", 502],
  ["Stream ended early (429): retry", 502],
  ['{"error":{"code":400,"message":"bad request","status":"INVALID_ARGUMENT"}}', 400],
  ['{"error":{"code":404,"message":"no such model","status":"NOT_FOUND"}}', 404],
  ['{"error":{"code":429,"message":"quota","status":"RESOURCE_EXHAUSTED"}}', 429],
  ['{"error":{"message":"no code"}}', 502],
  ['{"error":{"code":"429"}}', 502],
  ['{"error":{"code":200}}', 502],
  ["null", 502],
])("the refusal %p has status %p", async (refusal, status) => {
  const refuse = () => {
    throw new Error(refusal);
  };
  faux.setResponses([refuse]);
  const request = { model: "anthropic/claude-test", messages: [user("hi")] };
  await expect(bridge.complete(request, new AbortController().signal)).rejects.toMatchObject({ status, message: refusal });
});

describe("the provider filter", () => {
  test("models lists the served providers with their thinking ladder, no Codex", async () => {
    const byId = Object.fromEntries((await bridge.models()).map((model) => [model.id, model]));
    expect(Object.keys(byId).sort()).toEqual(["anthropic/claude-test", "anthropic/plain"]);
    expect(byId["anthropic/claude-test"]!.thinking_levels).toContain("high");
    expect(byId["anthropic/plain"]!.thinking_levels).toEqual([]);
    expect(byId["anthropic/plain"]).toMatchObject({ object: "model", owned_by: "anthropic", reasoning: false });
  });

  test.each([
    ["anthropic/claude-test", true],
    ["claude-test", true],
    ["anthropic/nope", false],
    ["openai-codex/gpt-test", false],
    ["gpt-test", false],
    ["", false],
  ])("serves(%p) is %p", async (id, isServed) => {
    expect(await bridge.serves(id)).toBe(isServed);
  });

  test("without an Anthropic login its models are served but not listed", async () => {
    const loggedOut = { ...faux.provider, auth: { apiKey: { name: "Faux", resolve: async () => undefined } } };
    const loggedOutBridge = createPiBridge({ models: async () => modelsOf(loggedOut) });
    expect(await loggedOutBridge.models()).toEqual([]);
    expect(await loggedOutBridge.serves("anthropic/claude-test")).toBe(true);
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
