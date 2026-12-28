// What only the Pi adapter does, over pi-ai's faux provider: signed thinking, tool call deltas, a refusal's text and
// status, the provider filter, the Vibe quota payload.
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
import type { Completion, CompletionBridge, CompletionChunk, CompletionRequest, StreamFailure } from "../../src/index";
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

async function streamedChunks(request: CompletionRequest): Promise<CompletionChunk[]> {
  const result = await bridge.complete({ ...request, stream: true }, new AbortController().signal);
  if (result.type !== "stream") throw new Error(`expected a stream, got a ${result.type}`);
  const isChunk = (value: CompletionChunk | StreamFailure): value is CompletionChunk => !("error" in value);
  const values = await Array.fromAsync(result.chunks);
  expect(values.every(isChunk)).toBe(true);
  return values.filter(isChunk);
}

const user = (content: string) => ({ role: "user" as const, content });
const signedThinking = { type: "thinking" as const, thinking: "let me think", thinkingSignature: "sig-1" };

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
  const request: CompletionRequest = { model: "anthropic/claude-test", messages: [user("think")], reasoning_effort: "high" };
  const message = (await complete(request)).choices[0]!.message;
  expect(message.reasoning_content).toBe("let me think");
  expect(message.thinking_blocks).toEqual([{ type: "thinking", thinking: "let me think", signature: "sig-1" }]);

  const chunks = await streamedChunks(request);
  const blockChunks = chunks.filter((chunk) => chunk.choices[0]?.delta.thinking_blocks);
  expect(blockChunks).toHaveLength(1);
  expect(blockChunks[0]!.choices[0]!.delta).toEqual({
    reasoning_content: "",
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

test("a tool call after text streams at tool index 0, its first delta naming the call", async () => {
  const toolCall = fauxToolCall("get_time", { timezone: "Asia/Tokyo" }, { id: "call_1" });
  faux.setResponses([fauxAssistantMessage([fauxText("checking"), toolCall], { stopReason: "toolUse" })]);
  const chunks = await streamedChunks({ model: "anthropic/claude-test", messages: [user("time in Tokyo?")] });
  const toolDeltas = chunks.flatMap((chunk) => chunk.choices[0]?.delta.tool_calls ?? []);
  expect(toolDeltas[0]).toEqual({ index: 0, id: "call_1", type: "function", function: { name: "get_time", arguments: "" } });
  expect(new Set(toolDeltas.map((delta) => delta.index))).toEqual(new Set([0]));
});

test.each([false, true])("a refusal carries the provider's own text (stream %p)", async (stream) => {
  const refusal = '400 {"type":"error","error":{"type":"invalid_request_error","message":"bad"}}';
  const refuse = () => {
    throw new Error(refusal);
  };
  faux.setResponses([refuse]);
  const request = { model: "anthropic/claude-test", messages: [user("hi")], stream };
  await expect(bridge.complete(request, new AbortController().signal)).rejects.toMatchObject({ status: 400, message: refusal });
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
