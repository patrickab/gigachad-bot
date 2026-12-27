/**
 * Contract preview-model-pin: with a pinned model every gateway completion and every thread start or model change the
 * engine bridge forwards runs on it, apart from models picked in the preview; unpinned they pass unchanged; an unknown value fails at start. Over pi-ai's faux
 * provider and a fake `Engine`: no Pi runtime, no Pi engine, no network.
 */
import { beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createModels, fauxAssistantMessage, fauxProvider, type FauxProviderHandle } from "@earendil-works/pi-ai";
import type { CompletionBridge } from "completion-bridge";
import { createPiBridge } from "completion-bridge/pi";
import { EngineError, type Engine } from "harness-bridge";
import { createEngineBridge } from "../src/engine/index.ts";
import { createGateway } from "../src/gateway/index.ts";
import { createPreviewPin, readPreviewModel, type PreviewPin } from "../src/gateway/previewModel.ts";

const PINNED = "anthropic/cheap";
const REQUESTED = "anthropic/expensive";

let faux: FauxProviderHandle;
let completions: CompletionBridge;
let modelsCalled: string[];

beforeEach(() => {
  faux = fauxProvider({ provider: "anthropic", models: [{ id: "cheap" }, { id: "expensive" }] });
  const models = createModels();
  models.setProvider(faux.provider);
  completions = createPiBridge({ models: async () => models });
  modelsCalled = [];
  const answer = (_context: unknown, _options: unknown, _state: unknown, model: { provider: string; id: string }) => {
    modelsCalled.push(`${model.provider}/${model.id}`);
    return fauxAssistantMessage("hi");
  };
  faux.setResponses([answer, answer]);
});

async function complete(pinnedModel: string | undefined, isStream: boolean): Promise<Response> {
  const gateway = createGateway(completions, pinnedModel === undefined ? undefined : createPreviewPin(pinnedModel));
  const url = new URL("http://genai-host/v1/chat/completions");
  const body = JSON.stringify({ model: REQUESTED, stream: isStream, messages: [{ role: "user", content: "hi" }] });
  const response = await gateway(new Request(url, { method: "POST", body }), url);
  if (!response) throw new Error("no route for POST /v1/chat/completions");
  await response.text();
  return response;
}

describe("gateway completions", () => {
  test.each([
    { label: "pinned", pinnedModel: PINNED, isStream: false, expected: PINNED },
    { label: "pinned", pinnedModel: PINNED, isStream: true, expected: PINNED },
    { label: "unpinned", pinnedModel: undefined, isStream: false, expected: REQUESTED },
    { label: "unpinned", pinnedModel: undefined, isStream: true, expected: REQUESTED },
  ])("$label, stream $isStream, runs on $expected", async ({ pinnedModel, isStream, expected }) => {
    const response = await complete(pinnedModel, isStream);
    expect(response.status).toBe(200);
    expect(modelsCalled).toEqual([expected]);
  });
});

type Call = { method: string; args: unknown[] };

/** A bridge over an engine recording `createSession` and `setModel`. */
function bridgeRecording(calls: Call[], previewPin: PreviewPin | null) {
  const record = (method: string) => async (...args: unknown[]) => {
    calls.push({ method, args });
    return { id: "session-1", model: "whatever" };
  };
  const harnesses = async () => [{ id: "pi-bare", models: [{ id: PINNED, thinkingLevels: ["low", "high"] }] }];
  const getSession = async () => ({ id: "session-1", model: REQUESTED, status: "idle", thinking: "high" });
  const engine = { harnesses, getSession, createSession: record("createSession"), setModel: record("setModel"), close: async () => undefined };
  return createEngineBridge({ connect: async () => engine as unknown as Engine, previewPin, globalPlaceFile: null });
}

async function engineCall(bridge: ReturnType<typeof createEngineBridge>, method: string, args: unknown[]): Promise<void> {
  const url = new URL("http://genai-host/engine/call");
  const response = await bridge.handle(new Request(url, { method: "POST", body: JSON.stringify({ method, args }) }), url);
  expect(response?.status).toBe(200);
}

describe("engine bridge", () => {
  test.each([
    { label: "pinned", pinnedModel: PINNED, expected: PINNED },
    { label: "unpinned", pinnedModel: undefined, expected: REQUESTED },
  ])("$label: thread start and model change reach the engine on $expected", async ({ pinnedModel, expected }) => {
    const calls: Call[] = [];
    const bridge = bridgeRecording(calls, pinnedModel ? createPreviewPin(pinnedModel) : null);
    const start = { role: null, harness: "pi-bare", model: REQUESTED, thinking: "high", workspace: "/workspace" };
    await engineCall(bridge, "createSession", [start]);
    await engineCall(bridge, "setModel", ["session-1", { model: REQUESTED, thinking: "low" }]);

    expect(calls).toEqual([
      { method: "createSession", args: [{ harness: "pi-bare", model: expected, thinking: "high", workspace: "/workspace", agent: expect.anything() }] },
      { method: "setModel", args: ["session-1", { model: expected, thinking: "low" }] },
    ]);
  });
});

describe("a thread made before the pin", () => {
  /** The methods that reached the engine for `method` on an idle or running thread on `model`, and the model change among them. */
  async function reached(method: string, { model = REQUESTED, status = "idle", isPinned = true, isPicked = false, setModel = async () => {} } = {}) {
    const calls: Call[] = [];
    const pin = createPreviewPin(PINNED);
    if (isPicked) await pin.pick(REQUESTED);
    const record = (name: string) => async (...args: unknown[]) => void calls.push({ method: name, args });
    const engine = {
      harnesses: async () => [{ id: "pi-bare", models: [{ id: PINNED, thinkingLevels: ["low", "high"] }] }],
      getSession: async () => ({ id: "session-1", model, status, thinking: "max" }),
      setModel: async (...args: unknown[]) => { await setModel(); calls.push({ method: "setModel", args }); },
      send: record("send"),
      commands: async () => { calls.push({ method: "commands", args: [] }); return []; },
      close: async () => undefined,
    };
    const bridge = createEngineBridge({ connect: async () => engine as unknown as Engine, previewPin: isPinned ? pin : null, globalPlaceFile: null, ownThreadsFile: "" });
    const url = new URL("http://genai-host/engine/call");
    const response = await bridge.handle(new Request(url, { method: "POST", body: JSON.stringify({ method, args: ["session-1", { text: "hi" }] }) }), url);
    return { calls, isRefused: response?.status !== 200 };
  }

  test("moves to the pinned model, with a level it has, before its next message", async () => {
    const { calls } = await reached("send");
    expect(calls.map(({ method }) => method)).toEqual(["setModel", "send"]);
    expect(calls[0].args).toEqual(["session-1", { model: PINNED, thinking: "high" }]);
  });

  test("gets no message when it cannot be moved", async () => {
    const { calls, isRefused } = await reached("send", { setModel: () => Promise.reject(new EngineError("invalid_input", "no such model")) });
    expect({ calls, isRefused }).toEqual({ calls: [], isRefused: true });
  });

  test.each([
    { label: "already on the pinned model", method: "send", options: { model: PINNED } },
    { label: "on a picked model", method: "send", options: { isPicked: true } },
    { label: "whose turn runs", method: "send", options: { status: "running" } },
    { label: "asked for its commands only", method: "commands", options: {} },
    { label: "without a pin", method: "send", options: { isPinned: false } },
  ])("$label is left as it is", async ({ method, options }) => {
    const { calls } = await reached(method, options);
    expect(calls.map((call) => call.method)).toEqual([method]);
  });
});

describe("a model picked in the preview", () => {
  /** What `gateway` answers for `method` on `/preview/models`. */
  async function previewModels(gateway: ReturnType<typeof createGateway>, method = "GET", body?: unknown) {
    const url = new URL("http://genai-host/preview/models");
    return gateway(new Request(url, { method, body: body === undefined ? undefined : JSON.stringify(body) }), url);
  }

  test("runs from then on, every other model stays on the pinned one", async () => {
    const gateway = createGateway(completions, createPreviewPin(PINNED));
    const url = new URL("http://genai-host/v1/chat/completions");
    const ask = async (model: string) => {
      const body = JSON.stringify({ model, messages: [{ role: "user", content: "hi" }] });
      await (await gateway(new Request(url, { method: "POST", body }), url))?.text();
    };
    await ask(REQUESTED);
    expect(await (await previewModels(gateway))?.json()).toEqual({ model: PINNED, picked: [] });
    expect(await (await previewModels(gateway, "POST", { model: REQUESTED }))?.json()).toEqual({ model: PINNED, picked: [REQUESTED] });
    await ask(REQUESTED);
    faux.appendResponses([() => fauxAssistantMessage("hi")]);
    await ask("anthropic/unpicked");
    expect(modelsCalled).toEqual([PINNED, REQUESTED]);
  });

  test("may be one only the engine runs, and exists in a preview only", async () => {
    const pin = createPreviewPin(PINNED);
    expect((await previewModels(createGateway(completions, pin), "POST", { model: "engine/only" }))?.status).toBe(200);
    expect(await pin.runs("engine/only")).toBe("engine/only");
    expect((await previewModels(createGateway(completions, pin), "POST", null))?.status).toBe(400);
    expect((await pin.models()).picked).toEqual(["engine/only"]);
    expect(await previewModels(createGateway(completions), "POST", { model: REQUESTED })).toBeUndefined();
  });

  test("survives a restart of genai-host", async () => {
    const path = join(mkdtempSync(join(tmpdir(), "preview-pin-")), "picked-models.json");
    await createPreviewPin(PINNED, path).pick(REQUESTED);
    expect(await createPreviewPin(PINNED, path).runs(REQUESTED)).toBe(REQUESTED);
  });

  test("reaches a thread's start and model change, also when only its thinking level changes", async () => {
    const calls: Call[] = [];
    const pin = createPreviewPin(PINNED);
    await pin.pick(REQUESTED);
    const bridge = bridgeRecording(calls, pin);
    await engineCall(bridge, "createSession", [{ role: null, harness: "pi-bare", model: REQUESTED, thinking: "high", workspace: "/workspace" }]);
    await engineCall(bridge, "setModel", ["session-1", { model: REQUESTED }]);
    await engineCall(bridge, "setModel", ["session-1", { thinking: "low" }]);
    expect(calls.map(({ method, args }) => (args[method === "setModel" ? 1 : 0] as { model: string }).model)).toEqual([REQUESTED, REQUESTED, REQUESTED]);
  });
});

describe("reading the pin at start", () => {
  test.each([{ label: "unset", value: undefined }, { label: "empty", value: "" }])("$label is no pin and asks the bridge nothing", async ({ value }) => {
    const asked: string[] = [];
    const serves = async (model: string) => asked.push(model) > 0;
    expect(await readPreviewModel({ GIGACHAD_PREVIEW_MODEL: value }, { serves })).toBeUndefined();
    expect(asked).toEqual([]);
  });

  test("a catalogue that cannot be read fails with its own error", async () => {
    const serves = () => Promise.reject(new Error("models.json is broken"));
    await expect(readPreviewModel({ GIGACHAD_PREVIEW_MODEL: PINNED }, { serves })).rejects.toThrow("models.json is broken");
  });

  test("a known model is the pin", async () => {
    expect(await readPreviewModel({ GIGACHAD_PREVIEW_MODEL: PINNED }, completions)).toBe(PINNED);
  });

  test.each(["anthropic/unknown", "cheap", "nope/cheap"])("%s fails naming the value", async (value) => {
    await expect(readPreviewModel({ GIGACHAD_PREVIEW_MODEL: value }, completions)).rejects.toThrow(value);
  });
});
