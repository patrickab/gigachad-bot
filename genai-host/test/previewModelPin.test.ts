// The model pin of a preview: which model completions and threads run on, and how a picked model lifts it.
import { beforeEach, describe, expect, test } from "bun:test";
import { join } from "node:path";
import { createModels, fauxAssistantMessage, fauxProvider, type FauxProviderHandle } from "@earendil-works/pi-ai";
import type { CompletionBridge } from "completion-bridge";
import { createPiBridge } from "completion-bridge/pi";
import { EngineError, type Engine } from "harness-bridge";
import { createEngineBridge } from "../src/engine/index.ts";
import { createGateway } from "../src/gateway/index.ts";
import { createPreviewPin, readPreviewModel } from "../src/gateway/previewModel.ts";
import { callBridge, requestRoute, temporaryFolder } from "./support/fixtures.ts";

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
  const body = { model: REQUESTED, stream: isStream, messages: [{ role: "user", content: "hi" }] };
  const response = await requestRoute(gateway, "/v1/chat/completions", body);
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

describe("a thread made before the pin", () => {
  async function callThread(method: string, { model = REQUESTED, status = "idle", isPinned = true, isPicked = false, setModel = async () => {} } = {}) {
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
    const response = await callBridge(bridge, method, ["session-1", { text: "hi" }]);
    return { calls, isRefused: response.status !== 200 };
  }

  test("moves to the pinned model, with a level it has, before its next message", async () => {
    const { calls } = await callThread("send");
    expect(calls.map(({ method }) => method)).toEqual(["setModel", "send"]);
    expect(calls[0].args).toEqual(["session-1", { model: PINNED, thinking: "high" }]);
  });

  test("gets no message when it cannot be moved", async () => {
    const { calls, isRefused } = await callThread("send", { setModel: () => Promise.reject(new EngineError("invalid_input", "no such model")) });
    expect({ calls, isRefused }).toEqual({ calls: [], isRefused: true });
  });

  test.each([
    { label: "already on the pinned model", method: "send", options: { model: PINNED } },
    { label: "on a picked model", method: "send", options: { isPicked: true } },
    { label: "whose turn runs", method: "send", options: { status: "running" } },
    { label: "asked for its commands only", method: "commands", options: {} },
    { label: "without a pin", method: "send", options: { isPinned: false } },
  ])("$label is left as it is", async ({ method, options }) => {
    const { calls } = await callThread(method, options);
    expect(calls.map((call) => call.method)).toEqual([method]);
  });
});

describe("a model picked in the preview", () => {
  async function previewModels(gateway: ReturnType<typeof createGateway>, method = "GET", body?: unknown) {
    const url = new URL("http://genai-host/preview/models");
    return gateway(new Request(url, { method, body: body === undefined ? undefined : JSON.stringify(body) }), url);
  }

  test("runs from then on, every other model stays on the pinned one", async () => {
    const gateway = createGateway(completions, createPreviewPin(PINNED));
    const ask = async (model: string) => {
      const body = { model, messages: [{ role: "user", content: "hi" }] };
      await (await requestRoute(gateway, "/v1/chat/completions", body)).text();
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
    const path = join(temporaryFolder(), "picked-models.json");
    await createPreviewPin(PINNED, path).pick(REQUESTED);
    expect(await createPreviewPin(PINNED, path).runs(REQUESTED)).toBe(REQUESTED);
  });

  test("reaches a thread's start and model change, also when only its thinking level changes", async () => {
    const calls: Call[] = [];
    const pin = createPreviewPin(PINNED);
    await pin.pick(REQUESTED);
    const record = (method: string) => async (...args: unknown[]) => {
      calls.push({ method, args });
      return { id: "session-1" };
    };
    const engine = {
      harnesses: async () => [{ id: "pi-bare", models: [] }],
      getSession: async () => ({ id: "session-1", model: REQUESTED, status: "idle", thinking: "high" }),
      createSession: record("createSession"),
      setModel: record("setModel"),
    };
    const bridge = createEngineBridge({ connect: async () => engine as unknown as Engine, previewPin: pin, globalPlaceFile: null });
    const engineCall = async (method: string, args: unknown[]) => expect((await callBridge(bridge, method, args)).status).toBe(200);

    await engineCall("createSession", [{ role: null, harness: "pi-bare", model: REQUESTED, thinking: "high", workspace: "/workspace" }]);
    await engineCall("setModel", ["session-1", { model: REQUESTED }]);
    await engineCall("setModel", ["session-1", { thinking: "low" }]);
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
