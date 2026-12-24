/**
 * Contract preview-model-pin: with a pinned model every gateway completion and every thread start or model change the
 * engine bridge forwards runs on it; unpinned they pass unchanged; an unknown value fails at start. Over pi-ai's faux
 * provider and a fake `Engine`: no Pi runtime, no Pi engine, no network.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createModels, fauxAssistantMessage, fauxProvider, type FauxProviderHandle } from "@earendil-works/pi-ai";
import type { CompletionBridge } from "completion-bridge";
import { createPiBridge } from "completion-bridge/pi";
import type { Engine } from "harness-bridge";
import { createEngineBridge } from "../src/engine/index.ts";
import { createGateway } from "../src/gateway/index.ts";
import { readPreviewModel } from "../src/gateway/previewModel.ts";

const PINNED = "anthropic/cheap";
const REQUESTED = "anthropic/expensive";

let faux: FauxProviderHandle;
let completions: CompletionBridge;
let modelsCalled: string[];
const temporaryFolders: string[] = [];

afterEach(() => {
  for (const folder of temporaryFolders.splice(0)) rmSync(folder, { recursive: true, force: true });
});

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
  const gateway = createGateway(completions, pinnedModel);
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

/** A bridge over an engine recording `createSession` and `setModel`; role `worker` defaults to `REQUESTED`. */
function bridgeRecording(calls: Call[], pinnedModel: string | undefined) {
  const record = (method: string) => async (...args: unknown[]) => {
    calls.push({ method, args });
    return { id: "session-1", model: "whatever" };
  };
  const harnesses = async () => [{ id: "pi-bare", models: [{ id: PINNED, thinkingLevels: ["low", "high"] }] }];
  const engine = { harnesses, createSession: record("createSession"), setModel: record("setModel"), close: async () => undefined };
  const rolesDirectory = mkdtempSync(join(tmpdir(), "preview-pin-roles-"));
  temporaryFolders.push(rolesDirectory);
  writeFileSync(join(rolesDirectory, "worker.role.md"), `---\nname: worker\ndefaults:\n  harness: pi-bare\n  model: ${REQUESTED}\n---\n`);
  return createEngineBridge({ connect: async () => engine as unknown as Engine, pinnedModel, rolesDirectory, globalPlaceFile: null });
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
    const bridge = bridgeRecording(calls, pinnedModel);
    const start = { role: null, harness: "pi-bare", model: REQUESTED, thinking: "high", workspace: "/workspace" };
    await engineCall(bridge, "createSession", [start]);
    await engineCall(bridge, "setModel", ["session-1", { model: REQUESTED, thinking: "low" }]);

    expect(calls).toEqual([
      { method: "createSession", args: [{ harness: "pi-bare", model: expected, thinking: "high", workspace: "/workspace", agent: expect.anything() }] },
      { method: "setModel", args: ["session-1", { model: expected, thinking: "low" }] },
    ]);
  });

  test.each([
    { label: "pinned", pinnedModel: PINNED, expected: PINNED },
    { label: "unpinned", pinnedModel: undefined, expected: REQUESTED },
  ])("$label: a role thread starts on $expected", async ({ pinnedModel, expected }) => {
    const calls: Call[] = [];
    await engineCall(bridgeRecording(calls, pinnedModel), "createSession", [{ role: "worker", workspace: temporaryFolders[0] }]);
    expect(calls.map(({ args }) => (args[0] as { model: string }).model)).toEqual([expected]);
  });

  test("a thinking-only change goes out with the pinned model", async () => {
    const calls: Call[] = [];
    await engineCall(bridgeRecording(calls, PINNED), "setModel", ["session-1", { thinking: "low" }]);
    expect(calls).toEqual([{ method: "setModel", args: ["session-1", { model: PINNED, thinking: "low" }] }]);
  });
});

describe("reading the pin at start", () => {
  test.each([{ label: "unset", value: undefined }, { label: "empty", value: "" }])("$label is no pin", async ({ value }) => {
    expect(await readPreviewModel({ GIGACHAD_PREVIEW_MODEL: value }, completions)).toBeUndefined();
  });

  test.each([undefined, ""])("without a pin (%p) the bridge is asked nothing", async (value) => {
    const asked: string[] = [];
    const serves = async (model: string) => asked.push(model) > 0;
    await readPreviewModel({ GIGACHAD_PREVIEW_MODEL: value }, { serves });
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
