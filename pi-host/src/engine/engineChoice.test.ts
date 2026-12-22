/** The engine choice of `GIGACHAD_ENGINE` (contract engine-choice, "The setting") with fake connections. */
import { expect, test } from "bun:test";
import type { Engine } from "harness-bridge";
import { chooseEngine, type EngineConnectors } from "./engineChoice.ts";
import { PiThreadsEngine } from "./piThreads.ts";

const STATE_DIRECTORY = "/state";

function fakeConnectors(): EngineConnectors & { t3: Engine; pi: Engine } {
  const t3 = { name: "t3" } as unknown as Engine;
  const pi = { name: "pi", capabilities: new Set() } as unknown as Engine;
  return { t3, pi, connectT3: async () => t3, connectPi: async () => pi };
}

test("unset, empty and t3 choose the t3 connection with its config versions file", async () => {
  for (const setting of [undefined, "", "t3"]) {
    const connectors = fakeConnectors();
    const choice = chooseEngine(setting, STATE_DIRECTORY, connectors);

    expect({ setting, kind: choice.kind, path: choice.configVersionsPath, isT3: (await choice.connect()) === connectors.t3 }).toEqual({
      setting,
      kind: "t3",
      path: "/state/thread-config-versions.json",
      isT3: true,
    });
  }
});

test("pi chooses the Pi engine composed with t3, with a config versions file of its own", async () => {
  const connectors = fakeConnectors();
  const choice = chooseEngine("pi", STATE_DIRECTORY, connectors);

  const engine = await choice.connect();

  expect(choice.kind).toBe("pi");
  expect(choice.configVersionsPath).toBe("/state/thread-config-versions.pi.json");
  expect(engine).toBeInstanceOf(PiThreadsEngine);
  expect(engine.capabilities).toBe(connectors.pi.capabilities);
});

test("any other value fails naming both values", () => {
  expect(() => chooseEngine("pi-engine", STATE_DIRECTORY, fakeConnectors())).toThrow(/"t3" or "pi".*"pi-engine"/);
});
