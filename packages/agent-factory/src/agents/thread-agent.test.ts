// What `thread-agent.ts` makes of a factory role's thread definition and of its launch's model.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, Engine, Harness, ThinkingLevel } from "harness-bridge";
import { AGENTS_SLICE } from "../base/control-group.ts";
import { AGENT_ROLES } from "./agent-roles.ts";
import { threadAgent, threadModel } from "./thread-agent.ts";

const EMPTY_DEFINITION: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const MODEL = "fake/m";

describe("threadAgent", () => {
  test.each(["coder", "scout"] as const)("a %s's thread runs in the factory's agents slice", async (role) => {
    const adapt = await threadAgent(role, "prompt");

    expect(adapt(EMPTY_DEFINITION).extras).toMatchObject({ slice: AGENTS_SLICE });
  });

  test.each(AGENT_ROLES)("a %s's thread withholds secrets from its shell", async (role) => {
    const adapt = await threadAgent(role, "prompt");

    expect(adapt(EMPTY_DEFINITION).extras).toMatchObject({ withholdsSecrets: true });
  });
});

/** An engine whose one harness offers `MODEL` with `thinkingLevels`. */
function engineOffering(thinkingLevels: ThinkingLevel[]): Pick<Engine, "harnesses"> {
  const model = { id: MODEL, label: MODEL, contextWindow: null, thinkingLevels };
  return { harnesses: async () => [{ id: "pi-bare", models: [model] } as unknown as Harness] };
}

describe("threadModel", () => {
  test.each<[string, ThinkingLevel[], ThinkingLevel | undefined]>([
    ["the chosen level where the model offers it", ["low", "medium", "high"], "medium"],
    ["else the next higher one", ["low", "high", "max"], "high"],
    ["else the next lower one", ["off", "low"], "low"],
    ["the next higher one before a nearer lower one", ["low", "max"], "max"],
    ["the nearest of several lower ones", ["off", "minimal", "low"], "low"],
    ["off where nothing else is offered", ["off"], "off"],
    ["none for a model without levels", [], undefined],
  ])("a thread starts with %s", async (_case, offered, started) => {
    const model = await threadModel(engineOffering(offered), { tier: "small", model: MODEL, thinking: "medium" });

    expect(model.thinking).toBe(started);
  });

  test("a model the engine does not offer keeps the chosen level", async () => {
    const model = await threadModel(engineOffering([]), { tier: "small", model: "fake/unknown", thinking: "medium" });

    expect(model.thinking).toBe("medium");
  });
});
