// The t3 adapter's reading and writing of a model's reasoning level, whatever option id the agent gives it (pure, no server).
import { expect, test } from "bun:test";

import { thinkingLevelOf, toModel } from "../../src/t3/mapping";
import { thinkingOptionsFor } from "../../src/t3/modelSelection";
import type { T3ModelOptionDescriptor, T3ProviderModel } from "../../src/t3/wireTypes";

function model(...optionDescriptors: T3ModelOptionDescriptor[]): T3ProviderModel {
  return { slug: "m", name: "M", capabilities: { optionDescriptors } };
}

function select(id: string, levels: string[], role?: string): T3ModelOptionDescriptor {
  return { id, type: "select", ...(role ? { role } : {}), options: levels.map((level) => ({ id: level })) };
}

test.each([
  ["Pi", select("thinking", ["off", "minimal", "low", "medium", "high"])],
  ["Claude", select("effort", ["default", "low", "medium", "high", "xhigh", "max"])],
  ["Codex", select("reasoningEffort", ["low", "medium", "high"])],
  ["an agent's own id marked reasoning", select("thought_depth", ["low", "high"], "reasoning")],
])("%s: levels come from the reasoning select, choices outside the contract dropped", (_, descriptor) => {
  const offered = (descriptor.options ?? []).map((option) => option.id).filter((id) => id !== "default");
  expect(toModel(model(descriptor)).thinkingLevels).toEqual(offered as never);
});

test("a model without a reasoning select has no levels; a boolean or unrelated select is not one", () => {
  const unrelated = select("serviceTier", ["fast", "default"]);
  const toggle: T3ModelOptionDescriptor = { id: "thinking", type: "boolean" };
  expect(toModel(model(unrelated, toggle)).thinkingLevels).toEqual([]);
});

test("the level is written under the model's own option id and read back from it", () => {
  const options = thinkingOptionsFor(model(select("effort", ["low", "max"])), "max");
  expect(options).toEqual([{ id: "effort", value: "max" }]);
  expect(thinkingLevelOf({ instanceId: "claudeAgent", model: "m", options })).toBe("max");
});

test("a level for a model without a reasoning select is rejected; none writes nothing", () => {
  expect(() => thinkingOptionsFor(model(), "high")).toThrow(/lists no thinking level/);
  expect(thinkingOptionsFor(model(), null)).toEqual([]);
});
