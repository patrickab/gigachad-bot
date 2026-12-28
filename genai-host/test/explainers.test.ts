// Waking the factory's explainers: the command it runs, and that a failure is only logged.
import { expect, spyOn, test } from "bun:test";
import { wakeExplainer } from "../src/explainers.ts";
import { fakeFactoryCommand, missingFactoryCommand } from "./support/fixtures.ts";

test("wakeExplainer passes the directory to explainers.wake", async () => {
  const calledArguments = fakeFactoryCommand({ result: { explainers: [] } });

  await wakeExplainer("/some/repository");

  const [action, params, mode] = await calledArguments();
  expect([action, JSON.parse(params!), mode]).toEqual(["explainers.wake", { repo: "/some/repository" }, "--call"]);
});

test.each([
  ["a refusal", () => void fakeFactoryCommand({ error: { code: "refused", message: "not here" } })],
  ["a factory that cannot be started", missingFactoryCommand],
])("wakeExplainer only logs %s", async (_case, breakFactory) => {
  breakFactory();
  const warn = spyOn(console, "warn").mockImplementation(() => {});

  try {
    await expect(wakeExplainer("/some/repository")).resolves.toBeUndefined();
    expect(warn).toHaveBeenCalledTimes(1);
  } finally {
    warn.mockRestore();
  }
});
