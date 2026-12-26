import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import { chmod, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startCleanUp, wakeExplainer } from "../src/explainers.ts";

let directory: string;
let configuredCli: string | undefined;

beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "explainers-"));
  configuredCli = process.env.AGENT_FACTORY_CLI;
});

afterEach(async () => {
  if (configuredCli === undefined) delete process.env.AGENT_FACTORY_CLI;
  else process.env.AGENT_FACTORY_CLI = configuredCli;
  await rm(directory, { recursive: true, force: true });
});

/**
 * A fake of contract finding-explainer's actions on the factory's command line: it records its arguments and answers
 * `answer`.
 */
async function useFakeFactory(answer: object): Promise<() => Promise<string[]>> {
  const command = join(directory, "factory");
  const argumentsFile = join(directory, "arguments");
  await Bun.write(command, `#!/bin/sh\nprintf '%s\\n' "$@" > '${argumentsFile}'\necho '${JSON.stringify(answer)}'\n`);
  await chmod(command, 0o755);
  process.env.AGENT_FACTORY_CLI = command;
  return async () => (await Bun.file(argumentsFile).text()).trimEnd().split("\n");
}

test("startCleanUp passes the directory to explainers.cleanUp", async () => {
  const calledArguments = await useFakeFactory({ result: { repo: "/some/repository" } });

  await startCleanUp("/some/repository");

  const [action, params, mode] = await calledArguments();
  expect([action, JSON.parse(params!), mode]).toEqual(["explainers.cleanUp", { repo: "/some/repository" }, "--call"]);
});

test("startCleanUp throws the factory's refusal", async () => {
  await useFakeFactory({ error: { code: "refused", message: "A clean-up is not finished" } });

  await expect(startCleanUp("/some/repository")).rejects.toMatchObject({
    code: "refused",
    message: "A clean-up is not finished",
  });
});

test("startCleanUp throws unavailable when the factory cannot be started", async () => {
  process.env.AGENT_FACTORY_CLI = join(directory, "missing");

  await expect(startCleanUp("/some/repository")).rejects.toMatchObject({ code: "unavailable" });
});

test("wakeExplainer passes the directory to explainers.wake", async () => {
  const calledArguments = await useFakeFactory({ result: { explainers: [] } });

  await wakeExplainer("/some/repository");

  const [action, params, mode] = await calledArguments();
  expect([action, JSON.parse(params!), mode]).toEqual(["explainers.wake", { repo: "/some/repository" }, "--call"]);
});

test.each([
  ["a refusal", () => useFakeFactory({ error: { code: "refused", message: "not here" } })],
  ["a factory that cannot be started", async () => void (process.env.AGENT_FACTORY_CLI = join(directory, "missing"))],
])("wakeExplainer only logs %s", async (_case, breakFactory) => {
  await breakFactory();
  const warn = spyOn(console, "warn").mockImplementation(() => {});

  try {
    await expect(wakeExplainer("/some/repository")).resolves.toBeUndefined();
    expect(warn).toHaveBeenCalledTimes(1);
  } finally {
    warn.mockRestore();
  }
});
