// Checks `piAgentDir` imported from the package entry: the environment override and the home directory default.
import { expect, test } from "bun:test";
import { homedir } from "node:os";
import { join } from "node:path";
import { piAgentDir } from "harness-bridge";

test("piAgentDir answers PI_CODING_AGENT_DIR when it is set and non-empty", () => {
  expect(piAgentDir({ PI_CODING_AGENT_DIR: "/custom/pi" })).toBe("/custom/pi");
});

test("piAgentDir answers ~/.pi/agent when PI_CODING_AGENT_DIR is unset or empty", () => {
  const home = join(homedir(), ".pi", "agent");
  expect(piAgentDir({})).toBe(home);
  expect(piAgentDir({ PI_CODING_AGENT_DIR: undefined })).toBe(home);
  expect(piAgentDir({ PI_CODING_AGENT_DIR: "" })).toBe(home);
});
