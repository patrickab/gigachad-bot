// Checks `piAgentDir` imported from the package entry: the environment override, its leading `~` and the home directory default.
import { expect, test } from "bun:test";
import { homedir } from "node:os";
import { join } from "node:path";
import { piAgentDir } from "harness-bridge";

test("piAgentDir answers PI_CODING_AGENT_DIR when it is set and non-empty", () => {
  expect(piAgentDir({ PI_CODING_AGENT_DIR: "/custom/pi" })).toBe("/custom/pi");
});

test("piAgentDir expands a leading ~ of PI_CODING_AGENT_DIR, not another user's home", () => {
  expect(piAgentDir({ PI_CODING_AGENT_DIR: "~" })).toBe(homedir());
  expect(piAgentDir({ PI_CODING_AGENT_DIR: "~/custom/pi" })).toBe(join(homedir(), "custom", "pi"));
  expect(piAgentDir({ PI_CODING_AGENT_DIR: "~other/pi" })).toBe("~other/pi");
});

test("piAgentDir answers ~/.pi/agent when PI_CODING_AGENT_DIR is unset or empty", () => {
  const home = join(homedir(), ".pi", "agent");
  expect(piAgentDir({})).toBe(home);
  expect(piAgentDir({ PI_CODING_AGENT_DIR: undefined })).toBe(home);
  expect(piAgentDir({ PI_CODING_AGENT_DIR: "" })).toBe(home);
});
