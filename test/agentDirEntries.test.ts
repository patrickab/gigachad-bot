// Checks `agentDirEntryIssue`, imported from the package entry, against valid and invalid agent dir entries.
import { expect, test } from "bun:test";
import { agentDirEntryIssue } from "harness-bridge";

const validEntries = ["prompts", "themes/dark.json", "./prompts", "prompts/settings.json"];
const invalidEntries = ["", ".", "./", "/abs", "~/x", "../x", "a/../b", "settings.json", "./settings.json"];

test("agentDirEntryIssue accepts valid entries and gives a reason for invalid ones", () => {
  for (const entry of validEntries) expect(agentDirEntryIssue(entry), entry).toBeNull();
  for (const entry of invalidEntries) expect(agentDirEntryIssue(entry), entry).toBeTypeOf("string");
});
