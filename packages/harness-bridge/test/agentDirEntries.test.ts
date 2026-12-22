// Checks the agent dir path rules imported from the package entry: `agentDirEntryIssue` for linked entries,
// `agentDirFileIssue` for copied files and `overlappingAgentDirEntry` for copies that touch a link.
import { expect, test } from "bun:test";
import { agentDirEntryIssue, agentDirFileIssue, overlappingAgentDirEntry } from "harness-bridge";

const validEntries = ["prompts", "themes/dark.json", "./prompts", "prompts/settings.json"];
const invalidEntries = ["", ".", "./", "/abs", "~/x", "../x", "a/../b", "settings.json", "./settings.json"];

test("agentDirEntryIssue accepts valid entries and gives a reason for invalid ones", () => {
  for (const entry of validEntries) expect(agentDirEntryIssue(entry), entry).toBeNull();
  for (const entry of invalidEntries) expect(agentDirEntryIssue(entry), entry).toBeTypeOf("string");
});

const reservedFiles = ["auth.json", "models.json", "models-store.json", "mcp.json", "settings.json"];
const validFiles = ["context-prune/settings.json", "context-usage-ratios.json", "./themes/dark.json", "a/auth.json"];
const invalidFiles = [
  "",
  ".",
  "./",
  "/abs",
  "~/x",
  "../x",
  "a/../b",
  ...reservedFiles,
  ...reservedFiles.map((name) => `./${name}`),
];

test("agentDirFileIssue accepts valid file paths and gives a reason for invalid ones", () => {
  for (const path of validFiles) expect(agentDirFileIssue(path), path).toBeNull();
  for (const path of invalidFiles) expect(agentDirFileIssue(path), path).toBeTypeOf("string");
});

const overlapCases: [path: string, entries: string[], expected: string | null][] = [
  ["context-prune", ["context-prune"], "context-prune"],
  ["context-prune/settings.json", ["context-prune"], "context-prune"],
  ["themes", ["themes/dark.json"], "themes/dark.json"],
  ["prompts", ["./prompts"], "./prompts"],
  ["prompts//a.md", ["prompts/"], "prompts/"],
  ["context-prune-extra/a.json", ["context-prune"], null],
  ["context", ["context-prune"], null],
  ["themes/light.json", ["themes/dark.json"], null],
  ["a.json", [], null],
  ["skills/x.md", ["prompts", "skills", "skills/x.md"], "skills"],
];

test("overlappingAgentDirEntry finds the entry a path equals, lies under or contains", () => {
  for (const [path, entries, expected] of overlapCases) {
    expect(overlappingAgentDirEntry(path, entries), `${path} vs ${entries.join(",")}`).toBe(expected);
  }
});
