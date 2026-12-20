// The fork body `translateDefinition` builds from a definition's system prompt and context files (contract
// `agent-definition-context`): labelled blocks in definition order, no context file path left for the fork.
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { EngineError, type AgentDefinition, type HarnessId, type Json } from "harness-bridge";

import { translateDefinition } from "../../src/t3/agentDefinition";

const BARE_HARNESSES = ["pi-bare", "claude-bare", "codex-bare"] as HarnessId[];
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

let directory: string;
let plainFile: string;
let specialFile: string;

beforeAll(async () => {
  directory = await mkdtemp(join(tmpdir(), "harness-bridge-agent-definition-"));
  const specialDirectory = join(directory, `a&b"c<d`);
  await mkdir(specialDirectory);
  plainFile = join(directory, "AGENTS.md");
  specialFile = join(specialDirectory, "CLAUDE.md");
  await writeFile(plainFile, "Plain rules\n");
  await writeFile(specialFile, "Special rules");
});

afterAll(async () => {
  if (directory) await rm(directory, { recursive: true, force: true });
});

describe.each(BARE_HARNESSES)("%s", (harness) => {
  test("labels each context file after the system prompt, in definition order, and sends no path", async () => {
    const agent = { ...EMPTY_AGENT, systemPrompt: "Be brief.", contextFiles: [{ path: specialFile }, { path: plainFile }] };

    const body = await translateDefinition(harness, agent);

    const escapedSpecialFile = specialFile.replace(`a&b"c<d`, "a&amp;b&quot;c&lt;d");
    expect(body.systemPrompt).toBe(
      "Be brief.\n\n" +
        `<project_instructions path="${escapedSpecialFile}">\nSpecial rules\n</project_instructions>\n\n` +
        `<project_instructions path="${plainFile}">\nPlain rules\n\n</project_instructions>`,
    );
    expect(body.contextFiles).toEqual([]);
  });

  test("an empty system prompt leaves only the labelled blocks", async () => {
    const body = await translateDefinition(harness, { ...EMPTY_AGENT, contextFiles: [{ path: plainFile }] });

    expect(body.systemPrompt).toBe(`<project_instructions path="${plainFile}">\nPlain rules\n\n</project_instructions>`);
  });

  test("an empty system prompt without context files stays empty", async () => {
    expect((await translateDefinition(harness, EMPTY_AGENT)).systemPrompt).toBe("");
  });
});

test.each([
  ["a relative path", "AGENTS.md"],
  ["an unreadable path", "/nonexistent/harness-bridge/AGENTS.md"],
])("%s rejects invalid_input naming it", async (_case, path) => {
  const rejection = await translateDefinition("pi-bare" as HarnessId, { ...EMPTY_AGENT, contextFiles: [{ path }] }).catch(
    (error: unknown) => error,
  );

  expect(rejection).toBeInstanceOf(EngineError);
  expect(rejection).toMatchObject({ code: "invalid_input" });
  expect((rejection as EngineError).message).toContain(path);
});

describe("pi extras", () => {
  const translate = (extras: Json) => translateDefinition("pi-bare" as HarnessId, { ...EMPTY_AGENT, extras });

  test("valid agentDirEntries and settingsKeys pass on unchanged under the pi key", async () => {
    const extras = { extensions: [], agentDirEntries: ["prompts", "themes/dark.json"], settingsKeys: ["theme"] };

    expect((await translate(extras)).extras).toEqual({ pi: extras });
  });

  test.each([
    ["an invalid entry", ["prompts", "../x"], "../x"],
    ["a non-list value", "prompts", "prompts"],
    ["a non-string entry", [1], "1"],
  ])("%s rejects invalid_input naming it", async (_case, agentDirEntries, named) => {
    const rejection = await translate({ extensions: [], agentDirEntries }).catch((error: unknown) => error);

    expect(rejection).toBeInstanceOf(EngineError);
    expect(rejection).toMatchObject({ code: "invalid_input" });
    expect((rejection as EngineError).message).toContain(named);
  });

  test("valid agentDirFiles beside non-overlapping agentDirEntries pass on unchanged under the pi key", async () => {
    const extras = {
      extensions: [],
      agentDirEntries: ["factory", "context-prune"],
      agentDirFiles: { "context-prune-extra/settings.json": "{}", "context-usage-ratios.json": "[]" },
      agentDirCopies: ["context-usage-ratios.json"],
    };

    expect((await translate(extras)).extras).toEqual({ pi: extras });
  });

  test.each([
    ["a non-object value", ["a.json"], [], "agentDirFiles"],
    ["a non-string content", { "a.json": 1 }, [], "agentDirFiles"],
    ["a '..' key", { "../x": "" }, [], "../x"],
    ["an absolute key", { "/abs": "" }, [], "/abs"],
    ["auth.json", { "auth.json": "" }, [], "auth.json"],
    ["models.json", { "models.json": "" }, [], "models.json"],
    ["models-store.json", { "models-store.json": "" }, [], "models-store.json"],
    ["mcp.json", { "mcp.json": "" }, [], "mcp.json"],
    ["settings.json", { "./settings.json": "" }, [], "./settings.json"],
    ["a key equal to an agentDirEntries entry", { prompts: "" }, ["prompts"], "prompts"],
    ["a key under an agentDirEntries entry", { "context-prune/settings.json": "" }, ["context-prune"], "context-prune/settings.json"],
  ] as [string, Json, string[], string][])("agentDirFiles with %s rejects invalid_input naming it", async (_case, agentDirFiles, agentDirEntries, named) => {
    const rejection = await translate({ extensions: [], agentDirEntries, agentDirFiles }).catch((error: unknown) => error);

    expect(rejection).toBeInstanceOf(EngineError);
    expect(rejection).toMatchObject({ code: "invalid_input" });
    expect((rejection as EngineError).message).toContain(named);
  });
});
