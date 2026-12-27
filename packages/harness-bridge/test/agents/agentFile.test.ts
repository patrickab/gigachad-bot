// `loadAgentFile` and `agentRole`: one agent file read from a path, and the role that runs that agent alone.
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { join } from "node:path";
import {
  agentRole,
  loadAgentFile,
  PlaceError,
  type AgentLayers,
  type GeneralAgent,
  type HarnessId,
  type ModelId,
  type Role,
} from "../../src/index";
import { removeTemporaryDirectories, temporaryDirectory, writeText } from "../support/gitRepository";

const VALID_FILE = `---
name: scout
description: Looks around
tools: [read, grep]
---

Look first.
`;
const DEFAULTS: Role["defaults"] = { harness: "test-harness" as HarnessId, model: "test/model" as ModelId };

let directory: string;

beforeAll(async () => {
  directory = await temporaryDirectory("agent-files");
});

afterAll(removeTemporaryDirectories);

function placeErrorOf(action: () => unknown): PlaceError {
  try {
    action();
  } catch (error) {
    if (error instanceof PlaceError) return error;
    throw error;
  }
  throw new Error("Expected a PlaceError, nothing was thrown");
}

test("a valid file gives its agent", async () => {
  const path = join(directory, "scout.md");
  await writeText(path, VALID_FILE);

  expect(loadAgentFile(path)).toEqual({
    name: "scout",
    description: "Looks around",
    prompt: "Look first.",
    layers: { tools: ["read", "grep"] },
  });
});

describe("a refused file names its path and the field", () => {
  const cases = [
    { title: "missing file", fileName: "absent", text: null, code: "not_found", field: "does not exist" },
    { title: "broken YAML", fileName: "broken", text: "---\nname: [\n---\nDo.", code: "invalid", field: "frontmatter" },
    { title: "no name", fileName: "nameless", text: VALID_FILE.replace("name: scout\n", ""), code: "invalid", field: "name:" },
    {
      title: "no description",
      fileName: "undescribed",
      text: VALID_FILE.replace("description: Looks around\n", ""),
      code: "invalid",
      field: "description:",
    },
    { title: "empty prompt", fileName: "mute", text: VALID_FILE.replace("Look first.", ""), code: "invalid", field: "prompt:" },
    {
      title: "wrong tools value",
      fileName: "toolless",
      text: VALID_FILE.replace("[read, grep]", "read"),
      code: "invalid",
      field: "tools:",
    },
  ] as const;

  test.each(cases)("$title", async ({ fileName, text, code, field }) => {
    const path = join(directory, `${fileName}.md`);
    if (text !== null) await writeText(path, text);

    const error = placeErrorOf(() => loadAgentFile(path));

    expect({ code: error.code, path: error.path }).toEqual({ code, path });
    expect(error.message).toContain(path);
    expect(error.issues.join("\n")).toContain(field);
  });
});

function agentWith(layers: AgentLayers): GeneralAgent {
  return { name: "scout", description: "Looks around", prompt: "Look first.", layers };
}

test("a role of an agent has its name, prompt and tools and nothing else of its own", () => {
  const role = agentRole(agentWith({ tools: ["read", "grep"] }), { path: "/agents/scout.md", defaults: DEFAULTS });

  expect(role).toEqual({
    name: "scout",
    path: "/agents/scout.md",
    defaults: DEFAULTS,
    hasHandoff: false,
    systemPrompt: "Look first.",
    tools: ["read", "grep"],
    mcpServers: [],
    skills: [],
    contextFiles: [],
    handoffSchema: null,
    harnessExtras: {},
    serverTools: {},
  });
});

describe("a role is refused, naming the field", () => {
  const cases: { title: string; layers: AgentLayers; field: string }[] = [
    { title: "absent tools", layers: {}, field: "tools:" },
    { title: "unknown tool", layers: { tools: ["read", "teleport"] }, field: "tools[1]:" },
    { title: "another layer", layers: { tools: ["read"], thinking: "high" }, field: "thinking:" },
  ];

  test.each(cases)("$title", ({ layers, field }) => {
    const error = placeErrorOf(() => agentRole(agentWith(layers), { path: "/agents/scout.md", defaults: DEFAULTS }));

    expect({ code: error.code, path: error.path }).toEqual({ code: "invalid", path: "/agents/scout.md" });
    expect(error.issues.join("\n")).toContain(field);
  });
});
