// `ownAgentSource` on a temp folder of agent files and a temp skill library.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { join } from "node:path";
import { ownAgentSource, type AgentId, type AgentSource } from "../../src/index";
import { removeTemporaryDirectories, temporaryDirectory, writeText } from "../support/gitRepository";

const FULL_AGENT = `---
name: Full
description: Sets everything
model: anthropic/claude
skills: [de-slop]
connectors: [linear, notion]
thinking:
color: { shade: blue }
---

Look at the diff first.
`;

let root: string;
let source: AgentSource;

beforeAll(async () => {
  root = await temporaryDirectory("own-agents");
  const files: Record<string, string> = {
    "agents/plain.md": "---\nname: Plain\ndescription: Does it\n---\nDo it.\n",
    "agents/full.md": FULL_AGENT,
    "agents/alias.md": "---\nname: Alias\ndescription: By alias\nmodel: sonnet\n---\nDo it.",
    "agents/broken-yaml.md": "---\nname: [unclosed\n---\nDo it.",
    "agents/broken-fields.md": "---\nname: Nameless\ntools: read\n---\n",
    "agents/no-frontmatter.md": "Do it.",
    "agents/notes.txt": "a loose file",
    "skills/slop-folder/SKILL.md": "---\nname: de-slop\n---\nClean up.",
  };
  for (const [path, text] of Object.entries(files)) await writeText(join(root, path), text);
  source = ownAgentSource({ directory: join(root, "agents"), skillLibrary: join(root, "skills") });
});

afterAll(removeTemporaryDirectories);

function read(name: string) {
  return source.readAgent({ id: `own:${name}` as AgentId, version: null });
}

test("a file with name, description and body is an agent", async () => {
  expect(await read("plain")).toEqual({
    agent: { name: "Plain", description: "Does it", prompt: "Do it.", layers: {} },
    issues: [],
  });
});

test("the frontmatter arrives in the definition's shapes, an unknown key as read", async () => {
  expect((await read("full"))?.agent.layers as unknown).toEqual({
    model: { id: "anthropic/claude" },
    skills: [{ name: "de-slop" }],
    connectors: [{ name: "linear" }, { name: "notion" }],
    color: { shade: "blue" },
  });
  expect((await read("alias"))?.agent.layers).toEqual({ model: { alias: "sonnet" } });
});

test("broken files are left out while the others are listed", async () => {
  const listed = await source.listAgents();
  expect(listed.map(({ ref }) => ref as unknown)).toEqual([
    { id: "own:alias", version: null },
    { id: "own:full", version: null },
    { id: "own:plain", version: null },
  ]);
});

test("reading a broken agent rejects with every problem of its file", async () => {
  const error = await read("broken-fields").catch((caught: unknown) => caught);
  expect(error).toMatchObject({ code: "invalid", path: "own:broken-fields" });
  const fields = (error as { issues: string[] }).issues.map((issue) => issue.split(":")[0]);
  expect(fields).toEqual(["description", "prompt", "tools"]);
});

test("a missing folder lists nothing", async () => {
  expect(await ownAgentSource({ directory: join(root, "nowhere") }).listAgents()).toEqual([]);
});

test("an unknown name, a path and a version are no agent of the owner", async () => {
  expect(await read("nobody")).toBeNull();
  expect(await read("../agents/plain")).toBeNull();
  expect(await source.readAgent({ id: "own:plain" as AgentId, version: "1" })).toBeNull();
});

test("a skill is found by its name, never by a version", async () => {
  expect(await source.findSkill({ name: "de-slop" })).toEqual({ name: "de-slop", path: join(root, "skills/slop-folder") });
  expect(await source.findSkill({ name: "de-slop", version: "1" })).toBeNull();
  expect(await source.findSkill({ name: "nothing" })).toBeNull();
});
