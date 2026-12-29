// Tests of the context breakdown and usage: which part of a session's context counts how many tokens.
import { beforeAll, expect, test } from "bun:test";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { AgentDefinition, ContextBreakdown, ModelId, SessionId, TokenCount } from "harness-bridge";

import { stopService } from "../../src/pi/client";
import { breakdownOf, readPiContextUsage } from "../../src/pi/contextBreakdown";
import { FAKE_PI_MESSAGE_USAGE, FAKE_PI_MODEL, fakePiPrompt, reply, reportContextUsage } from "../support/fakePi";
import { createFakeSession, sendText } from "../support/piSessions";
import { connectQuietPi, usePi } from "../support/quietService";

const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const CONTEXT_FILE_CONTENT = "Answer briefly.\n";
const CHARACTERS_PER_TOKEN = 4;

const home = usePi();
let windowTokens: number | null;

beforeAll(async () => {
  const [harness] = await home.engine.harnesses();
  windowTokens = harness!.models.find((model) => model.id === MODEL)!.contextWindow;
});

async function newSession(agent: AgentDefinition): Promise<SessionId> {
  return createFakeSession(home.engine, { agent, workspace: home.workspace });
}

function estimated(characters: number): TokenCount {
  return { tokens: Math.ceil(characters / CHARACTERS_PER_TOKEN), estimated: true };
}

function sumOfTokens(counts: readonly TokenCount[]): number {
  return counts.reduce((total, count) => total + count.tokens, 0);
}

/** A definition with a system prompt, one context file and one skill in the workspace, two tools and an MCP server. */
async function breakdownDefinition(): Promise<AgentDefinition> {
  const contextFile = join(home.workspace, "BREAKDOWN.md");
  await writeFile(contextFile, CONTEXT_FILE_CONTENT);
  const skillDirectory = join(home.workspace, "breakdown-skill");
  await mkdir(skillDirectory, { recursive: true });
  await writeFile(join(skillDirectory, "SKILL.md"), "---\nname: breakdown-skill\ndescription: A skill.\n---\n");
  return {
    systemPrompt: "You are a test agent.",
    tools: ["read", "bash"],
    mcpServers: [{ name: "breakdown-kit", command: "/bin/true", args: [] }],
    skills: [{ name: "breakdown-skill", path: skillDirectory }],
    contextFiles: [{ path: contextFile }],
  };
}

/** The parts the breakdown of `agent` must carry, sized at ceil(characters / 4). */
function expectedParts(agent: AgentDefinition) {
  const [skill] = agent.skills;
  const [contextFile] = agent.contextFiles;
  const block = `<project_instructions path="${contextFile!.path}">\n${CONTEXT_FILE_CONTENT}\n</project_instructions>`;
  return {
    systemPrompt: estimated(agent.systemPrompt.length + skill!.name.length + skill!.path.length),
    contextFiles: [{ path: contextFile!.path, ...estimated(block.length) }],
    builtinTools: {
      ...estimated("bash".length + "read".length),
      tools: [{ name: "bash", ...estimated("bash".length) }, { name: "read", ...estimated("read".length) }],
    },
    mcpServers: [{ name: "breakdown-kit", ...estimated(JSON.stringify(agent.mcpServers[0]).length) }],
  };
}

function expectAddsUp(breakdown: ContextBreakdown): void {
  const parts = [breakdown.systemPrompt, ...breakdown.contextFiles, breakdown.builtinTools, ...breakdown.mcpServers];
  expect(breakdown.conversation.tokens).toBe(Math.max(0, breakdown.usedTokens - sumOfTokens(parts)));
  expect(sumOfTokens(breakdown.skills ?? [])).toBeLessThanOrEqual(breakdown.systemPrompt.tokens);
  expect(sumOfTokens(breakdown.builtinTools.tools ?? [])).toBeLessThanOrEqual(breakdown.builtinTools.tokens);
}

test("a server whose tools are found on demand counts its name and description alone", async () => {
  const server = { name: "found-later", description: "Finds notes.", isOnDemand: true, command: "/bin/true", args: [] };
  const session = await newSession({ ...(await breakdownDefinition()), mcpServers: [server] });

  const { mcpServers } = await home.engine.contextBreakdown(session);

  expect(mcpServers).toEqual([{ name: server.name, ...estimated((server.name + server.description).length) }]);
});

test("the context files' share of the reported preamble is split over them by size and counted once", () => {
  const items = [{ name: "preamble", chars: 400 }];
  const categories = [{ id: "system", tokens: 200, chars: 400, items }];
  const report = readPiContextUsage([JSON.stringify({ type: "context_usage", version: 1, breakdown: { categories } })]);
  const contextFiles = [
    { path: "/small.md", block: "s".repeat(40) },
    { path: "/large.md", block: "l".repeat(120) },
  ];
  const definition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles };

  const breakdown = breakdownOf({ usedTokens: 200, windowTokens: null }, definition, report, []);

  expect(breakdown).toMatchObject({
    systemPrompt: { tokens: 120, estimated: false },
    contextFiles: [
      { path: "/small.md", tokens: 20, estimated: false },
      { path: "/large.md", tokens: 60, estimated: false },
    ],
    conversation: { tokens: 0 },
  });
});

test("a session without a definition shows the files Pi loaded itself, by path", () => {
  const categories = [
    { id: "system", tokens: 10, chars: 40, items: [{ name: "(untagged)", chars: 40 }] },
    { id: "contextFiles", tokens: 6, chars: 24, items: [{ name: "/home/AGENTS.md", chars: 24 }] },
  ];
  const report = readPiContextUsage([JSON.stringify({ type: "context_usage", version: 1, breakdown: { categories } })]);

  const breakdown = breakdownOf({ usedTokens: 20, windowTokens: null }, undefined, report, []);

  expect(breakdown).toMatchObject({
    systemPrompt: { tokens: 10, estimated: false },
    contextFiles: [{ path: "/home/AGENTS.md", tokens: 6, estimated: false }],
    conversation: { tokens: 4 },
  });
});

test("the breakdown sizes the stored definition's parts, before and after a turn, also with no Pi process", async () => {
  const agent = await breakdownDefinition();
  const session = await newSession(agent);

  const beforeTurn = await home.engine.contextBreakdown(session);
  expect(beforeTurn).toMatchObject({ usedTokens: 0, windowTokens, conversation: { tokens: 0 }, ...expectedParts(agent) });
  expect(beforeTurn.skills?.map((row) => row.name)).toEqual(["breakdown-skill"]);
  expectAddsUp(beforeTurn);

  const turn = await sendText(home.engine, session, reply("hello"));
  expect(await home.engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  const afterTurn = await home.engine.contextBreakdown(session);
  expect(afterTurn).toMatchObject({ usedTokens: FAKE_PI_MESSAGE_USAGE.totalTokens, ...expectedParts(agent) });
  expect(afterTurn.conversation.tokens).toBeGreaterThan(0);
  expect(afterTurn.conversationParts?.user.tokens).toBeGreaterThan(0);
  expect(afterTurn.conversationParts?.assistant.tokens).toBeGreaterThan(0);
  expectAddsUp(afterTurn);

  await home.engine.close();
  await stopService(home.stateDir);
  home.engine = await connectQuietPi(home);
  expect(await home.engine.contextBreakdown(session)).toEqual(afterTurn);
  expect(await home.engine.contextUsage(session)).toEqual({ usedTokens: FAKE_PI_MESSAGE_USAGE.totalTokens, windowTokens });
});
