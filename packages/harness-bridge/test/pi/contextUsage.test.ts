import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type {
  AgentDefinition,
  ContextBreakdown,
  Engine,
  HarnessId,
  ModelId,
  SessionId,
  TokenCount,
} from "harness-bridge";

import { stopService } from "../../src/pi/client";
import { breakdownOf, readPiContextUsage } from "../../src/pi/contextBreakdown";
import { FAKE_PI_MESSAGE_USAGE, FAKE_PI_MODEL, fakePiPrompt, reply, reportContextUsage } from "../support/fakePi";
import { connectQuietPi } from "../support/quietService";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const CONTEXT_FILE_CONTENT = "Answer briefly.\n";
const CHARACTERS_PER_TOKEN = 4;

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;
let windowTokens: number | null;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-context-usage-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectQuietPi({ agentDir, stateDir });
  const [harness] = await engine.harnesses();
  windowTokens = harness!.models.find((model) => model.id === MODEL)!.contextWindow;
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

async function newSession(agent: AgentDefinition): Promise<SessionId> {
  return (await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace })).id;
}

function estimated(characters: number): TokenCount {
  return { tokens: Math.ceil(characters / CHARACTERS_PER_TOKEN), estimated: true };
}

function sumOfTokens(counts: readonly TokenCount[]): number {
  return counts.reduce((total, count) => total + count.tokens, 0);
}

/** A definition with a system prompt, one context file and one skill in the workspace, two tools and an MCP server. */
async function breakdownDefinition(): Promise<AgentDefinition> {
  const contextFile = join(workspace, "BREAKDOWN.md");
  await writeFile(contextFile, CONTEXT_FILE_CONTENT);
  const skillDirectory = join(workspace, "breakdown-skill");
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

  const { mcpServers } = await engine.contextBreakdown(session);

  expect(mcpServers).toEqual([{ name: server.name, ...estimated((server.name + server.description).length) }]);
});

test("the reported project_instructions item is split over the definition's context files by their size", async () => {
  const definition = await breakdownDefinition();
  const [smallFile] = definition.contextFiles;
  const largeFile = { path: join(workspace, "LARGE.md") };
  await writeFile(largeFile.path, CONTEXT_FILE_CONTENT.repeat(20));
  const session = await newSession({ ...definition, contextFiles: [smallFile!, largeFile] });
  const [smallEstimate, largeEstimate] = (await engine.contextBreakdown(session)).contextFiles;
  const reportedTokens = 2 * (smallEstimate!.tokens + largeEstimate!.tokens);

  const report = reportContextUsage({
    systemPrompt: 31,
    contextFiles: [{ path: "any", tokens: reportedTokens }],
    builtinTools: 0,
    mcpServers: [],
  });
  const turn = await engine.send(session, { message: [{ type: "text", text: fakePiPrompt(report, reply("hello")) }] });
  await engine.awaitTurn(turn);

  const { systemPrompt, contextFiles } = await engine.contextBreakdown(session);
  expect(systemPrompt).toEqual({ tokens: 31, estimated: false });
  expect(contextFiles).toEqual([
    { path: smallFile!.path, tokens: 2 * smallEstimate!.tokens, estimated: false },
    { path: largeFile.path, tokens: 2 * largeEstimate!.tokens, estimated: false },
  ]);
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

  const beforeTurn = await engine.contextBreakdown(session);
  expect(beforeTurn).toMatchObject({ usedTokens: 0, windowTokens, conversation: { tokens: 0 }, ...expectedParts(agent) });
  expect(beforeTurn.skills?.map((row) => row.name)).toEqual(["breakdown-skill"]);
  expectAddsUp(beforeTurn);

  const turn = await engine.send(session, { message: [{ type: "text", text: reply("hello") }] });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  const afterTurn = await engine.contextBreakdown(session);
  expect(afterTurn).toMatchObject({ usedTokens: FAKE_PI_MESSAGE_USAGE.totalTokens, ...expectedParts(agent) });
  expect(afterTurn.conversation.tokens).toBeGreaterThan(0);
  expect(afterTurn.conversationParts?.user.tokens).toBeGreaterThan(0);
  expect(afterTurn.conversationParts?.assistant.tokens).toBeGreaterThan(0);
  expectAddsUp(afterTurn);

  await engine.close();
  await stopService(stateDir);
  engine = await connectQuietPi({ agentDir, stateDir });
  expect(await engine.contextBreakdown(session)).toEqual(afterTurn);
  expect(await engine.contextUsage(session)).toEqual({ usedTokens: FAKE_PI_MESSAGE_USAGE.totalTokens, windowTokens });
});
