// Context usage of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: zero
// used tokens before any turn and the last assistant usage after one, announced as `context.usage`; a breakdown whose
// parts are sized from the session's stored definition and add up to the used tokens, the same once the service
// restarted and no Pi process runs; and no process left after the service stops.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type {
  AgentDefinition,
  ContextBreakdown,
  ContextUsage,
  Engine,
  EngineEvent,
  HarnessId,
  ModelId,
  SessionId,
  TokenCount,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { FAKE_PI_MESSAGE_USAGE, FAKE_PI_MODEL, fakePiNativeCommand, reply } from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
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
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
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

/** Runs one completed turn; answers the last `context.usage` the session's stream announced by its end. */
async function runTurnAnnouncingUsage(session: SessionId): Promise<ContextUsage | undefined> {
  const events = engine.events({ session })[Symbol.asyncIterator]();
  const turn = await engine.send(session, { message: [{ type: "text", text: reply("hello") }] });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  let announced: ContextUsage | undefined;
  for (let event = await events.next(); !event.done; event = await events.next()) {
    const value: EngineEvent = event.value;
    if (value.type === "context.usage") announced = value.usage;
    if (value.type === "turn.ended" && value.turn === turn) break;
  }
  await events.return?.();
  return announced;
}

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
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

/** The parts add up as the contract says: rows within their part, the conversation the used tokens' remainder. */
function expectAddsUp(breakdown: ContextBreakdown): void {
  const parts = [breakdown.systemPrompt, ...breakdown.contextFiles, breakdown.builtinTools, ...breakdown.mcpServers];
  expect(breakdown.conversation.tokens).toBe(Math.max(0, breakdown.usedTokens - sumOfTokens(parts)));
  expect(sumOfTokens(breakdown.skills ?? [])).toBeLessThanOrEqual(breakdown.systemPrompt.tokens);
  expect(sumOfTokens(breakdown.builtinTools.tools ?? [])).toBeLessThanOrEqual(breakdown.builtinTools.tokens);
}

test("zero used tokens before any turn, the last assistant usage after one, announced as context.usage", async () => {
  const session = await newSession(EMPTY_AGENT);
  expect(await engine.contextUsage(session)).toEqual({ usedTokens: 0, windowTokens });

  const announced = await runTurnAnnouncingUsage(session);

  const usage = await engine.contextUsage(session);
  expect(usage).toEqual({ usedTokens: FAKE_PI_MESSAGE_USAGE.totalTokens, windowTokens });
  expect(announced).toEqual(usage);
});

test("the breakdown sizes the stored definition's parts, before and after a turn, also with no Pi process", async () => {
  const agent = await breakdownDefinition();
  const session = await newSession(agent);

  const beforeTurn = await engine.contextBreakdown(session);
  expect(beforeTurn).toMatchObject({ usedTokens: 0, windowTokens, conversation: { tokens: 0 }, ...expectedParts(agent) });
  expect(beforeTurn.skills?.map((row) => row.name)).toEqual(["breakdown-skill"]);
  expectAddsUp(beforeTurn);

  await runTurnAnnouncingUsage(session);
  const afterTurn = await engine.contextBreakdown(session);
  expect(afterTurn).toMatchObject({ usedTokens: FAKE_PI_MESSAGE_USAGE.totalTokens, ...expectedParts(agent) });
  expect(afterTurn.conversation.tokens).toBeGreaterThan(0);
  expect(afterTurn.conversationParts?.user.tokens).toBeGreaterThan(0);
  expect(afterTurn.conversationParts?.assistant.tokens).toBeGreaterThan(0);
  expectAddsUp(afterTurn);

  await engine.close();
  await stopService(stateDir);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  expect(await engine.contextBreakdown(session)).toEqual(afterTurn);
  expect(await engine.contextUsage(session)).toEqual({ usedTokens: FAKE_PI_MESSAGE_USAGE.totalTokens, windowTokens });
});

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  expect(await processesUnder(root)).toEqual([]);
});
