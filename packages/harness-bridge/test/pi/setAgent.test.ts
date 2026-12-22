// `setAgent` on the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs: the next Pi process
// of a session loads the new definition, a refused one keeps the old, an unknown session rejects `not_found`, and
// `contextBreakdown` reads the new definition once the context usage group declares `contextUsage`.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type HarnessId,
  type ModelId,
  type SessionId,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { PI_BARE_CAPABILITIES } from "../../src/pi/service/sessionMethods";
import { FAKE_PI_MODEL, fakePiNativeCommand, loadedDefinition } from "../support/fakePi";

const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const TURN_TIMEOUT_MS = 30_000;

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-set-agent-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

/** A definition whose system prompt and context file each hold a marker of its own. */
async function markedDefinition(): Promise<{ agent: AgentDefinition; markers: string[] }> {
  const marker = (part: string) => `marker-${part}-${crypto.randomUUID().slice(0, 8)}`;
  const [systemPromptMarker, contextFileMarker] = [marker("system-prompt"), marker("context-file")];
  const contextFile = join(root, `${contextFileMarker}.md`);
  await writeFile(contextFile, contextFileMarker);
  const agent: AgentDefinition = {
    systemPrompt: systemPromptMarker,
    tools: ["read"],
    mcpServers: [],
    skills: [],
    contextFiles: [{ path: contextFile }],
  };
  return { agent, markers: [systemPromptMarker, contextFileMarker] };
}

async function createSession(agent: AgentDefinition): Promise<SessionId> {
  return (await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace })).id;
}

/** What the session's Pi process was started with, as the fake's `loadedDefinition` reports it. */
async function loadedInstructionsOf(session: SessionId): Promise<string> {
  const turn = await engine.send(session, { message: [{ type: "text", text: loadedDefinition() }] });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  const { items } = await engine.transcript(session);
  const [reply] = items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
  return (JSON.parse(reply!) as { instructions: string }).instructions;
}

async function rejectionOf(operation: Promise<unknown>): Promise<EngineError> {
  const rejection = await operation.then(
    () => undefined,
    (error: unknown) => error,
  );
  expect(rejection).toBeInstanceOf(EngineError);
  return rejection as EngineError;
}

/** What a refusal says beyond its message. */
function refusalOf(error: EngineError): Pick<EngineError, "code" | "field" | "harness" | "capability"> {
  return { code: error.code, field: error.field, harness: error.harness, capability: error.capability };
}

function expectOnlyMarkersOf(instructions: string, loaded: string[], replaced: string[]): void {
  for (const marker of loaded) expect(instructions).toContain(marker);
  for (const marker of replaced) expect(instructions).not.toContain(marker);
}

test("a session that has not run loads the new definition at its first turn", async () => {
  const [created, replacement] = [await markedDefinition(), await markedDefinition()];
  const session = await createSession(created.agent);

  await engine.setAgent(session, replacement.agent);

  expectOnlyMarkersOf(await loadedInstructionsOf(session), replacement.markers, created.markers);
}, TURN_TIMEOUT_MS);

test("a refused definition rejects as createSession does and the next process loads the old one", async () => {
  const created = await markedDefinition();
  const session = await createSession(created.agent);
  const refused: AgentDefinition[] = [
    { ...created.agent, tools: ["web_fetch"] },
    { ...created.agent, contextFiles: [{ path: "relative/context.md" }] },
    { ...created.agent, contextFiles: [{ path: join(root, "missing.md") }] },
    { ...created.agent, extras: { agentDirEntries: ["../outside"] } },
  ];

  for (const agent of refused) {
    const creationRefusal = await rejectionOf(createSession(agent));
    const replacementRefusal = await rejectionOf(engine.setAgent(session, agent));
    expect(refusalOf(replacementRefusal)).toEqual(refusalOf(creationRefusal));
  }

  const instructions = await loadedInstructionsOf(session);
  for (const marker of created.markers) expect(instructions).toContain(marker);
}, TURN_TIMEOUT_MS);

test("an unknown session rejects not_found", async () => {
  const { agent } = await markedDefinition();
  const refusal = await rejectionOf(engine.setAgent("unknown-session" as SessionId, agent));
  expect(refusal.code).toBe("not_found");
});

const isContextUsageBuilt = PI_BARE_CAPABILITIES.includes("contextUsage");

test.if(isContextUsageBuilt)("contextBreakdown names the new definition's context files", async () => {
  const [created, replacement] = [await markedDefinition(), await markedDefinition()];
  const session = await createSession(created.agent);

  await engine.setAgent(session, replacement.agent);
  const breakdown = await engine.contextBreakdown(session);

  const contextFilePaths = replacement.agent.contextFiles.map((file) => file.path);
  expect(breakdown.contextFiles.map((file) => file.path)).toEqual(contextFilePaths);
});
