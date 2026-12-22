// A compaction in a running Pi process, on the fake Pi's native mode with throwaway agent and state dirs: while the
// turn still runs, `contextUsage` answers the compacted value with its `context.usage` announced, and the live
// transcript equals the one read from the file once the process ended. No process is left after the service stops.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { ContextUsage, Engine, EngineEvent, HarnessId, ModelId, SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { connectService, stopService } from "../../src/pi/client";
import { LIFECYCLE_METHODS } from "../../src/pi/service/lifecycle";
import {
  busyUntilAborted,
  compactContext,
  FAKE_PI_MESSAGE_USAGE,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  reply,
} from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
/** Context tokens after a compaction until the next assistant usage, as the session file reads them. */
const COMPACTED_TOKENS = 0;

let root: string;
let agentDir: string;
let stateDir: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-live-compaction-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  await mkdir(agentDir);
  engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

test("a live compaction drops contextUsage with its event, and the live transcript equals the stored one", async () => {
  const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
  const workspace = join(root, "workspace");
  await mkdir(workspace);
  const session = (await engine.createSession({ agent, harness: PI_BARE, model: MODEL, workspace })).id;
  const [harness] = await engine.harnesses();
  const windowTokens = harness!.models.find((model) => model.id === MODEL)!.contextWindow;
  const events = engine.events({ session })[Symbol.asyncIterator]();

  const prompt = fakePiPrompt(reply("before the compaction"), compactContext("what came before"), busyUntilAborted());
  const turn = await engine.send(session, { message: [{ type: "text", text: prompt }] });
  const announcedUsages = await usagesUntilCompacted(events);
  await events.return?.();

  const compactedUsage = { usedTokens: COMPACTED_TOKENS, windowTokens };
  expect(announcedUsages).toEqual([{ usedTokens: FAKE_PI_MESSAGE_USAGE.totalTokens, windowTokens }, compactedUsage]);
  expect(await engine.contextUsage(session)).toEqual(compactedUsage);
  const liveItems = (await engine.transcript(session)).items;

  await engine.interrupt(session);
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "interrupted" });
  await closeIdleProcess(session);

  expect((await engine.transcript(session)).items).toEqual(liveItems);
  expect(await engine.contextUsage(session)).toEqual(compactedUsage);
});

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  expect(await processesUnder(root)).toEqual([]);
});

/** The `context.usage` values announced up to and including the first one at the compacted value. */
async function usagesUntilCompacted(events: AsyncIterator<EngineEvent>): Promise<ContextUsage[]> {
  const usages: ContextUsage[] = [];
  for (let event = await events.next(); !event.done; event = await events.next()) {
    if (event.value.type !== "context.usage") continue;
    usages.push(event.value.usage);
    if (event.value.usage.usedTokens === COMPACTED_TOKENS) break;
  }
  return usages;
}

/** Ends the session's idle Pi process as the service's idle close does. */
async function closeIdleProcess(session: SessionId): Promise<void> {
  const service = await connectService({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  try {
    await service.call(LIFECYCLE_METHODS.closeIdleProcess, { id: session });
  } finally {
    await service.close();
  }
}

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}
