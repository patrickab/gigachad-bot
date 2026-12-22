// A codemode script of the Pi engine end to end, on the fake Pi's native mode with throwaway agent and state dirs: on a
// session with `extras.codemode`, the calls a scripted codemode call makes show live as items naming their parent,
// equal to the transcript read back after the service restarted, and the script's usage counts once in the turn's
// result and in the last `onUsage` report. No process is left after the service stops.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type {
  AgentDefinition,
  Engine,
  EngineEvent,
  HarnessId,
  ModelId,
  RunUsage,
  SessionId,
  TranscriptItem,
  TurnId,
  TurnUsage,
} from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import type { PiUsage } from "../../src/pi/sessionFile";
import {
  codemodeToolCall,
  FAKE_PI_MODEL,
  fakePiNativeCommand,
  fakePiPrompt,
  reply,
  type FakePiUsage,
} from "../support/fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const CODEMODE_AGENT: AgentDefinition = {
  systemPrompt: "",
  tools: ["read", "write"],
  mcpServers: [],
  skills: [],
  contextFiles: [],
  extras: { extensions: [], codemode: true },
};
const TURN_TIMEOUT_MS = 30_000;
/** How long the test watches for an `onUsage` call after the turn ended. */
const NO_FURTHER_CALL_MS = 1_000;
const NESTED_CALL_COUNT = 3;
const COST_DIGITS = 9;

/** Distinct values with a binary-exact cost, so a usage counted twice or not at all shows exactly. */
function usageOf(input: number, output: number, costUsd: number): FakePiUsage {
  const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: costUsd };
  return { input, output, cacheRead: 3, cacheWrite: 1, totalTokens: input + output + 4, cost };
}

const WRITE_USAGE = usageOf(1_000, 200, 0.25);
const SCRIPT_USAGE = usageOf(30_000, 4_000, 0.5);
/** What the script used in all: Pi's sum on its tool result message. */
const SCRIPT_TOTAL_USAGE: TurnUsage = {
  inputTokens: 31_000,
  outputTokens: 4_200,
  cacheReadTokens: 6,
  cacheWriteTokens: 2,
  costUsd: 0.75,
};

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-codemode-"));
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

test(
  "a script's calls show live as items naming their parent, equal to the transcript after a restart; its usage counts once",
  async () => {
    const usages: RunUsage[] = [];
    const onUsage = (usage: RunUsage) => {
      usages.push(usage);
      return "continue" as const;
    };
    const session = await engine.createSession({ agent: CODEMODE_AGENT, harness: PI_BARE, model: MODEL, workspace, hooks: { onUsage } });
    const script = codemodeToolCall({
      calls: [
        { kind: "writeFile", path: "notes.txt", content: "hello", usage: WRITE_USAGE },
        { kind: "readFile", path: "notes.txt" },
        { kind: "tool", name: "lookup", input: { key: "missing" }, output: "no such key", isError: true },
      ],
      usage: SCRIPT_USAGE,
      continuesAfterFailure: true,
    });

    const events = engine.events({ session: session.id })[Symbol.asyncIterator]();
    let streamed: EngineEvent[];
    let turn: TurnId;
    try {
      turn = await engine.send(session.id, { message: [{ type: "text", text: fakePiPrompt(script, reply("done")) }] });
      streamed = await collectUntilTurnEnded(events);
    } finally {
      await events.return?.();
    }
    const result = await engine.awaitTurn(turn);
    await Bun.sleep(NO_FURTHER_CALL_MS);
    const liveItems = mergedItems(streamed).filter((item) => item.turn === turn);

    await engine.close();
    await stopService(stateDir);
    engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
    const { items: storedItems } = await engine.transcript(session.id);

    expect(liveItems).toEqual(storedItems.filter((item) => item.turn === turn));
    const toolItems = liveItems.filter((item) => item.type === "tool_call" || item.type === "tool_result");
    const scriptCall = toolItems.find((item) => item.type === "tool_call" && item.name === "codemode");
    const nestedItems = toolItems.filter((item) => item.callId !== scriptCall?.callId);
    expect(nestedItems.filter((item) => item.type === "tool_call")).toHaveLength(NESTED_CALL_COUNT);
    expect(nestedItems.every((item) => item.parentCallId === scriptCall?.callId)).toBe(true);

    const expectedUsage = sumOf([...(await assistantUsagesOf(session.id)), SCRIPT_TOTAL_USAGE]);
    // The engine sums in message order, the expectation in another: costs agree to rounding only.
    const usageWithCostCloseTo = { ...expectedUsage, costUsd: expect.closeTo(expectedUsage.costUsd!, COST_DIGITS) };
    expect(result).toEqual({ status: "completed", usage: usageWithCostCloseTo });
    expect(usages.at(-1)).toMatchObject({ turn, run: usageWithCostCloseTo });
  },
  TURN_TIMEOUT_MS,
);

test("after stopService no process of the test is left", async () => {
  await stopService(stateDir);
  expect(await processesUnder(root)).toEqual([]);
});

async function collectUntilTurnEnded(events: AsyncIterator<EngineEvent>): Promise<EngineEvent[]> {
  const collected: EngineEvent[] = [];
  while (true) {
    const { done, value } = await events.next();
    if (done) throw new Error(`The events ended before the turn did: ${JSON.stringify(collected)}`);
    collected.push(value);
    if (value.type === "turn.ended") return collected;
  }
}

/** The items of `events` merged by id as a consumer does: first seen first, each as last announced. */
function mergedItems(events: readonly EngineEvent[]): TranscriptItem[] {
  const itemsById = new Map<string, TranscriptItem>();
  for (const event of events) {
    if (event.type === "item.added" || event.type === "item.updated") itemsById.set(event.item.id, event.item);
  }
  return [...itemsById.values()];
}

/** The usage of each assistant message Pi wrote into the session file. */
async function assistantUsagesOf(session: SessionId): Promise<TurnUsage[]> {
  const { stdout } = await execFileAsync("find", [join(agentDir, "sessions"), "-name", `*_${session}.jsonl`]);
  const lines = (await readFile(stdout.trim(), "utf8")).split("\n").filter((line) => line !== "");
  const entries = lines.map((line) => JSON.parse(line) as { message?: { role: string; usage: PiUsage } });
  return entries.flatMap(({ message }) => {
    if (message?.role !== "assistant") return [];
    const { input, output, cacheRead, cacheWrite, cost } = message.usage;
    const costUsd = cost?.total ?? null;
    return [{ inputTokens: input, outputTokens: output, cacheReadTokens: cacheRead, cacheWriteTokens: cacheWrite, costUsd }];
  });
}

function sumOf(usages: readonly TurnUsage[]): TurnUsage {
  const total = (field: (usage: TurnUsage) => number) => usages.reduce((sum, usage) => sum + field(usage), 0);
  const costs = usages.flatMap((usage) => (usage.costUsd === null ? [] : [usage.costUsd]));
  return {
    inputTokens: total((usage) => usage.inputTokens),
    outputTokens: total((usage) => usage.outputTokens),
    cacheReadTokens: total((usage) => usage.cacheReadTokens),
    cacheWriteTokens: total((usage) => usage.cacheWriteTokens),
    costUsd: costs.length === 0 ? null : costs.reduce((sum, cost) => sum + cost, 0),
  };
}

async function processesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", directory]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}
