// Context folds and prunes of the Pi engine, on the fake Pi's native mode with throwaway agent and state dirs:
// `pi-bare` declares `contextFold` and `contextPrune`, a fold and a prune record written during a turn arrive live as
// `context_folded` / `context_pruned` items equal by id to the stored transcript's (`at` = the record's entry time),
// a record that does not resolve gives no item, and the stored items read the same from a new service that runs no Pi
// process. The freed tokens of prune records are checked on the pure mapping.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { AgentDefinition, Engine, EngineEvent, HarnessId, ModelId, SessionId, TranscriptItem, TurnId } from "harness-bridge";

import { stopService } from "../../src/pi/client";
import { contextEditItems } from "../../src/pi/contextEdits";
import {
  FAKE_PI_MODEL,
  fakePiPrompt,
  foldContext,
  pruneToolCalls,
  reply,
  sendCustomMessage,
  toolCall,
} from "../support/fakePi";
import { connectQuietPi } from "../support/quietService";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const LOOKUP_OUTPUT = `found:\n${"a line the lookup matched\n".repeat(20)}`;
const PRUNE_SUMMARY = "two lookups pruned";
const FOLD = { summary: "the first turn", fromTurn: 1, toTurn: 1, title: "Setup", ledger: ["keep the API"], freedTokens: 5 };
/** A fold record naming a turn the session never had: it does not resolve. */
const UNRESOLVED_FOLD_DETAILS = { folds: [{ summary: "no such turn", fromTurn: 7, toTurn: 7 }] };

type FoldedItem = Extract<TranscriptItem, { type: "context_folded" }>;
type PrunedItem = Extract<TranscriptItem, { type: "context_pruned" }>;

let root: string;
let agentDir: string;
let stateDir: string;
let workspace: string;
let engine: Engine;
let session: SessionId;
let storedWhileRunning: TranscriptItem[];

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-context-edits-"));
  agentDir = join(root, "agent");
  stateDir = join(root, "state");
  workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  engine = await connectQuietPi({ agentDir, stateDir });
});

afterAll(async () => {
  await engine.close();
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

test("each of several prune records counts the outputs of its own pruned calls", () => {
  const header = { turn: "turn" as TurnId, at: new Date(0).toISOString() };
  const resultItem = (callId: string, outputLength: number): TranscriptItem => ({
    ...header,
    id: `result-${callId}`,
    type: "tool_result",
    callId,
    output: "x".repeat(outputLength),
    isError: false,
  });
  const precedingItems = [resultItem("a", 400), resultItem("b", 200), resultItem("c", 41), resultItem("d", 2)];
  const freedTokensOfPruning = (...callIds: string[]) => {
    const record = {
      header: { ...header, id: "prune" },
      customType: "context-prune-summary",
      content: "summary",
      details: { toolCallRefs: callIds.map((toolCallId) => ({ toolCallId })) },
    };
    const [pruned] = contextEditItems(record, precedingItems, []) as PrunedItem[];
    return pruned!.freedTokens;
  };

  expect(freedTokensOfPruning("a", "b")).toBe(149);
  expect(freedTokensOfPruning("c")).toBe(9);
  expect(freedTokensOfPruning("d")).toBe(0);
  expect(freedTokensOfPruning("a", "missing")).toBeNull();
});

test("a prune record's tag, range header and refs footer stay out of its summary but count as kept", () => {
  const header = { turn: "turn" as TurnId, at: new Date(0).toISOString() };
  const text = "Read both files.\n\n- a.ts: exports `run`";
  const content = `<context-prune-summary>\n[pruned turns 1-3]\n${text}\n\n---\n**Summarized tool refs**: \`t1\`\nUse context_tree_query.\n</context-prune-summary>`;
  const callIds = ["a"];
  const outputLength = 1000;
  const result: TranscriptItem = { ...header, id: "result-a", type: "tool_result", callId: "a", output: "x".repeat(outputLength), isError: false };
  const record = {
    header: { ...header, id: "prune" },
    customType: "context-prune-summary",
    content,
    details: { toolCallRefs: [{ toolCallId: "a" }] },
  };

  expect(contextEditItems(record, [result], [])).toEqual([
    {
      ...record.header,
      type: "context_pruned",
      callIds,
      summary: text,
      freedTokens: Math.ceil((outputLength - content.length) / 4),
      freedTokensEstimated: true,
    },
  ]);
});

test("pi-bare declares contextFold and contextPrune", async () => {
  const [piBare] = await engine.harnesses();
  expect(piBare!.capabilities.has("contextFold")).toBe(true);
  expect(piBare!.capabilities.has("contextPrune")).toBe(true);
});

test("a fold and a prune written during a turn arrive live as the stored items, an unresolved fold as none", async () => {
  session = (await engine.createSession({ agent: AGENT, harness: PI_BARE, model: MODEL, workspace })).id;
  const events = engine.events({ session })[Symbol.asyncIterator]();
  const firstTurn = await playTurn(events, fakePiPrompt("first turn", reply("a first answer")));
  const editingTurn = await playTurn(
    events,
    fakePiPrompt(
      toolCall({ name: "lookup", input: { query: "first" }, output: LOOKUP_OUTPUT }),
      toolCall({ name: "lookup", input: { query: "second" }, output: LOOKUP_OUTPUT }),
      pruneToolCalls(PRUNE_SUMMARY),
      foldContext(FOLD),
      sendCustomMessage("context-fold", "[folded nothing]", { display: false, details: UNRESOLVED_FOLD_DETAILS }),
      reply("done"),
    ),
  );
  await events.return?.();

  storedWhileRunning = (await engine.transcript(session)).items;
  const contextEditItems = storedWhileRunning.filter(isContextEditItem);
  expect(editingTurn.liveItems.filter(isContextEditItem)).toEqual(contextEditItems);
  expect(contextEditItems.map((item) => item.type)).toEqual(["context_pruned", "context_folded"]);
  const [pruned, folded] = contextEditItems as [PrunedItem, FoldedItem];

  const toolCallIds = storedWhileRunning.flatMap((item) => (item.type === "tool_call" && item.turn === editingTurn.turn ? [item.callId] : []));
  expect(toolCallIds).toHaveLength(2);
  expect(pruned).toMatchObject({ turn: editingTurn.turn, summary: PRUNE_SUMMARY, callIds: toolCallIds, freedTokensEstimated: true });
  expect(pruned.freedTokens).toBeGreaterThan(0);

  const firstUserItem = storedWhileRunning.find((item) => item.type === "user" && item.turn === firstTurn.turn);
  const lastFirstTurnItem = storedWhileRunning.findLast((item) => item.turn === firstTurn.turn);
  expect(folded).toMatchObject({
    turn: editingTurn.turn,
    summary: FOLD.summary,
    title: FOLD.title,
    from: firstUserItem!.id,
    to: lastFirstTurnItem!.id,
    freedTokens: FOLD.freedTokens,
    freedTokensEstimated: true,
  });
  expect(folded.ledger).toContain("keep the API");

  expect(contextEditItems.map((item) => item.at)).toEqual(await contextEditEntryTimes());
});

test("the stored items read the same from a new service that runs no Pi process", async () => {
  await engine.close();
  await stopService(stateDir);
  engine = await connectQuietPi({ agentDir, stateDir });

  expect((await engine.transcript(session)).items).toEqual(storedWhileRunning);
  expect(await piProcessesUnder(root)).toEqual([]);
});

/** Sends `prompt` and reads `events` until its turn ended; answers the turn and the items announced live. */
async function playTurn(events: AsyncIterator<EngineEvent>, prompt: string): Promise<{ turn: TurnId; liveItems: TranscriptItem[] }> {
  const turn = await engine.send(session, { message: [{ type: "text", text: prompt }] });
  const liveItems: TranscriptItem[] = [];
  while (true) {
    const { done, value: event } = await events.next();
    if (done) throw new Error("The events ended before the turn ended");
    if (event.type === "item.added") liveItems.push(event.item);
    if (event.type === "turn.ended" && event.turn === turn) break;
  }
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  return { turn, liveItems };
}

function isContextEditItem(item: TranscriptItem): item is FoldedItem | PrunedItem {
  return item.type === "context_folded" || item.type === "context_pruned";
}

/** The times of the session file's resolvable fold and prune entries, as ISO 8601. */
async function contextEditEntryTimes(): Promise<string[]> {
  const { stdout } = await execFileAsync("find", [join(agentDir, "sessions"), "-name", `*_${session}.jsonl`]);
  const entries = (await readFile(stdout.trim(), "utf8"))
    .split("\n")
    .filter((line) => line !== "")
    .map((line) => JSON.parse(line) as { type: string; customType?: string; content?: unknown; timestamp: string });
  const isResolvableRecord = (entry: (typeof entries)[number]) =>
    entry.type === "custom_message" &&
    (entry.customType === "context-prune-summary" || entry.customType === "context-fold") &&
    entry.content !== "[folded nothing]";
  return entries.filter(isResolvableRecord).map((entry) => new Date(entry.timestamp).toISOString());
}

/** The fake Pi processes whose argv names a path below `directory`. */
async function piProcessesUnder(directory: string): Promise<string[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", `fake-pi-native --mode.*${directory}`]).catch((error: { code?: number }) => {
    if (error.code === 1) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "");
}
