// Tests how context folds and prunes show as transcript items, live and read from the session file.
import { expect, test } from "bun:test";
import { readFile } from "node:fs/promises";

import type { EngineEvent, SessionId, TranscriptItem, TurnId } from "harness-bridge";

import { EMPTY_AGENT, eventsUntil, isEndOf } from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import { contextEditItems } from "../../src/pi/contextEdits";
import { parseSessionFile } from "../../src/pi/sessionFile";
import {
  fakePiPrompt,
  foldContext,
  pruneToolCalls,
  reply,
  sendCustomMessage,
  toolCall,
} from "../support/fakePi";
import { connectQuietPi, usePi } from "../support/quietService";
import { createFakeSession, findSessionFile, pidsMatching, sendText } from "../support/piSessions";

const LOOKUP_OUTPUT = `found:\n${"a line the lookup matched\n".repeat(20)}`;
const PRUNE_SUMMARY = "two lookups pruned";
const FOLD = { summary: "the first turn", fromTurn: 1, toTurn: 1, title: "Setup", ledger: ["keep the API"], freedTokens: 5 };
const UNRESOLVED_FOLD_DETAILS = { folds: [{ summary: "no such turn", fromTurn: 7, toTurn: 7 }] };

type FoldedItem = Extract<TranscriptItem, { type: "context_folded" }>;
type PrunedItem = Extract<TranscriptItem, { type: "context_pruned" }>;

const home = usePi();
let session: SessionId;
let storedWhileRunning: TranscriptItem[];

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

test("a fold and a prune written during a turn arrive live as the stored items, an unresolved fold as none", async () => {
  session = await createFakeSession(home.engine, { agent: EMPTY_AGENT, workspace: home.workspace });
  const events = home.engine.events({ session })[Symbol.asyncIterator]();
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

  storedWhileRunning = (await home.engine.transcript(session)).items;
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
  await home.engine.close();
  await stopService(home.stateDir);
  home.engine = await connectQuietPi(home);

  expect((await home.engine.transcript(session)).items).toEqual(storedWhileRunning);
  expect(await pidsMatching(`fake-pi-native --mode.*${home.root}`)).toEqual([]);
});

async function playTurn(events: AsyncIterator<EngineEvent>, prompt: string): Promise<{ turn: TurnId; liveItems: TranscriptItem[] }> {
  const turn = await sendText(home.engine, session, prompt);
  const seen = await eventsUntil(events, isEndOf(turn));
  const liveItems = seen.flatMap((event) => (event.type === "item.added" ? [event.item] : []));
  expect(await home.engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  return { turn, liveItems };
}

function isContextEditItem(item: TranscriptItem): item is FoldedItem | PrunedItem {
  return item.type === "context_folded" || item.type === "context_pruned";
}

async function contextEditEntryTimes(): Promise<string[]> {
  const { entries } = parseSessionFile(await readFile(await findSessionFile(home.agentDir, session)));
  const resolvableRecords = entries.filter(
    (entry) =>
      entry.type === "custom_message" &&
      (entry.customType === "context-prune-summary" || entry.customType === "context-fold") &&
      entry.content !== "[folded nothing]",
  );
  return resolvableRecords.map((entry) => new Date(entry.timestamp).toISOString());
}
