// Conformance suite: `context_pruned` and `context_folded` items of a harness declaring `contextPrune` /
// `contextFold`, live and in the transcript. A resolved fold or prune record never shows as a tool call: the turn
// holds no tool items but those it ran itself. A fold whose turns do not match the session's (a rewound session,
// whose fold times match no user item there) stays a tool call. A fold's title, ledger and freed tokens (estimated)
// read back as the scenario set them, a later fold over its range lists it under `children`, and a prune of long tool
// outputs frees tokens. Each test returns early when the subject's harness lacks its capability; the records are made
// by the subject's `foldContext` / `pruneContext` scenarios, and only the fields a scenario sets are asserted.
// Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, EngineEvent, SessionId, TranscriptItem, TurnId } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceScenarios, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

type FoldedItem = Extract<TranscriptItem, { type: "context_folded" }>;
type PrunedItem = Extract<TranscriptItem, { type: "context_pruned" }>;
type PlayedTurn = { turn: TurnId; liveItems: TranscriptItem[] };

export function registerContextEditSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: context folds and prunes`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);

    /** A new session and a player of its turns, each turn's message given as text parts. */
    async function openSession() {
      const { id: session } = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });
      const events = engine().events({ session })[Symbol.asyncIterator]();
      const play = async (...texts: string[]): Promise<PlayedTurn> => {
        const message = texts.map((text) => ({ type: "text" as const, text }));
        const turn = await engine().send(session, { message });
        const liveItems = await itemEventsUntilEnded(events, turn);
        expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
        return { turn, liveItems };
      };
      const close = async () => {
        await events.return?.();
      };
      return { session, play, close };
    }

    const transcriptOf = async (session: SessionId) => (await engine().transcript(session)).items;

    test(
      "a prune summary is one context_pruned item naming the turn's tool calls, live and stored, and no tool call",
      async () => {
        if (!harnessCapabilities().has("contextPrune")) return;
        const pruneContext = requiredScenario(subject, "pruneContext");
        const { session, play, close } = await openSession();
        try {
          const summary = "two lookups pruned";
          const { turn, liveItems } = await play(pruneContext(summary));
          const turnItems = (await transcriptOf(session)).filter((item) => item.turn === turn);

          const toolCalls = turnItems.filter((item) => item.type === "tool_call");
          expect(toolCalls).toHaveLength(2);
          expect(turnItems.filter((item) => item.type === "tool_result")).toHaveLength(2);
          const pruned = turnItems.filter((item): item is PrunedItem => item.type === "context_pruned");
          expect(pruned).toHaveLength(1);
          expect(pruned[0]).toMatchObject({ summary, callIds: toolCalls.map((call) => call.callId) });
          expect(pruned[0]!.freedTokens).toBeGreaterThan(0);
          expect(pruned[0]!.freedTokensEstimated).toBe(true);

          expect(lastLiveVersionOf(liveItems, pruned[0]!.id)).toEqual(pruned[0]!);
          expectOnlyStoredToolItems(liveItems, turnItems);
        } finally {
          await close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "two folds are context_folded items with their summaries, spanning the named turns, live and stored, and no tool call",
      async () => {
        if (!harnessCapabilities().has("contextFold")) return;
        const foldContext = requiredScenario(subject, "foldContext");
        const { session, play, close } = await openSession();
        try {
          const turns = [(await play("first turn")).turn, (await play("second turn")).turn];
          const folds = [
            { summary: "the first turn", fromTurn: 1, toTurn: 1 },
            { summary: "the second and this turn", fromTurn: 2, toTurn: 3 },
          ];
          const { turn, liveItems } = await play(...folds.map((fold) => foldContext(fold)));
          turns.push(turn);
          const stored = await transcriptOf(session);

          const folded = stored.filter((item): item is FoldedItem => item.type === "context_folded");
          expect(folded.map((item) => item.summary)).toEqual(folds.map((fold) => fold.summary));
          for (const [index, fold] of folds.entries()) {
            const fromIndex = stored.findIndex((item) => item.id === folded[index]!.from);
            const toIndex = stored.findIndex((item) => item.id === folded[index]!.to);
            expect(stored[fromIndex]).toMatchObject({ type: "user", turn: turns[fold.fromTurn - 1] });
            expect(stored[toIndex]).toMatchObject({ turn: turns[fold.toTurn - 1] });
            expect(fromIndex).toBeLessThanOrEqual(toIndex);
            expect(lastLiveVersionOf(liveItems, folded[index]!.id)).toEqual(folded[index]!);
          }

          const turnItems = stored.filter((item) => item.turn === turn);
          expectOnlyStoredToolItems(liveItems, turnItems);
          expect(turnItems.filter(isToolItem)).toEqual([]);
        } finally {
          await close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a fold's title, ledger and estimated freed tokens read back, and a later fold over its range lists it as a child, live and stored",
      async () => {
        if (!harnessCapabilities().has("contextFold")) return;
        const foldContext = requiredScenario(subject, "foldContext");
        const { session, play, close } = await openSession();
        try {
          await play("first turn");
          const firstFold = { summary: "the first turn", fromTurn: 1, toTurn: 1, title: "Setup", ledger: ["keep the API"], freedTokens: 5 };
          const { liveItems: firstLiveItems } = await play(foldContext(firstFold));
          const { liveItems: epochLiveItems } = await play(foldContext({ summary: "all turns", fromTurn: 1, toTurn: 3 }));
          const stored = await transcriptOf(session);

          const folded = stored.filter((item): item is FoldedItem => item.type === "context_folded");
          expect(folded.map((item) => item.summary)).toEqual([firstFold.summary, "all turns"]);
          const [first, epoch] = folded as [FoldedItem, FoldedItem];
          expect(first).toMatchObject({ title: "Setup", freedTokens: 5, freedTokensEstimated: true });
          expect(first.ledger).toContain("keep the API");
          expect(epoch.children).toHaveLength(1);
          expect(epoch.children![0]).toMatchObject({ from: first.from, to: first.to, summary: first.summary, title: "Setup" });
          expect(epoch.children![0]!.ledger).toContain("keep the API");

          expect(lastLiveVersionOf(firstLiveItems, first.id)).toEqual(first);
          expect(lastLiveVersionOf(epochLiveItems, epoch.id)).toEqual(epoch);
        } finally {
          await close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "in a rewound session, whose fold times match no user item, the fold record stays a tool call",
      async () => {
        const capabilities = harnessCapabilities();
        if (!capabilities.has("contextFold") || !capabilities.has("checkpoints")) return;
        const foldContext = requiredScenario(subject, "foldContext");
        const { session, play, close } = await openSession();
        try {
          await play("first turn");
          const { turn: removedTurn } = await play("second turn");
          await engine().removeTurn(session, removedTurn);
          const { turn, liveItems } = await play(foldContext({ summary: "two turns", fromTurn: 1, toTurn: 2 }));

          const stored = await transcriptOf(session);
          const turnItems = stored.filter((item) => item.turn === turn);
          expect(turnItems.filter(isToolItem).map((item) => item.type)).toEqual(["tool_call", "tool_result"]);
          expect([...liveItems, ...stored].filter((item) => item.type === "context_folded")).toEqual([]);
        } finally {
          await close();
        }
      },
      TURN_TIMEOUT_MS,
    );
  });
}

function requiredScenario<Name extends "foldContext" | "pruneContext">(
  subject: ConformanceSubject,
  name: Name,
): NonNullable<ConformanceScenarios[Name]> {
  const scenario = subject.scenarios[name];
  if (scenario === undefined) throw new Error(`${subject.name}: the harness declares the capability, so scenarios.${name} is required`);
  return scenario;
}

function isToolItem(item: TranscriptItem): boolean {
  return item.type === "tool_call" || item.type === "tool_result";
}

/** Every tool item that arrived live is one of the stored turn's own tool items. */
function expectOnlyStoredToolItems(liveItems: TranscriptItem[], storedTurnItems: TranscriptItem[]): void {
  const storedToolItemIds = new Set(storedTurnItems.filter(isToolItem).map((item) => item.id));
  const liveToolItemIds = liveItems.filter(isToolItem).map((item) => item.id);
  expect(liveToolItemIds.filter((id) => !storedToolItemIds.has(id))).toEqual([]);
}

function lastLiveVersionOf(liveItems: TranscriptItem[], id: string): TranscriptItem | undefined {
  return liveItems.findLast((item) => item.id === id);
}

/** Items of `item.added` / `item.updated` events up to the end of `turn`. */
async function itemEventsUntilEnded(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<TranscriptItem[]> {
  const items: TranscriptItem[] = [];
  for (;;) {
    const { value: event, done } = await events.next();
    if (done) throw new Error("event stream ended before the turn ended");
    if (event.type === "item.added" || event.type === "item.updated") items.push(event.item);
    if (event.type === "turn.ended" && event.turn === turn) return items;
  }
}
