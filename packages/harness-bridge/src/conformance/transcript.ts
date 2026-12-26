// Conformance suite: `transcript` reads a session's items oldest first with their turns, tool calls paired with their
// results, and pages that together yield every item once, also after skipped ones; an unknown session rejects
// `not_found`.
// Items the suite does not name (e.g. `native`) may sit between the ones it checks.
import { beforeAll, describe, expect, test } from "bun:test";
import { EngineError, type AgentDefinition, type SessionId, type TranscriptItem, type TurnId } from "harness-bridge";

import { rejectionOf, useEngine, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const SESSION_SETUP_TIMEOUT_MS = 4 * TURN_TIMEOUT_MS;
const PAGE_LIMIT = 2;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const CHECKED_TYPES: ReadonlySet<TranscriptItem["type"]> = new Set([
  "user",
  "assistant",
  "reasoning",
  "tool_call",
  "tool_result",
]);

type ToolCallItem = Extract<TranscriptItem, { type: "tool_call" }>;
type ToolResultItem = Extract<TranscriptItem, { type: "tool_result" }>;

export function registerTranscriptSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: transcript`, () => {
    const engine = useEngine(subject);

    async function createSession(): Promise<SessionId> {
      const workspace = await subject.workspace();
      const session = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace,
      });
      return session.id;
    }

    async function playTurn(session: SessionId, text: string): Promise<TurnId> {
      const turn = await engine().send(session, { message: [{ type: "text", text }] });
      expect((await engine().awaitTurn(turn)).status).toBe("completed");
      return turn;
    }

    async function checkedItemsOf(session: SessionId): Promise<TranscriptItem[]> {
      const { items, nextCursor } = await engine().transcript(session);
      expect(nextCursor).toBeNull();
      return items.filter((item) => CHECKED_TYPES.has(item.type));
    }

    // One session plays text, reasoning and a successful tool call; the failing tool call gets a session of its own,
    // so each session's tool items belong to one call only.
    let session: SessionId;
    let turns: { text: TurnId; reasoning: TurnId; toolCall: TurnId };
    let failingSession: SessionId;
    let failingTurn: TurnId;

    beforeAll(async () => {
      session = await createSession();
      turns = {
        text: await playTurn(session, "hello"),
        reasoning: await playTurn(session, subject.scenarios.reasoning()),
        toolCall: await playTurn(session, subject.scenarios.toolCall()),
      };
      failingSession = await createSession();
      failingTurn = await playTurn(failingSession, subject.scenarios.toolCall({ fails: true }));
    }, SESSION_SETUP_TIMEOUT_MS);

    test("items come oldest first, each turn opening with the user's message", async () => {
      const items = await checkedItemsOf(session);
      const turnOrder = [turns.text, turns.reasoning, turns.toolCall];
      const turnIndexes = items.map((item) => turnOrder.indexOf(item.turn));
      expect(turnIndexes).not.toContain(-1);
      expect(turnIndexes).toEqual(turnIndexes.toSorted((first, second) => first - second));

      for (const turn of turnOrder) {
        const types = items.filter((item) => item.turn === turn).map((item) => item.type);
        expect(types[0]).toBe("user");
      }
      const textTypes = items.filter((item) => item.turn === turns.text).map((item) => item.type);
      expect(textTypes).toContain("assistant");
      const reasoningTypes = items.filter((item) => item.turn === turns.reasoning).map((item) => item.type);
      expect(reasoningTypes.indexOf("reasoning")).toBeGreaterThan(0);
      expect(reasoningTypes.indexOf("assistant")).toBeGreaterThan(reasoningTypes.indexOf("reasoning"));
    });

    test("the user's message is in the transcript as sent", async () => {
      const items = await checkedItemsOf(session);
      const firstUserItem = items.find((item) => item.turn === turns.text);
      expect(firstUserItem).toMatchObject({ type: "user", content: [{ type: "text", text: "hello" }] });
    });

    test("a tool call is followed by its result with the same callId, isError telling the outcome", async () => {
      const succeeded = toolItemsOf(await checkedItemsOf(session), turns.toolCall);
      expect(succeeded.result.isError).toBe(false);
      const failed = toolItemsOf(await checkedItemsOf(failingSession), failingTurn);
      expect(failed.result.isError).toBe(true);
    });

    test("every item carries an id unique in the session, the same on every read, and an ISO timestamp", async () => {
      const first = await engine().transcript(session);
      const second = await engine().transcript(session);
      const ids = first.items.map((item) => item.id);
      expect(new Set(ids).size).toBe(ids.length);
      expect(second.items.map((item) => item.id)).toEqual(ids);
      for (const item of first.items) expect(new Date(item.at).toISOString()).toBe(item.at);
    });

    test("paging with limit and cursor yields every item once, in the same order", async () => {
      const whole = await engine().transcript(session);
      const paged: TranscriptItem[] = [];
      let page = await engine().transcript(session, { limit: PAGE_LIMIT });
      while (true) {
        expect(page.items.length).toBeLessThanOrEqual(PAGE_LIMIT);
        paged.push(...page.items);
        if (page.nextCursor === null) break;
        page = await engine().transcript(session, { cursor: page.nextCursor, limit: PAGE_LIMIT });
      }
      expect(paged).toEqual(whole.items);
    });

    test("skip leaves out the first items, a cursor goes on from there, and the two together reject invalid_input", async () => {
      const { items } = await engine().transcript(session);
      const first = await engine().transcript(session, { skip: 1, limit: PAGE_LIMIT });
      const rest = await engine().transcript(session, { cursor: first.nextCursor! });
      expect([...first.items, ...rest.items]).toEqual(items.slice(1));
      expect(await engine().transcript(session, { skip: 0 })).toEqual({ items, nextCursor: null });
      expect(await engine().transcript(session, { skip: items.length + 1 })).toEqual({ items: [], nextCursor: null });
      for (const options of [{ skip: -1 }, { skip: 1, cursor: first.nextCursor! }]) {
        expect(await rejectionOf(engine().transcript(session, options))).toMatchObject({ code: "invalid_input" });
      }
    });

    test("an unknown session rejects not_found", async () => {
      const unknownSession = `unknown-${crypto.randomUUID()}` as SessionId;
      const error = await engine()
        .transcript(unknownSession)
        .then(
          () => undefined,
          (rejection: unknown) => rejection,
        );
      expect(error).toBeInstanceOf(EngineError);
      expect((error as EngineError).code).toBe("not_found");
    });
  });
}

/** The turn's one tool call and the result after it, checked to pair up. */
function toolItemsOf(items: TranscriptItem[], turn: TurnId): { call: ToolCallItem; result: ToolResultItem } {
  const turnItems = items.filter((item) => item.turn === turn);
  const calls = turnItems.filter((item): item is ToolCallItem => item.type === "tool_call");
  const results = turnItems.filter((item): item is ToolResultItem => item.type === "tool_result");
  expect(calls).toHaveLength(1);
  expect(results).toHaveLength(1);
  const [call, result] = [calls[0], results[0]];
  expect(result.callId).toBe(call.callId);
  expect(turnItems.indexOf(result)).toBeGreaterThan(turnItems.indexOf(call));
  return { call, result };
}
