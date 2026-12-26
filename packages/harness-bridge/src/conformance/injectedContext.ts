// Conformance suite: injecting context for a session's agent (`injectContext`, `idleContext`).
// - Runs only when the subject's harness declares `injectContext`; the `idleContext` branch only when it declares that
// - What the agent got is read where the subject has the scenario: `revealSteer` for an injection into a running turn,
//   `revealPrompt` for one that starts a turn, `revealInjectedContext` for one added to an idle session. Without it the
//   running turn is `holdSteer` (steered once its first message shows) or `busy` (interrupted at the end), and the
//   started turn is `slowReply`; the checks of the answer, the item and the events run either way
// - Each injection is followed live in scope `{ session }` up to the end of its turn; the all scope carries no items
// - An injection a turn's interrupt overtakes before the agent read it is asserted only where the harness declares
//   `idleContext` (keeping context without a turn is that capability): it starts no turn and reaches the next turn once
// - With a `key`: repeated and concurrent calls add one item; into a running turn the call answers no earlier than the
//   transcript holds the item. That it stays open while the agent reads nothing is checked with `idleContext` only
// Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, EngineEvent, InjectedContext, SessionId, TranscriptItem, TurnId } from "harness-bridge";

import {
  isAssistantItemAdded,
  readEvents,
  rejectionOf,
  transcriptWhen,
  useEngine,
  useHarnessCapabilities,
  type ConformanceSubject,
} from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const RUNNING_INJECTION: InjectedContext = {
  text: "running-injection-marker",
  summary: "Background build finished",
  outcome: "success",
  source: { kind: "process", name: "build" },
  react: false,
};
const IDLE_INJECTION: InjectedContext = {
  text: "idle-injection-marker",
  summary: "Tool server result ready",
  outcome: "warning",
  source: { kind: "toolServer", server: "jobs" },
  react: false,
};
const LATER_TEXT = "later-turn-marker";

type InjectedItem = Extract<TranscriptItem, { type: "context_injected" }>;

export function registerInjectedContextSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: injectContext`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isInjectionDeclared = () => harnessCapabilities().has("injectContext");
    const isIdleContextDeclared = () => isInjectionDeclared() && harnessCapabilities().has("idleContext");
    const hasPendingMessages = () => harnessCapabilities().has("steer") || harnessCapabilities().has("queue");

    async function newSession(): Promise<SessionId> {
      const created = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });
      return created.id;
    }

    function send(session: SessionId, text: string): Promise<TurnId> {
      return engine().send(session, { message: [{ type: "text", text }] });
    }

    /** The assistant texts of `turn` in the stored transcript. */
    async function assistantTextsOf(session: SessionId, turn: TurnId): Promise<string[]> {
      const { items } = await engine().transcript(session);
      return items.flatMap((item) => (item.turn === turn && item.type === "assistant" ? [item.text] : []));
    }

    /** No pending message holds the injection, now and in any `pending.updated` seen. */
    async function expectNeverPending(session: SessionId, seen: EngineEvent[], injection: InjectedContext) {
      if (!hasPendingMessages()) return;
      const listed = seen.flatMap((event) => (event.type === "pending.updated" ? event.pending : []));
      const pendingNow = await engine().pendingMessages(session);
      const holdsInjection = [...listed, ...pendingNow].some((message) => message.text.includes(injection.text));
      expect(holdsInjection).toBe(false);
    }

    test("an unknown session and invalid input are refused before anything is added", async () => {
      if (!isInjectionDeclared()) return;
      const unknown = await rejectionOf(engine().injectContext("unknown-session" as SessionId, IDLE_INJECTION));
      expect(unknown.code).toBe("not_found");

      const session = await newSession();
      const invalidInputs: InjectedContext[] = [
        { ...IDLE_INJECTION, react: true, text: "" },
        { ...IDLE_INJECTION, react: true, summary: "" },
        { ...IDLE_INJECTION, react: true, summary: "first\nsecond" },
        { ...IDLE_INJECTION, react: true, summary: "first\rsecond" },
        { ...IDLE_INJECTION, react: true, key: "" },
      ];
      for (const input of invalidInputs) {
        const rejection = await rejectionOf(engine().injectContext(session, input));
        expect({ summary: input.summary, text: input.text, code: rejection.code }).toEqual({
          summary: input.summary,
          text: input.text,
          code: "invalid_input",
        });
      }
      expect((await engine().transcript(session)).items).toEqual([]);
      expect((await engine().getSession(session)).status).toBe("idle");
    });

    test(
      "into a running turn it answers that turn, which goes on to its own end, with one item and no user message",
      async () => {
        if (!isInjectionDeclared()) return;
        const { revealSteer, holdSteer, busy } = subject.scenarios;
        const startText = revealSteer?.() ?? holdSteer?.() ?? busy();
        const isEndingByItself = revealSteer !== undefined || holdSteer !== undefined;
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          const turn = await send(session, startText);
          // `holdSteer` is steered once its first message shows, `busy` once its turn has started.
          if (revealSteer === undefined && holdSteer !== undefined) await events.until(isAssistantItemAdded);
          if (!isEndingByItself) await events.until((event) => isTurnStarted(event) && event.turn === turn);

          const result = await engine().injectContext(session, RUNNING_INJECTION);
          expect(result).toEqual({ into: "running", turn });
          // A `revealSteer` turn may end as soon as its agent read the injection, so the session may read idle already.
          if (revealSteer === undefined) expect((await engine().getSession(session)).status).toBe("running");
          // An engine may announce the item only once the agent read it: a `busy` turn reads it only after the stop.
          if (!isEndingByItself) await engine().interrupt(session);
          const injectedAdded = await events.until(isInjectedItemAdded);
          expect(injectedAdded.item.turn).toBe(turn);
          const turnResult = await engine().awaitTurn(turn);
          expect(turnResult.status).toBe(isEndingByItself ? "completed" : "interrupted");
          await events.until((event) => event.type === "turn.ended" && event.turn === turn);

          const items = await transcriptWhen(engine(), session, (stored) => stored.some(isInjectedItem));
          expectOneInjectedItem(items, events.seen, RUNNING_INJECTION, turn);
          expect(items.filter((item) => item.type === "user")).toHaveLength(1);
          expect(events.seen.filter(isTurnStarted).map((event) => event.turn)).toEqual([turn]);
          await expectNeverPending(session, events.seen, RUNNING_INJECTION);
          if (revealSteer !== undefined) {
            expect((await assistantTextsOf(session, turn)).join("\n")).toContain(RUNNING_INJECTION.text);
          }
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "on an idle session react true starts a turn whose first item is the injection, with no user message",
      async () => {
        if (!isInjectionDeclared()) return;
        const { revealPrompt, slowReply } = subject.scenarios;
        const injection: InjectedContext = {
          text: revealPrompt?.() ?? slowReply(),
          summary: "Consumer reminder",
          outcome: "info",
          source: { kind: "consumer", name: "scheduler" },
          react: true,
        };
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          const result = await engine().injectContext(session, injection);
          expect(result.into).toBe("started");
          const turn = (result as Extract<typeof result, { into: "started" }>).turn;
          expect((await engine().awaitTurn(turn)).status).toBe("completed");
          await events.until((event) => event.type === "turn.ended" && event.turn === turn);

          const items = await transcriptWhen(engine(), session, (stored) => stored.some(isInjectedItem));
          expect(items.filter((item) => item.turn === turn)[0]?.type).toBe("context_injected");
          expectOneInjectedItem(items, events.seen, injection, turn);
          expect(items.filter((item) => item.type === "user")).toEqual([]);
          expect(events.seen.filter(isTurnStarted).map((event) => event.turn)).toEqual([turn]);
          await expectNeverPending(session, events.seen, injection);
          if (revealPrompt !== undefined) {
            expect((await assistantTextsOf(session, turn)).join("\n")).toContain(injection.text);
          }
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test("on an idle session react false is refused with unsupported / idleContext and adds nothing", async () => {
      if (!isInjectionDeclared() || isIdleContextDeclared()) return;
      const session = await newSession();
      const rejection = await rejectionOf(engine().injectContext(session, IDLE_INJECTION));
      expect({ code: rejection.code, capability: rejection.capability }).toEqual({
        code: "unsupported",
        capability: "idleContext",
      });
      expect((await engine().transcript(session)).items).toEqual([]);
      expect((await engine().getSession(session)).status).toBe("idle");
    });

    test(
      "on an idle session react false adds the item without a turn; the agent holds it at its next turn",
      async () => {
        if (!isIdleContextDeclared()) return;
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          expect(await engine().injectContext(session, IDLE_INJECTION)).toEqual({ into: "idle" });
          const added = await events.until(isInjectedItemAdded);
          expect((await engine().getSession(session)).status).toBe("idle");

          const reveal = subject.scenarios.revealInjectedContext;
          const laterTurn = await send(session, reveal?.() ?? LATER_TEXT);
          expect((await engine().awaitTurn(laterTurn)).status).toBe("completed");
          await events.until((event) => event.type === "turn.ended" && event.turn === laterTurn);

          const items = await transcriptWhen(engine(), session, (stored) => stored.some(isInjectedItem));
          expectOneInjectedItem(items, events.seen, IDLE_INJECTION, added.item.turn);
          const startedTurns = events.seen.filter(isTurnStarted).map((event) => event.turn);
          expect(startedTurns).toEqual([laterTurn]);
          expect(startedTurns).not.toContain(added.item.turn);
          expect(items.filter((item) => item.type === "user")).toHaveLength(1);
          await expectNeverPending(session, events.seen, IDLE_INJECTION);
          if (reveal !== undefined) {
            const [revealed] = await assistantTextsOf(session, laterTurn);
            const heldTexts = JSON.parse(revealed ?? "[]") as string[];
            expect(heldTexts.some((held) => held.includes(IDLE_INJECTION.text))).toBe(true);
          }
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );
    test(
      "an injection an interrupt overtakes starts no turn and reaches the agent with the next turn once",
      async () => {
        if (!isIdleContextDeclared()) return;
        // `react: true`: even so no turn starts right after the stop.
        const injection: InjectedContext = { ...RUNNING_INJECTION, react: true };
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          const turn = await send(session, subject.scenarios.busy());
          await events.until((event) => isTurnStarted(event) && event.turn === turn);
          expect(await engine().injectContext(session, injection)).toEqual({ into: "running", turn });

          await engine().interrupt(session);
          expect((await engine().awaitTurn(turn)).status).toBe("interrupted");
          await events.until(isInjectedItemAdded);
          expect((await engine().getSession(session)).status).toBe("idle");

          const reveal = subject.scenarios.revealInjectedContext;
          const laterTurn = await send(session, reveal?.() ?? LATER_TEXT);
          expect((await engine().awaitTurn(laterTurn)).status).toBe("completed");
          await events.until((event) => event.type === "turn.ended" && event.turn === laterTurn);

          const items = await transcriptWhen(engine(), session, (stored) => stored.some(isInjectedItem));
          expectOneInjectedItem(items, events.seen, injection, turn);
          expect(events.seen.filter(isTurnStarted).map((event) => event.turn)).toEqual([turn, laterTurn]);
          await expectNeverPending(session, events.seen, injection);
          if (reveal !== undefined) {
            const [revealed] = await assistantTextsOf(session, laterTurn);
            const heldTexts = JSON.parse(revealed ?? "[]") as string[];
            expect(heldTexts.filter((held) => held.includes(injection.text))).toHaveLength(1);
          }
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "with a key, concurrent and repeated calls start one turn with one item, the later one answers held",
      async () => {
        if (!isInjectionDeclared()) return;
        const { revealPrompt, slowReply } = subject.scenarios;
        const text = revealPrompt?.() ?? slowReply();
        const injection: InjectedContext = { ...IDLE_INJECTION, text, react: true, key: "started-once" };
        const session = await newSession();
        const events = readEvents(engine().events({ session }));
        try {
          const results = await Promise.all([
            engine().injectContext(session, injection),
            engine().injectContext(session, injection),
          ]);
          const turn = results.flatMap((result) => (result.into === "started" ? [result.turn] : []))[0]!;
          for (const result of results) expect([{ into: "started", turn }, { into: "held" }]).toContainEqual(result);
          expect((await engine().awaitTurn(turn)).status).toBe("completed");
          await events.until((event) => event.type === "turn.ended" && event.turn === turn);

          expect(await engine().injectContext(session, injection)).toEqual({ into: "held" });
          const { items } = await engine().transcript(session);
          expectOneInjectedItem(items, events.seen, injection, turn);
          expect(events.seen.filter(isTurnStarted).map((event) => event.turn)).toEqual([turn]);
          expect((await engine().getSession(session)).status).toBe("idle");
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "with a key, a call into a running turn answers once the conversation holds the injection",
      async () => {
        if (!isInjectionDeclared()) return;
        const startText = subject.scenarios.revealSteer?.() ?? subject.scenarios.holdSteer?.();
        if (startText === undefined) return;
        const injection: InjectedContext = { ...RUNNING_INJECTION, key: "read-in-turn" };
        const session = await newSession();
        const turn = await send(session, startText);

        expect(await engine().injectContext(session, injection)).toEqual({ into: "running", turn });
        expect((await engine().transcript(session)).items.filter(isInjectedItem)).toMatchObject([{ ...injection, turn }]);
        expect(await engine().injectContext(session, injection)).toEqual({ into: "held" });
        await engine().awaitTurn(turn);
        expect((await engine().transcript(session)).items.filter(isInjectedItem)).toHaveLength(1);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "with a key, a call into a turn that reads nothing stays open until an interrupt leaves it in the conversation",
      async () => {
        if (!isIdleContextDeclared()) return;
        const injection: InjectedContext = { ...RUNNING_INJECTION, react: true, key: "kept-by-interrupt" };
        const session = await newSession();
        const turn = await send(session, subject.scenarios.busy());
        let isAnswered = false;
        const injected = engine().injectContext(session, injection).finally(() => (isAnswered = true));
        // Answered as soon as the harness took it, where the keyed call before it goes on waiting.
        expect(await engine().injectContext(session, RUNNING_INJECTION)).toEqual({ into: "running", turn });
        expect(isAnswered).toBe(false);

        await engine().interrupt(session);
        await injected;
        const { items } = await engine().transcript(session);
        expect(items.filter(isInjectedItem).filter((item) => item.key === injection.key)).toHaveLength(1);
        expect(await engine().injectContext(session, injection)).toEqual({ into: "held" });
        expect((await engine().getSession(session)).status).toBe("idle");
      },
      TURN_TIMEOUT_MS,
    );

    test("without a key, equal injections are each added", async () => {
      if (!isIdleContextDeclared()) return;
      const session = await newSession();
      for (let call = 0; call < 2; call++) {
        expect(await engine().injectContext(session, IDLE_INJECTION)).toEqual({ into: "idle" });
      }
      const injected = (await engine().transcript(session)).items.filter(isInjectedItem);
      expect(injected).toHaveLength(2);
      expect(injected.every((item) => !("key" in item))).toBe(true);
    });
  });
}

/** Exactly one `context_injected` item, stored and announced live once as `item.added`, carrying `injection` in `turn`. */
function expectOneInjectedItem(
  storedItems: TranscriptItem[],
  seen: EngineEvent[],
  injection: InjectedContext,
  turn: TurnId,
): void {
  const stored = storedItems.filter(isInjectedItem);
  expect(stored).toHaveLength(1);
  expect(stored[0]).toMatchObject({ ...injection, turn });

  const liveAdded = seen.filter(isInjectedItemAdded);
  expect(liveAdded).toHaveLength(1);
  expect(liveAdded[0]!.item).toMatchObject({ ...injection, id: stored[0]!.id, turn });
  const isUserItemEvent = (event: EngineEvent) =>
    (event.type === "item.added" || event.type === "item.updated") &&
    event.item.type === "user" &&
    event.item.content.some((part) => part.type === "text" && part.text.includes(injection.text));
  expect(seen.some(isUserItemEvent)).toBe(false);
}

function isInjectedItem(item: TranscriptItem): item is InjectedItem {
  return item.type === "context_injected";
}

type InjectedItemAdded = EngineEvent & { type: "item.added"; item: InjectedItem };

function isInjectedItemAdded(event: EngineEvent): event is InjectedItemAdded {
  return event.type === "item.added" && isInjectedItem(event.item);
}

function isTurnStarted(event: EngineEvent): event is Extract<EngineEvent, { type: "turn.started" }> {
  return event.type === "turn.started";
}
