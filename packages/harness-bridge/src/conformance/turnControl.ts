// Conformance suite: `interrupt`, `send` while a turn runs, `steer` and `queue`, and `sendOnce` with `sentTurn`.
// Busy turns come from `subject.scenarios.busy()` and are always interrupted before their test ends. Steer and queue
// join a slow reply instead: it ends by itself, and nothing is sent after an interrupted turn whose harness may
// not have seen it start.
// Tests of `steer` and `queue` pass at once when the subject's harness does not declare the capability: the capability suite
// covers that side.
import { describe, expect, test } from "bun:test";
import type { AgentDefinition, Capability, Engine, SessionId, TurnId, UserContent } from "harness-bridge";

import { rejectionOf, textMessage, transcriptOf, useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const KEY = "message-1";
const IMAGE: UserContent = { type: "image", mimeType: "image/png", data: new Uint8Array([1, 2, 3]) };
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

export function registerTurnControlSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: turn control`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);

    async function newSession(): Promise<SessionId> {
      const workspace = await subject.workspace();
      const created = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace,
      });
      return created.id;
    }

    async function startBusyTurn(session: SessionId): Promise<TurnId> {
      return engine().send(session, { message: textMessage(subject.scenarios.busy()) });
    }

    async function startSlowTurn(session: SessionId): Promise<TurnId> {
      return engine().send(session, { message: textMessage(subject.scenarios.slowReply()) });
    }

    function isDeclared(capability: Capability): boolean {
      return harnessCapabilities().has(capability);
    }

    test(
      "interrupt ends a busy turn as interrupted, leaves the session idle and is idempotent",
      async () => {
        const session = await newSession();
        await engine().interrupt(session);

        const busyTurn = await startBusyTurn(session);
        await engine().interrupt(session);
        expect(await engine().awaitTurn(busyTurn)).toEqual({ status: "interrupted" });
        expect((await engine().getSession(session)).status).toBe("idle");

        await engine().interrupt(session);
        expect((await engine().getSession(session)).status).toBe("idle");
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "send while a turn runs rejects conflict",
      async () => {
        const session = await newSession();
        const busyTurn = await startBusyTurn(session);
        try {
          const error = await rejectionOf(engine().send(session, { message: textMessage("hello") }));
          expect(error).toMatchObject({ code: "conflict" });
        } finally {
          await engine().interrupt(session);
        }
        expect(await engine().awaitTurn(busyTurn)).toEqual({ status: "interrupted" });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "steer answers the running turn's id, that turn completes and its transcript holds the steer text",
      async () => {
        if (!isDeclared("steer")) return;
        const session = await newSession();
        const runningTurn = await startSlowTurn(session);
        const steerText = "Steered in while the turn runs.";
        const steeredTurn = await engine().send(session, { message: textMessage(steerText), delivery: "steer" });
        expect(steeredTurn).toBe(runningTurn);
        expect((await engine().awaitTurn(runningTurn)).status).toBe("completed");

        const items = (await engine().transcript(session)).items;
        const steerItems = items.filter(
          (item) =>
            item.type === "user" &&
            item.content.some((part) => part.type === "text" && part.text.includes(steerText)),
        );
        expect(steerItems.map((item) => item.turn)).toEqual([runningTurn]);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a queued message runs after the running turn as a turn of its own",
      async () => {
        if (!isDeclared("queue")) return;
        const session = await newSession();
        const runningTurn = await startSlowTurn(session);
        const queuedTurn = await engine().send(session, { message: textMessage("hello"), delivery: "queue" });
        expect(queuedTurn).not.toBe(runningTurn);
        expect((await engine().awaitTurn(runningTurn)).status).toBe("completed");
        expect((await engine().awaitTurn(queuedTurn)).status).toBe("completed");
        expect((await engine().getSession(session)).status).toBe("idle");
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a turn queued behind a failing turn ends, and the session takes a plain send afterwards",
      async () => {
        if (!isDeclared("queue")) return;
        const session = await newSession();
        const runningTurn = await startSlowTurn(session);
        const failingTurn = await engine().send(session, { message: textMessage(subject.scenarios.fail()), delivery: "queue" });
        const turnBehindFailure = await engine().send(session, { message: textMessage("hello"), delivery: "queue" });
        expect((await engine().awaitTurn(runningTurn)).status).toBe("completed");
        expect((await engine().awaitTurn(failingTurn)).status).toBe("failed");

        await engine().awaitTurn(turnBehindFailure);
        expect((await engine().getSession(session)).status).not.toBe("running");

        const laterTurn = await engine().send(session, { message: textMessage("hello again") });
        expect((await engine().awaitTurn(laterTurn)).status).toBe("completed");
      },
      TURN_TIMEOUT_MS,
    );

    /** The turns of the session's user items, one per item. */
    async function userTurns(reader: Engine, session: SessionId): Promise<TurnId[]> {
      return (await transcriptOf(reader, session)).filter((item) => item.type === "user").map((item) => item.turn);
    }

    test(
      "sendOnce repeated after its turn ended adds nothing and answers that turn",
      async () => {
        const session = await newSession();
        const { turn, isRepeat } = await engine().sendOnce(session, { message: textMessage("hello"), key: KEY });
        expect(isRepeat).toBe(false);
        expect((await engine().awaitTurn(turn)).status).toBe("completed");

        const repeat = await engine().sendOnce(session, { message: textMessage("other words"), key: KEY });
        expect(repeat).toEqual({ turn, isRepeat: true });
        expect((await engine().getSession(session)).status).toBe("idle");
        expect(await userTurns(engine(), session)).toEqual([turn]);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "sendOnce repeated while its turn runs answers that turn, another key rejects conflict",
      async () => {
        const session = await newSession();
        const message = textMessage(subject.scenarios.busy());
        const { turn } = await engine().sendOnce(session, { message, key: KEY });
        try {
          expect(await engine().sendOnce(session, { message, key: KEY })).toEqual({ turn, isRepeat: true });
          const error = await rejectionOf(engine().sendOnce(session, { message, key: "message-2" }));
          expect(error).toMatchObject({ code: "conflict" });
        } finally {
          await engine().interrupt(session);
        }
        expect(await userTurns(engine(), session)).toEqual([turn]);
        expect(await engine().sentTurn(session, "message-2")).toBeNull();
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "sendOnce repeated on an engine started anew adds nothing and answers the first turn",
      async () => {
        const session = await newSession();
        const input = { message: textMessage("hello"), key: KEY };
        const { turn } = await engine().sendOnce(session, input);
        await engine().awaitTurn(turn);

        await subject.stopEngine();
        const restarted = await subject.connect();
        try {
          expect(await restarted.sendOnce(session, input)).toEqual({ turn, isRepeat: true });
          expect(await userTurns(restarted, session)).toEqual([turn]);
        } finally {
          await restarted.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "sendOnce of the same text with two keys starts two turns",
      async () => {
        const session = await newSession();
        const first = await engine().sendOnce(session, { message: textMessage("hello"), key: KEY });
        await engine().awaitTurn(first.turn);
        const second = await engine().sendOnce(session, { message: textMessage("hello"), key: "message-2" });
        await engine().awaitTurn(second.turn);

        expect(second.isRepeat).toBe(false);
        expect(await userTurns(engine(), session)).toEqual([first.turn, second.turn]);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "sendOnce recognises a message of images only",
      async () => {
        if (!isDeclared("images")) return;
        const session = await newSession();
        const { turn } = await engine().sendOnce(session, { message: [IMAGE], key: KEY });
        await engine().awaitTurn(turn);

        expect(await engine().sendOnce(session, { message: [IMAGE], key: KEY })).toEqual({ turn, isRepeat: true });
        expect(await userTurns(engine(), session)).toEqual([turn]);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "sentTurn answers null before the first sendOnce with the key and its turn after it",
      async () => {
        const session = await newSession();
        expect(await engine().sentTurn(session, KEY)).toBeNull();
        const { turn } = await engine().sendOnce(session, { message: textMessage("hello"), key: KEY });
        expect(await engine().sentTurn(session, KEY)).toBe(turn);
        expect(await engine().sentTurn(session, "message-2")).toBeNull();
        await engine().awaitTurn(turn);
      },
      TURN_TIMEOUT_MS,
    );

    test("sendOnce and sentTurn reject an empty key invalid_input and an unknown session not_found", async () => {
      const session = await newSession();
      const unknownSession = crypto.randomUUID() as SessionId;
      const message = textMessage("hello");
      for (const [operation, code] of [
        [() => engine().sendOnce(session, { message, key: "" }), "invalid_input"],
        [() => engine().sentTurn(session, ""), "invalid_input"],
        [() => engine().sendOnce(unknownSession, { message, key: KEY }), "not_found"],
        [() => engine().sentTurn(unknownSession, KEY), "not_found"],
      ] as const) {
        expect(await rejectionOf(operation())).toMatchObject({ code });
      }
    });

    test("send and interrupt on an unknown session reject not_found", async () => {
      const unknownSession = crypto.randomUUID() as SessionId;
      // Each operation starts only when awaited: a rejection never waits unhandled behind the other one.
      for (const operation of [
        () => engine().send(unknownSession, { message: textMessage("hello") }),
        () => engine().interrupt(unknownSession),
      ]) {
        const error = await rejectionOf(operation());
        expect(error).toMatchObject({ code: "not_found" });
      }
    });

    for (const delivery of ["steer", "queue"] as const) {
      test(
        `${delivery} on an idle session starts a turn of its own, as send does`,
        async () => {
          if (!isDeclared(delivery)) return;
          const session = await newSession();
          const firstTurn = await engine().send(session, { message: textMessage("hello"), delivery });
          expect((await engine().awaitTurn(firstTurn)).status).toBe("completed");

          const secondTurn = await engine().send(session, { message: textMessage("hello again"), delivery });
          expect(secondTurn).not.toBe(firstTurn);
          expect((await engine().awaitTurn(secondTurn)).status).toBe("completed");
          expect((await engine().getSession(session)).status).toBe("idle");
        },
        TURN_TIMEOUT_MS,
      );
    }
  });
}
