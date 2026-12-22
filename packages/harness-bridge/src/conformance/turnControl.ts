// Conformance suite: `interrupt`, `send` while a turn runs, `steer` and `queue`.
// Busy turns come from `subject.scenarios.busy()` and are always interrupted before their test ends. Steer and queue
// join a slow reply instead: it ends by itself, and nothing is sent after an interrupted turn whose harness may
// not have seen it start.
// Tests of `steer` and `queue` pass at once when the subject's harness does not declare the capability: the capability suite
// covers that side.
import { describe, expect, test } from "bun:test";
import {
  EngineError,
  type AgentDefinition,
  type Capability,
  type SessionId,
  type TurnId,
  type UserContent,
} from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

function textMessage(text: string): UserContent[] {
  return [{ type: "text", text }];
}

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
          expect(error).toBeInstanceOf(EngineError);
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

    test("send and interrupt on an unknown session reject not_found", async () => {
      const unknownSession = crypto.randomUUID() as SessionId;
      // Each operation starts only when awaited: a rejection never waits unhandled behind the other one.
      for (const operation of [
        () => engine().send(unknownSession, { message: textMessage("hello") }),
        () => engine().interrupt(unknownSession),
      ]) {
        const error = await rejectionOf(operation());
        expect(error).toBeInstanceOf(EngineError);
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

/** The rejection of `operation`; fails the test when it resolves. */
async function rejectionOf(operation: Promise<unknown>): Promise<unknown> {
  return operation.then(
    (value) => {
      throw new Error(`Expected a rejection, the operation resolved with ${JSON.stringify(value)}`);
    },
    (rejection: unknown) => rejection,
  );
}
