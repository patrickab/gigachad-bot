// Conformance suite: the step hook (`RunHooks.afterStep`) on a harness with the capability `stepHooks`;
// `capabilities.ts` checks the refusal without it. Each turn here is one step (the `toolCall` scenario). A held step is
// always released or interrupted before its test ends. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";

import type {
  Engine,
  ModelRequest,
  RunHooks,
  RunStep,
  SessionId,
  StepDecision,
  TranscriptItem,
  TurnId,
  TurnResult,
} from "harness-bridge";

import {
  pause,
  rejectionOf,
  textMessage,
  transcriptOf,
  useEngine,
  useHarnessCapabilities,
  type ConformanceSubject,
} from "./subject";

const TURN_TIMEOUT_MS = 60_000;
/** How long a held step is watched to keep its turn running. */
const HELD_WATCH_MS = 1_500;
const STEP_MESSAGE_TEXT = "noted after the step";

/** A hook that records each step and leaves its decision to the test. */
function heldStepHook() {
  const steps: RunStep[] = [];
  const firstStep = Promise.withResolvers<RunStep>();
  const decision = Promise.withResolvers<StepDecision>();
  const afterStep = (step: RunStep) => {
    steps.push(step);
    firstStep.resolve(step);
    return decision.promise;
  };
  return { steps, firstStep: firstStep.promise, decide: decision.resolve, hooks: { afterStep } };
}

export function registerStepHookSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: step hooks`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);

    async function newSession(hooks?: RunHooks, connection: Engine = engine()): Promise<SessionId> {
      const created = await connection.createSession({
        agent: { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] },
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
        hooks,
      });
      return created.id;
    }

    function send(session: SessionId, text: string): Promise<TurnId> {
      return engine().send(session, { message: textMessage(text) });
    }

    /** The result of a one-step turn of `session`. */
    async function toolTurnResult(session: SessionId): Promise<TurnResult> {
      return engine().awaitTurn(await send(session, subject.scenarios.toolCall()));
    }

    function hasToolResult(items: TranscriptItem[], callId: string): boolean {
      return items.some((item) => item.type === "tool_result" && item.callId === callId);
    }

    test("attachHooks with afterStep on a session created without it fails invalid_input", async () => {
      if (!harnessCapabilities().has("stepHooks")) return;
      const session = await newSession();

      const hooks = { afterStep: () => ({ action: "continue" as const }) };
      expect(await rejectionOf(engine().attachHooks(session, hooks))).toMatchObject({ code: "invalid_input" });
    });

    test(
      "the next request waits for the decision, and a message reaches the agent in the running turn",
      async () => {
        if (!harnessCapabilities().has("stepHooks")) return;
        const held = heldStepHook();
        const session = await newSession(held.hooks);

        const turn = await send(session, subject.scenarios.toolCall());
        const step = await held.firstStep;
        await pause(HELD_WATCH_MS);
        expect((await engine().getSession(session)).status).toBe("running");

        held.decide({ action: "continue", message: subject.scenarios.reply(STEP_MESSAGE_TEXT) });
        expect((await engine().awaitTurn(turn)).status).toBe("completed");

        const items = await transcriptOf(engine(), session);
        const [call] = step.calls;
        expect(step).toMatchObject({ session, turn, calls: [{ isError: false }] });
        expect(step.run.outputTokens).toBeGreaterThan(0);
        expect(items).toContainEqual(expect.objectContaining({ type: "tool_call", callId: call!.callId, name: call!.name }));
        const userItems = items.filter((item) => item.type === "user" && item.turn === turn);
        expect(JSON.stringify(userItems)).toContain(STEP_MESSAGE_TEXT);
        expect(held.steps).toHaveLength(1);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "stop ends the turn as completed, keeps the step's results and the next send goes on",
      async () => {
        if (!harnessCapabilities().has("stepHooks")) return;
        const steps: RunStep[] = [];
        const afterStep = (step: RunStep): StepDecision => {
          steps.push(step);
          return { action: "stop" };
        };
        const session = await newSession({ afterStep });

        const result = await toolTurnResult(session);
        expect(result).toEqual({ status: "completed", usage: steps[0]!.run });
        expect(hasToolResult(await transcriptOf(engine(), session), steps[0]!.calls[0]!.callId)).toBe(true);

        const next = await send(session, subject.scenarios.reply("going on"));
        expect((await engine().awaitTurn(next)).status).toBe("completed");
        expect(JSON.stringify(await transcriptOf(engine(), session))).toContain("going on");
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "the stopped turn counts one model request, live and read again",
      async () => {
        const isSupported = harnessCapabilities().has("stepHooks") && harnessCapabilities().has("modelRequests");
        if (!isSupported) return;
        const session = await newSession({ afterStep: () => ({ action: "stop" }) });
        const events = engine().events({ session })[Symbol.asyncIterator]();

        const turn = await send(session, subject.scenarios.toolCall());
        const announced: ModelRequest[] = [];
        for (;;) {
          const { value: event, done } = await events.next();
          if (done) throw new Error("The events ended before the turn");
          if (event.type === "model.request") announced.push(event.request);
          if (event.type === "turn.ended" && event.turn === turn) break;
        }
        await events.return?.();

        expect(announced).toHaveLength(1);
        expect((await engine().modelRequests(session)).items).toEqual(announced);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "messages pending at a stop are handled as at any run end",
      async () => {
        const capabilities = ["stepHooks", "steer", "queue"] as const;
        if (!capabilities.every((capability) => harnessCapabilities().has(capability))) return;
        const held = heldStepHook();
        const session = await newSession(held.hooks);
        const stopped = await send(session, subject.scenarios.toolCall());
        await held.firstStep;
        const sendPending = (text: string, delivery: "steer" | "queue") =>
          engine().send(session, { message: textMessage(subject.scenarios.reply(text)), delivery });
        await sendPending("steered at the stop", "steer");
        const followUp = await sendPending("queued at the stop", "queue");

        held.decide({ action: "stop" });
        expect((await engine().awaitTurn(stopped)).status).toBe("completed");
        expect((await engine().awaitTurn(followUp)).status).toBe("completed");

        const items = await transcriptOf(engine(), session);
        const laterUserItems = items.filter((item) => item.type === "user" && item.turn !== stopped);
        expect(laterUserItems.map((item) => JSON.stringify(item))).toEqual([
          expect.stringContaining("steered at the stop"),
          expect.stringContaining("queued at the stop"),
        ]);
        expect(await engine().pendingMessages(session)).toEqual([]);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "stop on a turn with an output schema fails it output_missing",
      async () => {
        const isSupported = harnessCapabilities().has("stepHooks") && harnessCapabilities().has("structuredOutput");
        if (!isSupported) return;
        const session = await newSession({ afterStep: () => ({ action: "stop" }) });

        const turn = await engine().send(session, {
          message: textMessage(subject.scenarios.toolCall()),
          outputSchema: { type: "object" },
        });
        expect(await engine().awaitTurn(turn)).toMatchObject({ status: "failed", reason: "output_missing" });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a throwing hook continues the turn",
      async () => {
        if (!harnessCapabilities().has("stepHooks")) return;
        let stepCount = 0;
        const afterStep = (): StepDecision => {
          stepCount += 1;
          throw new Error("afterStep fails");
        };
        const session = await newSession({ afterStep });

        expect((await toolTurnResult(session)).status).toBe("completed");
        expect(stepCount).toBe(1);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "an interrupt while a step waits ends the turn as interrupted",
      async () => {
        if (!harnessCapabilities().has("stepHooks")) return;
        const held = heldStepHook();
        const session = await newSession(held.hooks);
        const turn = await send(session, subject.scenarios.toolCall());
        await held.firstStep;

        await engine().interrupt(session);
        expect((await engine().awaitTurn(turn)).status).toBe("interrupted");
        held.decide({ action: "stop" });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a step whose connection is gone waits until another one attaches the hook and decides it",
      async () => {
        if (!harnessCapabilities().has("stepHooks")) return;
        const creator = await subject.connect();
        const session = await newSession({ afterStep: () => ({ action: "continue" }) }, creator);
        await creator.close();

        const turn = await send(session, subject.scenarios.toolCall());
        await pause(HELD_WATCH_MS);
        expect((await engine().getSession(session)).status).toBe("running");

        const second = await subject.connect();
        try {
          await second.attachHooks(session, { afterStep: () => ({ action: "stop" }) });
          expect((await engine().awaitTurn(turn)).status).toBe("completed");
        } finally {
          await second.close();
        }
      },
      TURN_TIMEOUT_MS,
    );
  });
}
