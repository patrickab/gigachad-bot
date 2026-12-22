// Conformance suite: changing a session's model and thinking level with `setModel`; runs only when the subject's
// harness declares `modelSwitch`. The second model and the thinking levels come from `engine.harnesses()` (a model of
// the subject's harness other than `subject.model`); a harness whose models list no thinking levels is checked for
// the model switch and for `invalid_input` on every level. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import {
  EngineError,
  type AgentDefinition,
  type EngineEvent,
  type Model,
  type ModelId,
  type SessionSummary,
  type ThinkingLevel,
  type UserContent,
} from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const ALL_THINKING_LEVELS: ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

export function registerModelSwitchSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: model switch`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isModelSwitchDeclared = () => harnessCapabilities().has("modelSwitch");

    const newSession = async (): Promise<SessionSummary> =>
      engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });

    /** The subject's model and another model of its harness, as `harnesses()` lists them. */
    const harnessModels = async (): Promise<{ subjectModel: Model; secondModel: Model }> => {
      const harness = (await engine().harnesses()).find((candidate) => candidate.id === subject.harness);
      const subjectModel = harness?.models.find((model) => model.id === subject.model);
      const secondModel = harness?.models.find((model) => model.id !== subject.model);
      if (subjectModel === undefined || secondModel === undefined) {
        throw new Error(`${subject.name}: harness ${subject.harness} must list ${subject.model} and a second model`);
      }
      return { subjectModel, secondModel };
    };

    test(
      "setModel answers and announces the changed model and thinking level",
      async () => {
        if (!isModelSwitchDeclared()) return;
        const { secondModel } = await harnessModels();
        const session = await newSession();
        const thinking = levelOtherThan(secondModel, session.thinking);
        const events = engine().events({ session: session.id })[Symbol.asyncIterator]();
        try {
          const changed = await engine().setModel(session.id, { model: secondModel.id, ...thinkingField(thinking) });
          const expected = { model: secondModel.id, thinking: thinking ?? null };
          expect(changed).toMatchObject({ id: session.id, ...expected });
          expect(await engine().getSession(session.id)).toMatchObject(expected);
          const announced = await nextSessionUpdate(events, (summary) => summary.model === secondModel.id);
          expect(announced).toMatchObject(expected);
        } finally {
          await events.return?.();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "setModel with a thinking level alone keeps the model, or rejects invalid_input where the model lists no levels",
      async () => {
        if (!isModelSwitchDeclared()) return;
        const { subjectModel } = await harnessModels();
        const session = await newSession();
        if (subjectModel.thinkingLevels.length === 0) {
          for (const level of ALL_THINKING_LEVELS) {
            await expectInvalidInput(engine().setModel(session.id, { thinking: level }));
          }
          return;
        }
        const thinking = levelOtherThan(subjectModel, session.thinking)!;
        const changed = await engine().setModel(session.id, { thinking });
        expect(changed).toMatchObject({ model: subject.model, thinking });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "setModel is accepted while a turn runs, the next turn completes and the transcript is kept",
      async () => {
        if (!isModelSwitchDeclared()) return;
        const { secondModel } = await harnessModels();
        const session = await newSession();
        const busyText = subject.scenarios.busy();
        const busyTurn = await engine().send(session.id, { message: textMessage(busyText) });
        try {
          const changed = await engine().setModel(session.id, { model: secondModel.id });
          expect(changed).toMatchObject({ model: secondModel.id, status: "running" });
        } finally {
          await engine().interrupt(session.id);
        }
        expect(await engine().awaitTurn(busyTurn)).toEqual({ status: "interrupted" });

        const replyText = "Answered on the second model.";
        const nextTurn = await engine().send(session.id, { message: textMessage(subject.scenarios.reply(replyText)) });
        expect((await engine().awaitTurn(nextTurn)).status).toBe("completed");
        expect(await engine().getSession(session.id)).toMatchObject({ model: secondModel.id });

        const items = (await engine().transcript(session.id)).items;
        expect(items.some((item) => item.turn === busyTurn && item.type === "user")).toBe(true);
        const nextTexts = items.flatMap((item) => (item.turn === nextTurn && item.type === "assistant" ? [item.text] : []));
        expect(nextTexts).toEqual([replyText]);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "setModel rejects an empty input, a foreign model and an unlisted level as invalid_input and changes nothing",
      async () => {
        if (!isModelSwitchDeclared()) return;
        const { subjectModel } = await harnessModels();
        const session = await newSession();
        await expectInvalidInput(engine().setModel(session.id, {}));
        await expectInvalidInput(engine().setModel(session.id, { model: `${subject.model}-not-listed` as ModelId }));
        const unlistedLevel = ALL_THINKING_LEVELS.find((level) => !subjectModel.thinkingLevels.includes(level));
        if (unlistedLevel !== undefined) {
          await expectInvalidInput(engine().setModel(session.id, { thinking: unlistedLevel }));
        }
        expect(await engine().getSession(session.id)).toMatchObject({ model: session.model, thinking: session.thinking });
      },
      TURN_TIMEOUT_MS,
    );
  });
}

/** A level `model` lists other than `current`, `undefined` when it lists none. */
function levelOtherThan(model: Model, current: ThinkingLevel | null): ThinkingLevel | undefined {
  return model.thinkingLevels.find((level) => level !== current) ?? model.thinkingLevels[0];
}

function thinkingField(thinking: ThinkingLevel | undefined): { thinking?: ThinkingLevel } {
  return thinking === undefined ? {} : { thinking };
}

function textMessage(text: string): UserContent[] {
  return [{ type: "text", text }];
}

async function expectInvalidInput(operation: Promise<unknown>): Promise<void> {
  const error = await operation.then(
    () => undefined,
    (rejection: unknown) => rejection,
  );
  expect(error).toBeInstanceOf(EngineError);
  expect(error).toMatchObject({ code: "invalid_input" });
}

/** The summary of the first `session.updated` event that `isWanted` accepts. */
async function nextSessionUpdate(
  events: AsyncIterator<EngineEvent>,
  isWanted: (summary: SessionSummary) => boolean,
): Promise<SessionSummary> {
  while (true) {
    const step = await events.next();
    if (step.done) throw new Error("The events ended before the session's update arrived");
    const event = step.value;
    if (event.type === "session.updated" && isWanted(event.summary)) return event.summary;
  }
}
