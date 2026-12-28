// Conformance suite: `setModel` changes a session's model and thinking level. Needs a second model listed for the
// subject's harness, and thinking levels on both.
import { describe, expect, test } from "bun:test";
import type { Model, ModelId, SessionSummary, ThinkingLevel } from "harness-bridge";

import {
  createSubjectSession,
  readEvents,
  rejectionOf,
  textMessage,
  useEngine,
  useHarnessCapabilities,
  type ConformanceSubject,
} from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const ALL_THINKING_LEVELS: ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];

export function registerModelSwitchSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: model switch`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isModelSwitchDeclared = () => harnessCapabilities().has("modelSwitch");

    const newSession = (): Promise<SessionSummary> => createSubjectSession(engine(), subject);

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
        const events = readEvents(engine().events({ session: session.id }));
        try {
          const expected = { model: secondModel.id, thinking };
          const changed = await engine().setModel(session.id, expected);
          expect(changed).toMatchObject({ id: session.id, ...expected });
          expect(await engine().getSession(session.id)).toMatchObject(expected);
          const announced = await events.until(
            (event) => event.type === "session.updated" && event.summary.model === secondModel.id,
          );
          expect(announced).toMatchObject({ summary: expected });
        } finally {
          await events.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "setModel with a thinking level alone keeps the model",
      async () => {
        if (!isModelSwitchDeclared()) return;
        const { subjectModel } = await harnessModels();
        const session = await newSession();
        const thinking = levelOtherThan(subjectModel, session.thinking);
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

function levelOtherThan(model: Model, current: ThinkingLevel | null): ThinkingLevel {
  const otherLevel = model.thinkingLevels.find((level) => level !== current);
  if (otherLevel === undefined) throw new Error(`Model ${model.id} must list a thinking level other than ${current}`);
  return otherLevel;
}

async function expectInvalidInput(operation: Promise<unknown>): Promise<void> {
  expect(await rejectionOf(operation)).toMatchObject({ code: "invalid_input" });
}
