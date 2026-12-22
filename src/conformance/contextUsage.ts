// Conformance suite: `contextUsage` answers zero tokens before any turn and used tokens after one, the session's
// event stream announces that value as `context.usage`, a rewind takes the usage back to the checkpoint's turn (read
// and stream alike: from the rewind on the stream announces only values the rewound session has), and an unknown
// session rejects `not_found`.
// Each test returns early when the subject's harness does not declare `contextUsage` (and `checkpoints` for the
// rewind, which restores files only with `fileRestore`): the capability suite covers that side. Usage may arrive before or after a turn ends, so turns wait for both.
import { describe, expect, test } from "bun:test";
import {
  EngineError,
  type AgentDefinition,
  type ContextUsage,
  type EngineEvent,
  type SessionId,
  type TurnId,
} from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const UNKNOWN_SESSION = "unknown-session" as SessionId;
const REWOUND_FILE = "rewound.txt";

export function registerContextUsageSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: context usage`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const hasCapability = () => harnessCapabilities().has("contextUsage");
    /** Omitted where the harness restores files (the default), conversation-only where it cannot. */
    const rewindOptions = () => (harnessCapabilities().has("fileRestore") ? undefined : { restoreFiles: false });

    const newSession = async () =>
      engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });

    test("before any turn a session uses zero tokens", async () => {
      if (!hasCapability()) return;
      const session = await newSession();
      expect(await engine().contextUsage(session.id)).toMatchObject({ usedTokens: 0 });
    });

    /** Runs one turn to completion; answers the `context.usage` the session's stream announced for it. */
    const runTurnAnnouncingUsage = async (sessionId: SessionId, text: string): Promise<ContextUsage> => {
      const stream = engine().events({ session: sessionId });
      let turn: TurnId | undefined;
      const announcing = usageAnnouncedByTurnEnd(stream, () => turn);
      turn = await engine().send(sessionId, { message: [{ type: "text", text }] });
      expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
      return announcing;
    };

    test(
      "after a completed turn the usage is above zero and the session's stream announced it",
      async () => {
        if (!hasCapability()) return;
        const session = await newSession();
        const announced = await runTurnAnnouncingUsage(session.id, "hello");
        const usage = await engine().contextUsage(session.id);
        expect(usage.usedTokens).toBeGreaterThan(0);
        expect(announced).toEqual(usage);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "after a rewind to the first turn's checkpoint the usage is the first turn's again",
      async () => {
        if (!hasCapability() || !harnessCapabilities().has("checkpoints")) return;
        const session = await newSession();
        await runTurnAnnouncingUsage(session.id, subject.scenarios.writeFile(REWOUND_FILE, "first\n"));
        const afterFirstTurn = await engine().contextUsage(session.id);
        await runTurnAnnouncingUsage(session.id, subject.scenarios.writeFile(REWOUND_FILE, "second\n"));
        const afterSecondTurn = await engine().contextUsage(session.id);
        expect(afterSecondTurn).not.toEqual(afterFirstTurn);

        const [firstCheckpoint] = await engine().checkpoints(session.id);
        await engine().rewind(session.id, firstCheckpoint!.id, rewindOptions());

        expect(await engine().contextUsage(session.id)).toEqual(afterFirstTurn);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "from a rewind on the session's stream announces only usage the rewound session has",
      async () => {
        if (!hasCapability() || !harnessCapabilities().has("checkpoints")) return;
        const session = await newSession();
        await runTurnAnnouncingUsage(session.id, subject.scenarios.writeFile(REWOUND_FILE, "first\n"));
        const afterFirstTurn = await engine().contextUsage(session.id);
        await runTurnAnnouncingUsage(session.id, subject.scenarios.writeFile(REWOUND_FILE, "second\n"));
        const [firstCheckpoint] = await engine().checkpoints(session.id);

        const announcing = usagesAnnouncedUntilNextTurnEnds(engine().events({ session: session.id }));
        await engine().rewind(session.id, firstCheckpoint!.id, rewindOptions());
        const furtherTurn = await engine().send(session.id, { message: [{ type: "text", text: "hello" }] });
        expect(await engine().awaitTurn(furtherTurn)).toMatchObject({ status: "completed" });
        const announced = await announcing;
        const atEnd = await engine().contextUsage(session.id);

        const beforeFurtherTurn = announced.filter(({ isFurtherTurnStarted }) => !isFurtherTurnStarted);
        const duringFurtherTurn = announced.filter(({ isFurtherTurnStarted }) => isFurtherTurnStarted);
        expect(beforeFurtherTurn.length).toBeGreaterThan(0);
        for (const { usage } of beforeFurtherTurn) expect(usage).toEqual(afterFirstTurn);
        for (const { usage } of duringFurtherTurn) expect([afterFirstTurn, atEnd]).toContainEqual(usage);
        expect(announced.at(-1)?.usage).toEqual(atEnd);
      },
      TURN_TIMEOUT_MS,
    );

    test("an unknown session rejects not_found", async () => {
      if (!hasCapability()) return;
      const error = await engine().contextUsage(UNKNOWN_SESSION).catch((rejection: unknown) => rejection);
      expect(error).toBeInstanceOf(EngineError);
      expect(error).toMatchObject({ code: "not_found" });
    });
  });
}

/** The last `context.usage` of the stream once the turn has ended and a usage was announced; leaves the loop then. */
async function usageAnnouncedByTurnEnd(
  stream: AsyncIterable<EngineEvent>,
  turn: () => TurnId | undefined,
): Promise<ContextUsage> {
  let announced: ContextUsage | undefined;
  let hasTurnEnded = false;
  for await (const event of stream) {
    if (event.type === "context.usage") announced = event.usage;
    if (event.type === "turn.ended" && event.turn === turn()) hasTurnEnded = true;
    if (hasTurnEnded && announced !== undefined) return announced;
  }
  throw new Error("The session's event stream ended before the turn's context usage was announced");
}

type AnnouncedUsage = { usage: ContextUsage; isFurtherTurnStarted: boolean };

/**
 * Every `context.usage` of the stream, each marked by whether the next turn had started, until that turn has ended
 * and announced a usage of its own; leaves the loop then. The stream must start while the session is idle.
 */
async function usagesAnnouncedUntilNextTurnEnds(stream: AsyncIterable<EngineEvent>): Promise<AnnouncedUsage[]> {
  const announced: AnnouncedUsage[] = [];
  let isFurtherTurnStarted = false;
  let hasFurtherTurnEnded = false;
  for await (const event of stream) {
    if (event.type === "turn.started") isFurtherTurnStarted = true;
    if (event.type === "turn.ended" && isFurtherTurnStarted) hasFurtherTurnEnded = true;
    if (event.type === "context.usage") announced.push({ usage: event.usage, isFurtherTurnStarted });
    const hasFurtherTurnAnnounced = announced.some((entry) => entry.isFurtherTurnStarted);
    if (hasFurtherTurnEnded && hasFurtherTurnAnnounced) return announced;
  }
  throw new Error("The session's event stream ended before the further turn's context usage was announced");
}
