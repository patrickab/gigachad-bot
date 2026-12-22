// Conformance suite: listing and running a session's harness commands; runs only when the subject's harness declares
// `commands`, with the two commands the subject names in `subject.commands`.
// - A turnless command may answer `null` or a turn that completes: an engine cannot always tell beforehand
// - Busy turns come from `subject.scenarios.busy()` and are interrupted before their test ends
// Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import { EngineError, type AgentDefinition, type SessionId } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const COMMAND_SOURCES = ["builtin", "extension", "skill", "prompt"];
const UNKNOWN_COMMAND = "no-such-command";

export function registerCommandSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: harness commands`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const isCommandsDeclared = () => harnessCapabilities().has("commands");

    const createSession = async (): Promise<SessionId> => {
      const session = await engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });
      return session.id;
    };

    test(
      "commands lists the subject's commands, each with a known source",
      async () => {
        if (!isCommandsDeclared()) return;
        const { turnStarting, turnless } = subjectCommands(subject);
        const listed = await engine().commands(await createSession());

        const listedNames = listed.map((command) => command.name);
        expect(listedNames).toContain(turnStarting);
        expect(listedNames).toContain(turnless);
        for (const command of listed) expect(COMMAND_SOURCES).toContain(command.source);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a turn-starting command answers a turn that completes with an assistant item",
      async () => {
        if (!isCommandsDeclared()) return;
        const session = await createSession();
        const turn = await engine().runCommand(session, { name: subjectCommands(subject).turnStarting });
        if (turn === null) throw new Error("A turn-starting command answered no turn");

        expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
        const { items } = await engine().transcript(session);
        expect(items.some((item) => item.turn === turn && item.type === "assistant")).toBe(true);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a turnless command answers null or a turn that completes, and leaves the session idle",
      async () => {
        if (!isCommandsDeclared()) return;
        const session = await createSession();
        const turn = await engine().runCommand(session, { name: subjectCommands(subject).turnless });

        if (turn !== null) expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
        expect((await engine().getSession(session)).status).toBe("idle");
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "an unknown command name rejects not_found",
      async () => {
        if (!isCommandsDeclared()) return;
        const session = await createSession();
        const error = await rejectionOf(engine().runCommand(session, { name: UNKNOWN_COMMAND }));
        expect(error).toBeInstanceOf(EngineError);
        expect(error).toMatchObject({ code: "not_found" });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a turn-starting command while a turn runs rejects conflict",
      async () => {
        if (!isCommandsDeclared()) return;
        const session = await createSession();
        const busyTurn = await engine().send(session, { message: [{ type: "text", text: subject.scenarios.busy() }] });
        try {
          const error = await rejectionOf(engine().runCommand(session, { name: subjectCommands(subject).turnStarting }));
          expect(error).toBeInstanceOf(EngineError);
          expect(error).toMatchObject({ code: "conflict" });
        } finally {
          await engine().interrupt(session);
        }
        expect(await engine().awaitTurn(busyTurn)).toEqual({ status: "interrupted" });
      },
      TURN_TIMEOUT_MS,
    );
  });
}

/** The subject's commands; a harness that declares `commands` must name them. */
function subjectCommands(subject: ConformanceSubject): NonNullable<ConformanceSubject["commands"]> {
  if (subject.commands === undefined) {
    throw new Error(`${subject.name}: the harness declares commands, so subject.commands is required`);
  }
  return subject.commands;
}

async function rejectionOf(operation: Promise<unknown>): Promise<unknown> {
  try {
    await operation;
  } catch (error) {
    return error;
  }
  throw new Error("Expected the operation to reject, it resolved");
}
