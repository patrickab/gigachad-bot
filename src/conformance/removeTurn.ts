// Conformance suite: `removeTurn` on a harness declaring `checkpoints`.
// One session runs three file-writing turns; its tests run in order, as each removal changes it. Removal is checked
// in the workspace's files and in the transcript, by the turns its items belong to. Each test returns early when the
// subject's harness does not declare `checkpoints`: the capability suite covers that side. The file restore is asserted
// only with `fileRestore`; without it a removal that would restore files must reject, and the removals run with
// `restoreFiles: false` and leave the files as they are. Uses the `Engine` contract only.
import { beforeAll, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type SessionId,
  type SessionSummary,
  type TurnId,
} from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const UNKNOWN_SESSION = "unknown-session" as SessionId;
const UNKNOWN_TURN = "unknown-turn" as TurnId;

const CHANGED_FILE = "notes.txt";
const ADDED_FILE = "added.txt";
const FIRST_CONTENT = "first\n";
const SECOND_CONTENT = "second\n";

export function registerRemoveTurnSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: removeTurn`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const hasCheckpoints = () => harnessCapabilities().has("checkpoints");
    const hasFileRestore = () => harnessCapabilities().has("fileRestore");
    /** Omitted where the harness restores files (the default), conversation-only where it cannot. */
    const removalOptions = () => (hasFileRestore() ? undefined : { restoreFiles: false });
    let session: SessionSummary;
    let turns: TurnId[];

    const newSession = async () =>
      engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });

    const runTurn = async (text: string) => {
      const turn = await engine().send(session.id, { message: [{ type: "text", text }] });
      expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
      return turn;
    };

    const workspaceFile = (path: string) => join(session.workspace, path);

    beforeAll(async () => {
      if (!hasCheckpoints()) return;
      session = await newSession();
      turns = [
        await runTurn(subject.scenarios.writeFile(CHANGED_FILE, FIRST_CONTENT)),
        await runTurn(subject.scenarios.writeFile(CHANGED_FILE, SECOND_CONTENT)),
        await runTurn(subject.scenarios.writeFile(ADDED_FILE, FIRST_CONTENT)),
      ];
    }, TURN_TIMEOUT_MS);

    test("a dry run answers the turn and every later one and changes nothing", async () => {
      if (!hasCheckpoints()) return;
      expect(await engine().removeTurn(session.id, turns[1]!, { dryRun: true })).toEqual(turns.slice(1));

      expect(new Set(await turnsOfTranscript(engine(), session.id))).toEqual(new Set(turns));
      expect(await readFile(workspaceFile(CHANGED_FILE), "utf8")).toBe(SECOND_CONTENT);
      expect(existsSync(workspaceFile(ADDED_FILE))).toBe(true);
    });

    test("without fileRestore, a removal restoring files rejects unsupported and removes nothing", async () => {
      if (!hasCheckpoints() || hasFileRestore()) return;
      for (const restoringOptions of [undefined, { restoreFiles: true }]) {
        expect(await rejectionOf(() => engine().removeTurn(session.id, turns[1]!, restoringOptions))).toMatchObject({
          code: "unsupported",
          capability: "fileRestore",
        });
      }

      expect(new Set(await turnsOfTranscript(engine(), session.id))).toEqual(new Set(turns));
      expect(await readFile(workspaceFile(CHANGED_FILE), "utf8")).toBe(SECOND_CONTENT);
      expect(existsSync(workspaceFile(ADDED_FILE))).toBe(true);
    });

    test("removing a turn answers the same list, ends the transcript before it and restores its files", async () => {
      if (!hasCheckpoints() || !hasFileRestore()) return;
      expect(await engine().removeTurn(session.id, turns[1]!)).toEqual(turns.slice(1));

      expect(new Set(await turnsOfTranscript(engine(), session.id))).toEqual(new Set([turns[0]!]));
      expect(await readFile(workspaceFile(CHANGED_FILE), "utf8")).toBe(FIRST_CONTENT);
      expect(existsSync(workspaceFile(ADDED_FILE))).toBe(false);
      expect(await engine().getSession(session.id)).toMatchObject({ status: "idle" });
    });

    test("without fileRestore, removing a turn conversation-only answers the same list and keeps its files", async () => {
      if (!hasCheckpoints() || hasFileRestore()) return;
      expect(await engine().removeTurn(session.id, turns[1]!, { restoreFiles: false })).toEqual(turns.slice(1));

      expect(new Set(await turnsOfTranscript(engine(), session.id))).toEqual(new Set([turns[0]!]));
      expect(await readFile(workspaceFile(CHANGED_FILE), "utf8")).toBe(SECOND_CONTENT);
      expect(existsSync(workspaceFile(ADDED_FILE))).toBe(true);
      expect(await engine().getSession(session.id)).toMatchObject({ status: "idle" });
    });

    test("removing the first turn empties the session", async () => {
      if (!hasCheckpoints()) return;
      expect(await engine().removeTurn(session.id, turns[0]!, removalOptions())).toEqual([turns[0]!]);

      expect(await turnsOfTranscript(engine(), session.id)).toEqual([]);
      expect(existsSync(workspaceFile(CHANGED_FILE))).toBe(!hasFileRestore());
    });

    test("an unknown session, an unknown turn or a removed one rejects not_found", async () => {
      if (!hasCheckpoints()) return;
      const calls = [
        () => engine().removeTurn(UNKNOWN_SESSION, turns[0]!, removalOptions()),
        () => engine().removeTurn(session.id, UNKNOWN_TURN, removalOptions()),
        () => engine().removeTurn(session.id, turns[2]!, { dryRun: true }),
      ];
      for (const call of calls) expect(await rejectionOf(call)).toMatchObject({ code: "not_found" });
    });

    test(
      "removing a turn while one runs rejects conflict",
      async () => {
        if (!hasCheckpoints()) return;
        const busySession = await newSession();
        const busyTurn = await engine().send(busySession.id, {
          message: [{ type: "text", text: subject.scenarios.busy() }],
        });
        try {
          expect(await rejectionOf(() => engine().removeTurn(busySession.id, busyTurn, removalOptions()))).toMatchObject({
            code: "conflict",
          });
        } finally {
          await engine().interrupt(busySession.id);
        }
      },
      TURN_TIMEOUT_MS,
    );
  });
}

async function rejectionOf(call: () => Promise<unknown>): Promise<EngineError> {
  const rejection = await call().then(
    () => undefined,
    (error: unknown) => error,
  );
  expect(rejection).toBeInstanceOf(EngineError);
  return rejection as EngineError;
}

/** The turns the session's transcript holds items of, in transcript order and repeated per item. */
async function turnsOfTranscript(engine: Engine, id: SessionId): Promise<TurnId[]> {
  return (await engine.transcript(id)).items.map((item) => item.turn);
}
