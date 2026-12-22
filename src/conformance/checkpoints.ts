// Conformance suite: `checkpoints`, `rewind`, `fork` and `diff` on sessions whose turns write files to the workspace.
// One session runs three file-writing turns; its tests run in order, as the rewind test changes it last. Fork runs on a
// session of its own, since a fork may share its source's workspace. Rewind and fork are checked in the transcript
// too, by the turns its items belong to. Each test returns early when the subject's harness does not declare its capability:
// the capability suite covers that side. The file restore is asserted only with `fileRestore`; a harness declaring
// `checkpoints` without it is checked to reject a file-restoring rewind and to rewind with `restoreFiles: false`.
import { beforeAll, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Capability,
  type CheckpointId,
  type Engine,
  type FileDiff,
  type SessionId,
  type SessionSummary,
  type TurnId,
} from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const UNKNOWN_CHECKPOINT = "unknown-checkpoint" as CheckpointId;
const UNKNOWN_SESSION = "unknown-session" as SessionId;

const CHANGED_FILE = "notes.txt";
const ADDED_FILE = "added.txt";
const FIRST_CONTENT = "first\n";
const SECOND_CONTENT = "second\n";

export function registerCheckpointSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: checkpoints`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const hasCapability = (capability: Capability) => harnessCapabilities().has(capability);
    /** Omitted where the harness restores files (the default), conversation-only where it cannot. */
    const rewindOptions = () => (hasCapability("fileRestore") ? undefined : { restoreFiles: false });
    let session: SessionSummary;
    let turns: TurnId[];

    const newSession = async () =>
      engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace: await subject.workspace(),
      });

    const runTurn = async (sessionId: SessionId, text: string) => {
      const turn = await engine().send(sessionId, { message: [{ type: "text", text }] });
      expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
      return turn;
    };

    beforeAll(async () => {
      session = await newSession();
      turns = [
        await runTurn(session.id, subject.scenarios.writeFile(CHANGED_FILE, FIRST_CONTENT)),
        await runTurn(session.id, subject.scenarios.writeFile(CHANGED_FILE, SECOND_CONTENT)),
        await runTurn(session.id, subject.scenarios.writeFile(ADDED_FILE, FIRST_CONTENT)),
      ];
    }, TURN_TIMEOUT_MS);

    test("file-writing turns yield one checkpoint each, oldest first", async () => {
      if (!hasCapability("checkpoints")) return;
      const checkpoints = await engine().checkpoints(session.id);
      expect(checkpoints.map((checkpoint) => checkpoint.turn)).toEqual(turns);
      const capturedTimes = checkpoints.map((checkpoint) => new Date(checkpoint.at).getTime());
      expect(capturedTimes).toEqual(capturedTimes.toSorted());
    });

    test("diff answers one patch per file: the session's whole change and a range", async () => {
      if (!hasCapability("diffs") || !hasCapability("checkpoints")) return;
      const [first, second] = await engine().checkpoints(session.id);

      const wholeSession = byPath(await engine().diff(session.id));
      expect(statusByPath(wholeSession)).toEqual({ [CHANGED_FILE]: "added", [ADDED_FILE]: "added" });
      expect(wholeSession[CHANGED_FILE]!.patch).toContain(`+${SECOND_CONTENT.trim()}`);

      const afterFirstTurn = byPath(await engine().diff(session.id, { from: first!.id }));
      expect(statusByPath(afterFirstTurn)).toEqual({ [CHANGED_FILE]: "modified", [ADDED_FILE]: "added" });
      expect(afterFirstTurn[CHANGED_FILE]!.patch).toContain(`-${FIRST_CONTENT.trim()}`);
      expect(afterFirstTurn[CHANGED_FILE]!.patch).toContain(`+${SECOND_CONTENT.trim()}`);

      const secondTurnOnly = byPath(await engine().diff(session.id, { from: first!.id, to: second!.id }));
      expect(statusByPath(secondTurnOnly)).toEqual({ [CHANGED_FILE]: "modified" });
    });

    test("without fileRestore, a rewind restoring files rejects unsupported and changes nothing", async () => {
      if (!hasCapability("checkpoints") || hasCapability("fileRestore")) return;
      const checkpointsBefore = await engine().checkpoints(session.id);
      const transcriptTurnsBefore = await turnsOfTranscript(engine(), session.id);

      for (const restoringOptions of [undefined, { restoreFiles: true }]) {
        const error = await rejectionOf(engine().rewind(session.id, checkpointsBefore[0]!.id, restoringOptions));
        expect(error).toBeInstanceOf(EngineError);
        expect(error).toMatchObject({ code: "unsupported", capability: "fileRestore" });
      }

      expect(await engine().checkpoints(session.id)).toEqual(checkpointsBefore);
      expect(await turnsOfTranscript(engine(), session.id)).toEqual(transcriptTurnsBefore);
      expect(await readFile(join(session.workspace, CHANGED_FILE), "utf8")).toBe(SECOND_CONTENT);
      expect(existsSync(join(session.workspace, ADDED_FILE))).toBe(true);
    });

    test("rewind to the first checkpoint restores the workspace and drops the later turns' checkpoints", async () => {
      if (!hasCapability("checkpoints") || !hasCapability("fileRestore")) return;
      const [first] = await engine().checkpoints(session.id);
      expect(await turnsOfTranscript(engine(), session.id)).toEqual(expect.arrayContaining(turns));

      await engine().rewind(session.id, first!.id);

      expect(await readFile(join(session.workspace, CHANGED_FILE), "utf8")).toBe(FIRST_CONTENT);
      expect(existsSync(join(session.workspace, ADDED_FILE))).toBe(false);
      expect((await engine().checkpoints(session.id)).map((checkpoint) => checkpoint.id)).toEqual([first!.id]);
      expect(await engine().getSession(session.id)).toMatchObject({ status: "idle" });

      const turnsInTranscript = await turnsOfTranscript(engine(), session.id);
      expect(turnsInTranscript).toContain(turns[0]!);
      for (const laterTurn of turns.slice(1)) expect(turnsInTranscript).not.toContain(laterTurn);
    });

    test("rewind without restoring files keeps the later turns' files and rewinds the transcript", async () => {
      if (!hasCapability("checkpoints")) return;
      const conversationOnly = await newSession();
      const laterTurns = [
        await runTurn(conversationOnly.id, subject.scenarios.writeFile(CHANGED_FILE, FIRST_CONTENT)),
        await runTurn(conversationOnly.id, subject.scenarios.writeFile(CHANGED_FILE, SECOND_CONTENT)),
        await runTurn(conversationOnly.id, subject.scenarios.writeFile(ADDED_FILE, FIRST_CONTENT)),
      ];
      const [first] = await engine().checkpoints(conversationOnly.id);

      await engine().rewind(conversationOnly.id, first!.id, { restoreFiles: false });

      expect(await readFile(join(conversationOnly.workspace, CHANGED_FILE), "utf8")).toBe(SECOND_CONTENT);
      expect(existsSync(join(conversationOnly.workspace, ADDED_FILE))).toBe(true);
      expect((await engine().checkpoints(conversationOnly.id)).map((checkpoint) => checkpoint.id)).toEqual([first!.id]);
      const turnsInTranscript = await turnsOfTranscript(engine(), conversationOnly.id);
      expect(turnsInTranscript).toContain(laterTurns[0]!);
      for (const laterTurn of laterTurns.slice(1)) expect(turnsInTranscript).not.toContain(laterTurn);
    }, TURN_TIMEOUT_MS);

    test("fork answers a session with its parent set, whose turns run apart from the source", async () => {
      if (!hasCapability("fork") || !hasCapability("checkpoints")) return;
      const source = await newSession();
      const sourceTurn = await runTurn(source.id, subject.scenarios.writeFile(CHANGED_FILE, FIRST_CONTENT));
      const [checkpoint] = await engine().checkpoints(source.id);

      const fromLatest = await engine().fork(source.id);
      const fromCheckpoint = await engine().fork(source.id, checkpoint!.id);
      for (const forked of [fromLatest, fromCheckpoint]) {
        expect(forked).toMatchObject({ parent: source.id, harness: subject.harness, model: subject.model });
        expect(forked.id).not.toBe(source.id);
      }

      const forkTurn = await runTurn(fromLatest.id, subject.scenarios.writeFile(ADDED_FILE, SECOND_CONTENT));
      expect(await turnsOfCheckpoints(engine(), fromLatest.id)).toContain(forkTurn);
      expect(await turnsOfCheckpoints(engine(), source.id)).toEqual([sourceTurn]);
      expect(await engine().getSession(source.id)).toMatchObject({ status: "idle" });

      expect(await turnsOfTranscript(engine(), fromLatest.id)).toContain(forkTurn);
      expect(await turnsOfTranscript(engine(), source.id)).not.toContain(forkTurn);
    }, TURN_TIMEOUT_MS);

    test("an unknown session or checkpoint rejects not_found", async () => {
      const operations: [Capability, () => Promise<unknown>][] = [
        ["checkpoints", () => engine().checkpoints(UNKNOWN_SESSION)],
        ["checkpoints", () => engine().rewind(session.id, UNKNOWN_CHECKPOINT, rewindOptions())],
        ["fork", () => engine().fork(UNKNOWN_SESSION)],
        ["fork", () => engine().fork(session.id, UNKNOWN_CHECKPOINT)],
        ["diffs", () => engine().diff(UNKNOWN_SESSION)],
        ["diffs", () => engine().diff(session.id, { from: UNKNOWN_CHECKPOINT })],
      ];
      for (const [capability, operation] of operations) {
        if (!hasCapability(capability)) continue;
        const error = await rejectionOf(operation());
        expect(error).toBeInstanceOf(EngineError);
        expect(error).toMatchObject({ code: "not_found" });
      }
    });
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

function byPath(diffs: FileDiff[]): Record<string, FileDiff> {
  return Object.fromEntries(diffs.map((fileDiff) => [fileDiff.path, fileDiff]));
}

function statusByPath(diffs: Record<string, FileDiff>): Record<string, FileDiff["status"]> {
  return Object.fromEntries(Object.entries(diffs).map(([path, fileDiff]) => [path, fileDiff.status]));
}

/** The turns the session's transcript holds items of, in transcript order and repeated per item. */
async function turnsOfTranscript(engine: Engine, id: SessionId): Promise<TurnId[]> {
  return (await engine.transcript(id)).items.map((item) => item.turn);
}

async function turnsOfCheckpoints(engine: Engine, id: SessionId): Promise<TurnId[]> {
  return (await engine.checkpoints(id)).map((checkpoint) => checkpoint.turn);
}
