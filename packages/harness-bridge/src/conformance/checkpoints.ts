// Conformance suite of `checkpoints`, `rewind` and `fork`, in the workspace's files and the transcript.
import { beforeAll, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

import {
  type Capability,
  type CheckpointId,
  type Engine,
  type SessionId,
  type SessionSummary,
  type TurnId,
} from "harness-bridge";

import {
  completeTurn,
  conversationOnlyUnlessFileRestore,
  createSubjectSession,
  rejectionOf,
  textMessage,
  turnsOfTranscript,
  useEngine,
  useHarnessCapabilities,
  type ConformanceSubject,
} from "./subject";

const TURN_TIMEOUT_MS = 60_000;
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
    const rewindOptions = () => conversationOnlyUnlessFileRestore(harnessCapabilities());
    let session: SessionSummary;
    let turns: TurnId[];

    const newSession = () => createSubjectSession(engine(), subject);

    const runTurn = (sessionId: SessionId, text: string) => completeTurn(engine(), sessionId, text);

    beforeAll(async () => {
      session = await newSession();
      turns = [
        await runTurn(session.id, subject.scenarios.writeFile(CHANGED_FILE, FIRST_CONTENT)),
        await runTurn(session.id, subject.scenarios.writeFile(CHANGED_FILE, SECOND_CONTENT)),
        await runTurn(session.id, subject.scenarios.writeFile(ADDED_FILE, FIRST_CONTENT)),
      ];
    }, TURN_TIMEOUT_MS);

    // The tests share `session` and run in order: the rewind changes it, so it comes after the reads.
    test("file-writing turns yield one checkpoint each, oldest first", async () => {
      if (!hasCapability("checkpoints")) return;
      const checkpoints = await engine().checkpoints(session.id);
      expect(checkpoints.map((checkpoint) => checkpoint.turn)).toEqual(turns);
      const capturedTimes = checkpoints.map((checkpoint) => new Date(checkpoint.at).getTime());
      expect(capturedTimes).toEqual(capturedTimes.toSorted());
    });

    test("without fileRestore, a rewind restoring files rejects unsupported and changes nothing", async () => {
      if (!hasCapability("checkpoints") || hasCapability("fileRestore")) return;
      const checkpointsBefore = await engine().checkpoints(session.id);
      const transcriptTurnsBefore = await turnsOfTranscript(engine(), session.id);

      for (const restoringOptions of [undefined, { restoreFiles: true }]) {
        const error = await rejectionOf(engine().rewind(session.id, checkpointsBefore[0]!.id, restoringOptions));
        expect(error).toMatchObject({ code: "unsupported", capability: "fileRestore" });
      }

      expect(await engine().checkpoints(session.id)).toEqual(checkpointsBefore);
      expect(await turnsOfTranscript(engine(), session.id)).toEqual(transcriptTurnsBefore);
      expect(await readFile(join(session.workspace, CHANGED_FILE), "utf8")).toBe(SECOND_CONTENT);
      expect(existsSync(join(session.workspace, ADDED_FILE))).toBe(true);
    });

    test("rewind without restoring files keeps the later turns' files and rewinds the transcript", async () => {
      if (!hasCapability("checkpoints")) return;
      const [first] = await engine().checkpoints(session.id);
      expect(await turnsOfTranscript(engine(), session.id)).toEqual(expect.arrayContaining(turns));

      await engine().rewind(session.id, first!.id, { restoreFiles: false });

      expect(await readFile(join(session.workspace, CHANGED_FILE), "utf8")).toBe(SECOND_CONTENT);
      expect(existsSync(join(session.workspace, ADDED_FILE))).toBe(true);
      expect((await engine().checkpoints(session.id)).map((checkpoint) => checkpoint.id)).toEqual([first!.id]);
      expect(await engine().getSession(session.id)).toMatchObject({ status: "idle" });

      const turnsInTranscript = await turnsOfTranscript(engine(), session.id);
      expect(turnsInTranscript).toContain(turns[0]!);
      for (const laterTurn of turns.slice(1)) expect(turnsInTranscript).not.toContain(laterTurn);
    }, TURN_TIMEOUT_MS);

    test("a rewind while a turn runs rejects conflict and changes nothing", async () => {
      if (!hasCapability("checkpoints")) return;
      const [first] = await engine().checkpoints(session.id);
      const turnsBefore = await turnsOfTranscript(engine(), session.id);
      const busyTurn = await engine().send(session.id, { message: textMessage(subject.scenarios.busy()) });
      try {
        const error = await rejectionOf(engine().rewind(session.id, first!.id, rewindOptions()));
        expect(error).toMatchObject({ code: "conflict" });
      } finally {
        await engine().interrupt(session.id);
        await engine().awaitTurn(busyTurn);
      }
      expect(await readFile(join(session.workspace, CHANGED_FILE), "utf8")).toBe(SECOND_CONTENT);
      expect((await turnsOfTranscript(engine(), session.id)).slice(0, turnsBefore.length)).toEqual(turnsBefore);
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
      ];
      for (const [capability, operation] of operations) {
        if (!hasCapability(capability)) continue;
        const error = await rejectionOf(operation());
        expect(error).toMatchObject({ code: "not_found" });
      }
    });
  });
}

async function turnsOfCheckpoints(engine: Engine, id: SessionId): Promise<TurnId[]> {
  return (await engine.checkpoints(id)).map((checkpoint) => checkpoint.turn);
}
