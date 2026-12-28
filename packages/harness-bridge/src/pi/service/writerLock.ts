// The per-session writer lock of the Pi service: every write to a session file (Pi's own turns and the engine's
// operations) runs inside `withWriter` of that session, so two writers of one session never overlap.
// - Writers of one session run one after another in call order; writers of different sessions run alongside
// - A writer that fails releases the lock like one that succeeds; its failure reaches only its own caller
// - Given the session on disk, a writer first checks, once it holds the lock, that no Pi process outside the service
//   holds the session (contract `pi-open-elsewhere`, decided in `outsideWriters.ts`) and rejects `conflict` /
//   `open_elsewhere` naming that process's pid and cwd; the check reads `/proc` anew each time, nothing is cached.
//   `refuseWhenHeldOutside` is the same check without the lock
// - Given a run under way (`RunUnderWay`: Pi writes by itself, in a run it started or idle), a writer runs without the
//   check; its write is not recorded when its `hasOutsideWrite` finds that another writer wrote the file too
// - Given a bare session id (a session whose file is not written yet), a writer runs without the check and the record
// - Own writes: after each writer that names the session's file, the file's mtime is recorded; a later mtime means
//   another writer wrote it. The record is kept in a JSON file in `stateDir` (written whole, by rename), so a restarted
//   service still knows its own last writes
// - The service's own Pi processes never count: they descend from this process
// Created once per service by `server.ts` and handed to session code as `ServiceApi.withSessionWriter` and
// `ServiceApi.refuseWhenHeldOutside`.
import { stat } from "node:fs/promises";

import { EngineError, type SessionId } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import { readFileUnlessMissingSync, writeFileByRename } from "../files";
import { listProcesses, outsideWriterOf, PROCESS_DIRECTORY, type SessionFacts } from "./outsideWriters";

/** A session whose file exists, as the catalogue lists it: its id, file, header `cwd` and header timestamp. */
export type SessionOnDisk = Pick<CatalogueEntry, "id" | "file" | "workspace" | "createdAt"> & {
  /**
   * Decides whether another writer wrote the file, for a check during a turn, whose own writes are not recorded yet;
   * `undefined` or left out: the record of own writes decides.
   */
  hasOutsideWrite?(): Promise<boolean | undefined>;
};

/** A session whose Pi writes its file by itself: too late to refuse, but the writes are the service's own. */
export type RunUnderWay = Pick<SessionOnDisk, "id" | "file"> & {
  isUnderWay: true;
  /** Asked before the own write is recorded: recording would pass another writer's write off as the service's. */
  hasOutsideWrite?(): Promise<boolean>;
};

/** What a writer names: only a `SessionOnDisk` is checked for an outside Pi, only a bare id leaves no own-write record. */
export type WriterTarget = SessionId | SessionOnDisk | RunUnderWay;

export class SessionWriterLocks {
  /** Per session, the promise that settles once its last queued writer is done. */
  private readonly lastWriterDone = new Map<SessionId, Promise<void>>();
  /** Per session file, its mtime right after the service's last write to it. */
  private readonly ownWriteMtimeMs: Map<string, number>;
  /** Settles once the latest change of the own-write record is on disk. */
  private ownWritesPersisted: Promise<void> = Promise.resolve();

  /**
   * `piCommand`: the argv the service runs Pi with, so its form of Pi process is recognised.
   * `ownWritesFile`: where the record of the service's own writes survives a restart.
   * `processDirectory`: where the running processes are read; tests replace it.
   */
  constructor(
    private readonly piCommand: readonly string[],
    private readonly ownWritesFile: string,
    private readonly processDirectory = PROCESS_DIRECTORY,
  ) {
    this.ownWriteMtimeMs = loadOwnWrites(ownWritesFile);
  }

  /**
   * Runs `write` once every earlier writer of the session is done; answers what it answers. A session on disk is
   * refused while an outside Pi holds it.
   */
  async withWriter<Result>(session: WriterTarget, write: () => Result | Promise<Result>): Promise<Result> {
    const id = typeof session === "string" ? session : session.id;
    const previousWriterDone = this.lastWriterDone.get(id) ?? Promise.resolve();
    let release!: () => void;
    const thisWriterDone = new Promise<void>((resolve) => (release = resolve));
    const queueDone = previousWriterDone.then(() => thisWriterDone);
    this.lastWriterDone.set(id, queueDone);

    await previousWriterDone;
    try {
      if (typeof session === "string") return await write();
      if (!("isUnderWay" in session)) await this.refuseWhenHeldOutside(session);
      try {
        return await write();
      } finally {
        const isMixedWithOutsideWrite = "isUnderWay" in session && (await session.hasOutsideWrite?.());
        if (!isMixedWithOutsideWrite) await this.recordOwnWrite(session.file);
      }
    } finally {
      release();
      if (this.lastWriterDone.get(id) === queueDone) this.lastWriterDone.delete(id);
    }
  }

  /** Rejects `conflict` / `open_elsewhere` while an outside Pi holds the session; takes no lock. */
  async refuseWhenHeldOutside(session: SessionOnDisk): Promise<void> {
    const [facts, processes] = await Promise.all([this.factsOf(session), listProcesses(this.piCommand, this.processDirectory)]);
    const holder = outsideWriterOf(facts, processes, { pid: process.pid, piCommand: this.piCommand });
    if (holder === null) return;
    throw new EngineError(
      "conflict",
      `Session ${session.id} is open in another Pi (pid ${holder.pid}, working directory ${holder.cwd}); ` +
        "quit that Pi to continue the session here",
      undefined,
      undefined,
      "open_elsewhere",
    );
  }

  private async factsOf(session: SessionOnDisk): Promise<SessionFacts> {
    const mtimeMs = await mtimeMsOf(session.file);
    const isRecordedAsOwn = mtimeMs === this.ownWriteMtimeMs.get(session.file);
    const hasOutsideWrite = (await session.hasOutsideWrite?.()) ?? !isRecordedAsOwn;
    return {
      id: session.id,
      file: session.file,
      workspace: session.workspace,
      createdAtMs: Date.parse(session.createdAt),
      fileExists: mtimeMs !== null,
      lastOutsideWriteMs: hasOutsideWrite ? mtimeMs : null,
    };
  }

  private async recordOwnWrite(file: string): Promise<void> {
    const mtimeMs = await mtimeMsOf(file);
    if (mtimeMs === this.ownWriteMtimeMs.get(file)) return;
    if (mtimeMs === null) this.ownWriteMtimeMs.delete(file);
    else this.ownWriteMtimeMs.set(file, mtimeMs);
    const content = JSON.stringify(Object.fromEntries(this.ownWriteMtimeMs));
    // After an earlier write of the record, whether it failed (reported to its own caller) or not.
    const persist = () => writeFileByRename(this.ownWritesFile, content);
    this.ownWritesPersisted = this.ownWritesPersisted.then(persist, persist);
    await this.ownWritesPersisted;
  }
}

/** The record of own writes in `file`, empty when there is none yet. */
function loadOwnWrites(file: string): Map<string, number> {
  const content = readFileUnlessMissingSync(file);
  if (content === undefined) return new Map();
  return new Map(Object.entries(JSON.parse(content) as Record<string, number>));
}

/** The file's mtime, `null` when it does not exist. */
async function mtimeMsOf(file: string): Promise<number | null> {
  try {
    return (await stat(file)).mtimeMs;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}
