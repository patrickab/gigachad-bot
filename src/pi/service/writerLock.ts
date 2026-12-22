// The per-session writer lock of the Pi service: every write to a session file (Pi's own turns and the engine's
// operations) runs inside `withWriter` of that session, so two writers of one session never overlap.
// - Writers of one session run one after another in call order; writers of different sessions run alongside
// - A writer that fails releases the lock like one that succeeds; its failure reaches only its own caller
// - Given the session on disk, a writer first checks, once it holds the lock, that no Pi process outside the service
//   holds the session (contract `pi-open-elsewhere`, decided in `outsideWriters.ts`) and rejects `conflict` /
//   `open_elsewhere` naming that process's pid and cwd; the check reads `/proc` anew each time, nothing is cached
// - Given a bare session id (a session whose file is not written yet), a writer runs without the check
// - Own writes: after each writer given a session on disk, the file's mtime is recorded; a later mtime means another
//   writer wrote it. The record is kept in a JSON file in `stateDir` (written whole, by rename), so a restarted
//   service still knows its own last writes
// - The service's own Pi processes never count: they descend from this process
// Created once per service by `server.ts` and handed to session code as `ServiceApi.withSessionWriter`.
import { readFileSync } from "node:fs";
import { rename, stat, writeFile } from "node:fs/promises";

import { EngineError, type SessionId } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import { listProcesses, outsideWriterOf, type SessionFacts } from "./outsideWriters";

/** A session whose file exists, as the catalogue lists it: its id, file, header `cwd` and header timestamp. */
export type SessionOnDisk = Pick<CatalogueEntry, "id" | "file" | "workspace" | "createdAt">;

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
   */
  constructor(
    private readonly piCommand: readonly string[],
    private readonly ownWritesFile: string,
  ) {
    this.ownWriteMtimeMs = loadOwnWrites(ownWritesFile);
  }

  /** Runs `write` once every earlier writer of the session is done and no outside Pi holds it; answers what it answers. */
  async withWriter<Result>(session: SessionId | SessionOnDisk, write: () => Result | Promise<Result>): Promise<Result> {
    const sessionOnDisk = typeof session === "string" ? null : session;
    const id = typeof session === "string" ? session : session.id;
    const previousWriterDone = this.lastWriterDone.get(id) ?? Promise.resolve();
    let release!: () => void;
    const thisWriterDone = new Promise<void>((resolve) => (release = resolve));
    const queueDone = previousWriterDone.then(() => thisWriterDone);
    this.lastWriterDone.set(id, queueDone);

    await previousWriterDone;
    try {
      if (sessionOnDisk === null) return await write();
      await this.refuseWhenHeldOutside(sessionOnDisk);
      try {
        return await write();
      } finally {
        await this.recordOwnWrite(sessionOnDisk.file);
      }
    } finally {
      release();
      if (this.lastWriterDone.get(id) === queueDone) this.lastWriterDone.delete(id);
    }
  }

  private async refuseWhenHeldOutside(session: SessionOnDisk): Promise<void> {
    const [facts, processes] = await Promise.all([this.factsOf(session), listProcesses(this.piCommand)]);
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
    const isLastWriteOwn = mtimeMs === this.ownWriteMtimeMs.get(session.file);
    return {
      id: session.id,
      file: session.file,
      workspace: session.workspace,
      createdAtMs: Date.parse(session.createdAt),
      fileExists: mtimeMs !== null,
      lastOutsideWriteMs: mtimeMs === null || isLastWriteOwn ? null : mtimeMs,
    };
  }

  private async recordOwnWrite(file: string): Promise<void> {
    const mtimeMs = await mtimeMsOf(file);
    if (mtimeMs === this.ownWriteMtimeMs.get(file)) return;
    if (mtimeMs === null) this.ownWriteMtimeMs.delete(file);
    else this.ownWriteMtimeMs.set(file, mtimeMs);
    const content = JSON.stringify(Object.fromEntries(this.ownWriteMtimeMs));
    // After an earlier write of the record, whether it failed (reported to its own caller) or not.
    const persist = () => writeAtomically(this.ownWritesFile, content);
    this.ownWritesPersisted = this.ownWritesPersisted.then(persist, persist);
    await this.ownWritesPersisted;
  }
}

/** The record of own writes in `file`, empty when there is none yet. */
function loadOwnWrites(file: string): Map<string, number> {
  let content: string;
  try {
    content = readFileSync(file, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return new Map();
    throw error;
  }
  return new Map(Object.entries(JSON.parse(content) as Record<string, number>));
}

async function writeAtomically(file: string, content: string): Promise<void> {
  const temporaryFile = `${file}.tmp`;
  await writeFile(temporaryFile, content);
  await rename(temporaryFile, file);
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
