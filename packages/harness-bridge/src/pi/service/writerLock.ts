// The per-session writer lock: writers of one session run one after another, those of different sessions alongside. A
// session on disk is refused `conflict` / `open_elsewhere` while a Pi outside the service holds it.
import { stat } from "node:fs/promises";

import { EngineError, type SessionId } from "harness-bridge";

import type { CatalogueEntry } from "../catalogue";
import { readFileUnlessMissingSync, writeFileByRename } from "../files";
import { listProcesses, outsideWriterOf, PROCESS_DIRECTORY, type SessionFacts } from "./outsideWriters";

export type SessionOnDisk = Pick<CatalogueEntry, "id" | "file" | "workspace" | "createdAt"> & {
  /**
   * Decides whether another writer wrote the file, for a check during a turn, whose own writes are not recorded yet;
   * `undefined` or left out: the record of own writes decides.
   */
  hasOutsideWrite?(): Promise<boolean | undefined>;
};

/** A session whose Pi is writing its file by itself: too late to refuse, so no check runs. */
export type RunUnderWay = Pick<SessionOnDisk, "id" | "file"> & {
  isUnderWay: true;
  /** When true, the write is not recorded as the service's own. */
  hasOutsideWrite?(): Promise<boolean>;
};

/** Only a `SessionOnDisk` is checked for an outside Pi; a bare id leaves no own-write record. */
export type WriterTarget = SessionId | SessionOnDisk | RunUnderWay;

export class SessionWriterLocks {
  private readonly lastWriterDone = new Map<SessionId, Promise<void>>();
  /** By session file, its mtime after the service's last write: a later one is another writer's. */
  private readonly ownWriteMtimeMs: Map<string, number>;
  private ownWritesPersisted: Promise<void> = Promise.resolve();

  /** `ownWritesFile` keeps the record of the service's own writes across restarts. */
  constructor(
    private readonly piCommand: readonly string[],
    private readonly ownWritesFile: string,
    private readonly processDirectory = PROCESS_DIRECTORY,
  ) {
    this.ownWriteMtimeMs = loadOwnWrites(ownWritesFile);
  }

  /** Runs `write` once every earlier writer of the session is done. */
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
    // Also after a failed earlier write, which its own caller was told of
    const persist = () => writeFileByRename(this.ownWritesFile, content);
    this.ownWritesPersisted = this.ownWritesPersisted.then(persist, persist);
    await this.ownWritesPersisted;
  }
}

function loadOwnWrites(file: string): Map<string, number> {
  const content = readFileUnlessMissingSync(file);
  if (content === undefined) return new Map();
  return new Map(Object.entries(JSON.parse(content) as Record<string, number>));
}

async function mtimeMsOf(file: string): Promise<number | null> {
  try {
    return (await stat(file)).mtimeMs;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}
