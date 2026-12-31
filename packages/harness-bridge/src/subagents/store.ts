// The subagents' store: one SQLite file. Every write is durable when its call returns, and only one store per file can
// be open across all processes.
import type { Database } from "bun:sqlite";
import { mkdir } from "node:fs/promises";
import { dirname } from "node:path";
import { EngineError, type SessionId } from "../contract";
import type { Subagent, SubagentId, SubagentRun } from "./types";

const STORE_FORMAT = 1;

const SCHEMA = `
  CREATE TABLE subagents (
    sequence INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    parent TEXT NOT NULL,
    subagent TEXT NOT NULL,
    run TEXT NOT NULL,
    has_ended INTEGER NOT NULL DEFAULT 0,
    is_reported INTEGER NOT NULL DEFAULT 0,
    is_stopping INTEGER NOT NULL DEFAULT 0,
    is_forgotten INTEGER NOT NULL DEFAULT 0
  );
  CREATE INDEX by_parent ON subagents (parent, sequence);
  CREATE INDEX unreported ON subagents (sequence) WHERE NOT is_reported;
  PRAGMA user_version = ${STORE_FORMAT};
`;

export interface SubagentStore {
  add(subagent: Subagent, run: SubagentRun): void;
  find(id: SubagentId): Subagent | undefined;
  runOf(id: SubagentId): SubagentRun;
  /** Oldest first. */
  ofParent(parent: SessionId): Subagent[];
  /** Queued and running ones of all parents, oldest first. */
  unfinished(): Subagent[];
  /** Ended ones whose parent does not have the report yet, oldest first. */
  unreported(): Subagent[];
  /** Cancelled ones whose turn may still run, oldest first. */
  stopping(): Subagent[];
  /** Those of deleted parents whose turn is over, so that they can be removed. */
  removable(): Subagent[];
  /**
   * Replaces a subagent that has not ended; answers false and changes nothing for one that has. `isStopping`: it ends
   * while its turn may still run, until `markStopped`.
   */
  update(subagent: Subagent, options?: { isStopping: boolean }): boolean;
  markStopped(id: SubagentId): void;
  markReported(id: SubagentId): void;
  /** Notes that all subagents of a parent are to be removed. */
  markForgotten(parent: SessionId): void;
  remove(id: SubagentId): void;
  /** Idempotent. */
  close(): void;
}

export function isEnded({ state }: Pick<Subagent, "state">): boolean {
  return state !== "queued" && state !== "running";
}

/** Creates the file and its directory when missing; rejects while another store holds it or when its format is unknown. */
export async function openSubagentStore(statePath: string): Promise<SubagentStore> {
  await mkdir(dirname(statePath), { recursive: true });
  // Imported here: programs that do not run on Bun load the package entry too.
  const { Database } = await import("bun:sqlite");
  let database: Database | undefined;
  try {
    database = new Database(statePath);
    database.run("PRAGMA locking_mode = EXCLUSIVE");
    database.run("PRAGMA synchronous = EXTRA");
    database.transaction(prepareSchema).exclusive(database);
    return subagentStore(database);
  } catch (error) {
    database?.close();
    const isHeld = (error as { code?: string }).code === "SQLITE_BUSY";
    const problem = isHeld ? "another open store holds it" : (error as Error).message;
    throw new EngineError("unavailable", `The subagent store ${statePath} cannot be opened: ${problem}`);
  }
}

function prepareSchema(database: Database): void {
  const { user_version: format } = database.query("PRAGMA user_version").get() as { user_version: number };
  const isEmptyFile = format === 0 && database.query("SELECT 1 FROM sqlite_schema").get() === null;
  if (isEmptyFile) database.run(SCHEMA);
  else if (format !== STORE_FORMAT) throw new Error(`it has format ${format}, expected ${STORE_FORMAT}`);
}

function subagentStore(database: Database): SubagentStore {
  function subagentsWhere(condition: string, ...values: string[]): Subagent[] {
    const rows = database
      .query<{ subagent: string }, string[]>(`SELECT subagent FROM subagents WHERE ${condition} ORDER BY sequence`)
      .all(...values);
    return rows.map((row) => JSON.parse(row.subagent) as Subagent);
  }

  return {
    add(subagent, run) {
      database.run("INSERT INTO subagents (id, parent, subagent, run) VALUES (?, ?, ?, ?)", [
        subagent.id,
        subagent.parent,
        JSON.stringify(subagent),
        JSON.stringify(run),
      ]);
    },
    find: (id) => subagentsWhere("id = ?", id)[0],
    runOf(id) {
      const row = database.query<{ run: string }, [string]>("SELECT run FROM subagents WHERE id = ?").get(id);
      if (row === null) throw new EngineError("not_found", `Unknown subagent ${id}`);
      return JSON.parse(row.run) as SubagentRun;
    },
    ofParent: (parent) => subagentsWhere("parent = ?", parent),
    unfinished: () => subagentsWhere("NOT has_ended"),
    unreported: () => subagentsWhere("has_ended AND NOT is_reported"),
    stopping: () => subagentsWhere("is_stopping"),
    removable: () => subagentsWhere("is_forgotten AND has_ended AND NOT is_stopping"),
    update(subagent, { isStopping } = { isStopping: false }) {
      const { changes } = database.run("UPDATE subagents SET subagent = ?, has_ended = ?, is_stopping = ? WHERE id = ? AND NOT has_ended", [
        JSON.stringify(subagent),
        isEnded(subagent),
        isStopping,
        subagent.id,
      ]);
      return changes > 0;
    },
    markStopped(id) {
      database.run("UPDATE subagents SET is_stopping = 0 WHERE id = ?", [id]);
    },
    markReported(id) {
      database.run("UPDATE subagents SET is_reported = 1 WHERE id = ?", [id]);
    },
    markForgotten(parent) {
      database.run("UPDATE subagents SET is_forgotten = 1 WHERE parent = ?", [parent]);
    },
    remove(id) {
      database.run("DELETE FROM subagents WHERE id = ?", [id]);
    },
    close: () => database.close(),
  };
}
