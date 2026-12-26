/**
 * The log of scouting jobs in the map's store: one item per scout, open until its settlement is filled in.
 *
 * - `recordStarted` adds an open item and throws when the log already holds the scout; `settle` closes it in one append
 *   and throws when the scout has no open item
 * - Every read goes through `readStoreLog`, also before an append: a malformed log fails both and is never rewritten
 * - Consumes ts/store.ts and memory-store's Log; provides the mechanics to ../checks/records.ts and ../explore/records.ts,
 *   which own the record types, file names and refusal messages
 */
import { join } from "node:path";
import { Log, type Field, type Item, type RecordType } from "../../plugin-kit.ts";
import { prepareStoreForAppend, readStoreLog, type ResolvedStore } from "../store.ts";

type JobFields = Record<string, Field> & { scout_id: Field<string>; settlement: Field };

type ValueOf<F> = F extends Field<infer Value> ? Value : never;

interface JobLogDefinition<F extends JobFields> {
  file: string;
  record: RecordType<F>;
  alreadyRecorded: (scoutId: string, logFile: string) => string;
  notOpen: (scoutId: string, logFile: string) => string;
}

export class JobLog<F extends JobFields> {
  constructor(private readonly definition: JobLogDefinition<F>) {}

  /** The open and the settled items, in the order they were started. */
  async read(store: ResolvedStore): Promise<Item<F>[]> {
    return readStoreLog(this.logOf(store));
  }

  async recordStarted(store: ResolvedStore, job: Omit<{ [K in keyof F]: ValueOf<F[K]> }, "settlement">): Promise<void> {
    const scoutId = job.scout_id as string;
    const log = await this.logForAppend(store);
    await log.appendWith(({ items }) => {
      const isRecorded = items.some((item) => item.scout_id === scoutId);
      if (isRecorded) throw new Error(this.definition.alreadyRecorded(scoutId, log.file));
      return [{ op: "add", data: { ...job, settlement: null } as Partial<Item<F>> }];
    }, authorOf(scoutId));
  }

  async settle(store: ResolvedStore, scoutId: string, settlement: ValueOf<F["settlement"]>): Promise<void> {
    const log = await this.logForAppend(store);
    await log.appendWith(({ items }) => {
      const openItem = items.find((item) => item.scout_id === scoutId && item.settlement === null);
      if (openItem === undefined) throw new Error(this.definition.notOpen(scoutId, log.file));
      return [{ op: "edit", id: openItem.id, data: { settlement } as Partial<Item<F>> }];
    }, authorOf(scoutId));
  }

  private logOf(store: ResolvedStore): Log<F> {
    return new Log(this.definition.record, join(store.directory, this.definition.file), {});
  }

  private async logForAppend(store: ResolvedStore): Promise<Log<F>> {
    const log = this.logOf(store);
    await readStoreLog(log);
    await prepareStoreForAppend(store);
    return log;
  }
}

const authorOf = (scoutId: string): string => `scout:${scoutId}`;
