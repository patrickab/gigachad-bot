/**
 * Where the record of an engine thread lies (contract factory-thread-agents): the path alone, for its writer
 * (`agents/tool-server.ts`) and the shell of a reading thread (`pi/thread-shell.ts`), whose every start pays for its imports.
 */
import { join } from "node:path";

export const threadRecordIn = (factoryHome: string, session: string): string => join(factoryHome, "threads", `${session}.json`);
