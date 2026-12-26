/**
 * Where the record of an engine thread lies (contract factory-thread-agents) and the variable naming it to the thread's
 * commands: for its writer (`agents/tool-server.ts`), its readers (`actions/agent-values.ts`) and the shell of a reading
 * thread (`pi/thread-shell.ts`), whose every start pays for its imports.
 */
import { join } from "node:path";

/** Set only in the environment of a factory agent's commands: the absolute path of the assignment file. */
export const ASSIGNMENT_ENV = "FACTORY_PI_SLOT_ASSIGNMENT";

export const threadRecordIn = (factoryHome: string, session: string): string => join(factoryHome, "threads", `${session}.json`);
