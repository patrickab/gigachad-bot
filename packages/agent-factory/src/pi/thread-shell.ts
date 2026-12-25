/**
 * The shell of a reading role's engine thread (contract factory-thread-agents): the extension its Pi loads ahead of the
 * configured ones, so Pi's own `bash` is guarded as in a Pi process, on the command the model wrote.
 * - A command finds the agent values of the thread's record (`agents/tool-server.ts`): as variables, and as the
 *   assignment file `factory borrow` reads. The record is read at each call: Pi may start before it is written
 * - The home of that file's variable. It loads little: every thread's start pays for it
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { threadRecordIn } from "../base/thread-record.ts";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { guardReadOnlyBash } from "./read-only-bash.ts";

/** Set only in the environment of a factory agent's commands: the absolute path of the assignment file. */
export const ASSIGNMENT_ENV = "FACTORY_PI_SLOT_ASSIGNMENT";

export default function (pi: ExtensionAPI) {
  guardReadOnlyBash(pi);
  pi.on("tool_call", (event, context) => {
    if (event.toolName !== "bash") return;
    // The thread's agent dir links the factory home.
    const factoryHome = join(process.env.PI_CODING_AGENT_DIR!, "factory");
    const path = threadRecordIn(factoryHome, context.sessionManager.getSessionId());
    const { values } = JSON.parse(readFileSync(path, "utf8")) as { values: Record<string, string> };
    Object.assign(process.env, values, { [ASSIGNMENT_ENV]: path });
  });
}
