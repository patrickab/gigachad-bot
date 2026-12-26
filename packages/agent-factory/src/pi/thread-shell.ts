/**
 * The shell of a reading role's engine thread (contract factory-thread-agents): the extension its Pi loads ahead of the
 * configured ones, so a writing command of Pi's own `bash` is refused (`base/read-only-bash.ts`), on the command the
 * model wrote.
 * - A command finds the agent values of the thread's record (`agents/tool-server.ts`): as variables, and as the
 *   assignment file `factory borrow` reads. The record is read at each call: Pi may start before it is written
 * - It loads little: every thread's start pays for it
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { ASSIGNMENT_ENV, threadRecordIn } from "../base/thread-record.ts";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { bashRefusal, refusalText } from "../base/read-only-bash.ts";

export default function (pi: ExtensionAPI) {
  pi.on("tool_call", (event, context) => {
    if (event.toolName !== "bash") return;
    const refusal = bashRefusal(String((event.input as { command?: unknown }).command ?? ""));
    if (refusal !== null) return { block: true, reason: refusalText(refusal) };
    // The thread's agent dir links the factory home.
    const factoryHome = join(process.env.PI_CODING_AGENT_DIR!, "factory");
    const path = threadRecordIn(factoryHome, context.sessionManager.getSessionId());
    const { values } = JSON.parse(readFileSync(path, "utf8")) as { values: Record<string, string> };
    Object.assign(process.env, values, { [ASSIGNMENT_ENV]: path });
  });
}
