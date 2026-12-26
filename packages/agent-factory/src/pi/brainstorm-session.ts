/** Registers the supervisor's brainstorm tool (`actions/brainstorm-session.ts`) in a marked Pi session. */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { supervisorBrainstormTool } from "../actions/brainstorm-session.ts";
import { brainstormSession, openBrainstorm } from "../plan/brainstorm.ts";

const registered = new WeakSet<ExtensionAPI>();

/** Once `origin` is marked, open its brainstorm and register the supervisor's brainstorm tool, once per extension. */
export async function registerBrainstormTools(pi: ExtensionAPI, origin: string): Promise<void> {
  if (registered.has(pi)) return;
  const mark = brainstormSession(origin);
  if (mark === null) return;
  registered.add(pi);
  const brainstorm = await openBrainstorm(mark.repo, origin);
  pi.registerTool(supervisorBrainstormTool(brainstorm, origin) as never);
}
